#!/usr/bin/env python3
"""MoEspresso real-engine cross-check (V2): KL divergence of capacity-223 Cache-Prior 2/2 decode against
capacity-512 unbiased decode, from two recordings of the engine's `cache_prior_decode_record` test.

Rows are teacher-forced: each window prefills the same tokens, then steps the same reference continuation.
The first row of each window comes from prefill (unbiased in both runs) and serves as a numerical control.

Usage: moespresso_v2.py <reference dir (512)> <candidate dir (223)> --out results/moespresso-v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEED = 20261106


def rows(path: Path, vocab: int, n: int):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    assert data.size == n * vocab, f"{path}: {data.size} values, expected {n} x {vocab}"
    return data.reshape(n, vocab)


def log_softmax(words: np.ndarray) -> np.ndarray:
    x = (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def bootstrap(values: np.ndarray, groups: np.ndarray, n_boot: int = 2000) -> tuple[float, float]:
    ids = np.unique(groups)
    sums = np.array([values[groups == g].sum() for g in ids])
    counts = np.array([(groups == g).sum() for g in ids])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    est = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref_dir, cand_dir = Path(a.reference), Path(a.candidate)
    mr = json.loads((ref_dir / "meta.json").read_text())
    mc = json.loads((cand_dir / "meta.json").read_text())
    for key in ("package", "prefill", "steps", "windows", "vocabulary", "text_tokens"):
        assert mr[key] == mc[key], f"{key} differs: {mr[key]} vs {mc[key]}"
    assert mr["complete"] and mc["complete"]
    assert [(r["window"], r["position"], r["target"]) for r in mr["rows"]] == \
           [(r["window"], r["position"], r["target"]) for r in mc["rows"]], "row identities differ"
    vocab, n = mr["vocabulary"], len(mr["rows"])
    R, C = rows(ref_dir / "logits.bf16le", vocab, n), rows(cand_dir / "logits.bf16le", vocab, n)
    targets = np.array([r["target"] for r in mr["rows"]])
    window = np.array([r["window"] for r in mr["rows"]])
    decode = np.array([r["phase"] == "decode" for r in mr["rows"]])
    kld, dnll, same = np.empty(n), np.empty(n), np.empty(n, dtype=bool)
    for s in range(0, n, 256):
        e = min(n, s + 256)
        lr, lc = log_softmax(np.asarray(R[s:e])), log_softmax(np.asarray(C[s:e]))
        kld[s:e] = (np.exp(lr) * (lr - lc)).sum(axis=1)
        t = targets[s:e]
        dnll[s:e] = lr[np.arange(e - s), t] - lc[np.arange(e - s), t]
        same[s:e] = lr.argmax(axis=1) == lc.argmax(axis=1)
    res = {"reference": str(ref_dir), "candidate": str(cand_dir), "package": mr["package"],
           "reference_routing": mr["routing"], "candidate_routing": mc["routing"],
           "capacity": {"reference": mr["capacity"], "candidate": mc["capacity"]},
           "windows": mr["windows"], "prefill": mr["prefill"], "steps": mr["steps"]}
    for label, mask in (("decode", decode), ("prefill_control", ~decode)):
        k, d = kld[mask], dnll[mask]
        res[label] = {"rows": int(mask.sum()), "mean_kld": float(k.mean()), "kld_ci95": bootstrap(k, window[mask]),
                      "kld_p99": float(np.quantile(k, 0.99)), "kld_max": float(k.max()),
                      "mean_dnll": float(d.mean()), "dnll_ci95": bootstrap(d, window[mask]),
                      "same_top1": float(same[mask].mean())}
    for name, m in (("reference", mr), ("candidate", mc)):
        h = sum(w["decode_hits"] for w in m["per_window"])
        ms = sum(w["decode_misses"] for w in m["per_window"])
        res[f"{name}_decode_counts"] = {"hits": h, "misses": ms, "hit_rate": h / (h + ms) if h + ms else None,
                                        "changed_routes": sum(w["changed_routes"] for w in m["per_window"]),
                                        "elapsed_seconds": m["elapsed_seconds"]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    np.save(out / "per_row_kld.npy", kld.astype(np.float32))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
