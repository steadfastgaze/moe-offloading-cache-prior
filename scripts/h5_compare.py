#!/usr/bin/env python3
"""H5: MoEspresso real engine vs the llama.cpp simulator on the same Qwen3.8 weights (the Q2 GGUF both load).

Rows are identical in both engines: 16 contiguous 1024-token windows of wikitext-2 test; the engine prefills
512 tokens and steps 511 teacher-forced tokens, llama-perplexity (-c 1024) scores logits at positions
512..1022 of each chunk, all of them decode rows for the instrument.

1. Cross-engine agreement with unbiased routing: KLD between MoEspresso's capacity-512 logits and llama.cpp's
   reference log-probabilities (16-bit encoded by llama-perplexity), per row.
2. Direct divergence of Cache-Prior 2/2 from unbiased routing in each engine at capacity 223/512, with counters.

Usage: h5_compare.py --engine-ref DIR --engine-bias DIR [--engine-ctrl DIR] --llama-base FILE --sim-runs DIR
                     --out results/qwen38-h5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEED = 20261107


def engine_rows(d: Path):
    m = json.loads((d / "meta.json").read_text())
    n, v = len(m["rows"]), m["vocabulary"]
    data = np.memmap(d / "logits.bf16le", dtype=np.uint16, mode="r").reshape(n, v)
    return m, data


def log_softmax_bf16(words: np.ndarray) -> np.ndarray:
    x = (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def llama_base(path: Path):
    """llama-perplexity --kl-divergence-base file: tokens and, per chunk, 16-bit log-probs of rows n_ctx/2..n_ctx-2."""
    with open(path, "rb") as f:
        assert f.read(8) == b"_logits_"
        n_ctx = int(np.frombuffer(f.read(4), "<u4")[0])
        n_vocab, n_chunk = (int(x) for x in np.frombuffer(f.read(8), "<i4"))
        tokens = np.frombuffer(f.read(4 * n_ctx * n_chunk), "<i4").reshape(n_chunk, n_ctx)
        offset = f.tell()
    nv = 2 * ((n_vocab + 1) // 2) + 4
    rows = n_ctx - 1 - n_ctx // 2
    lp = np.memmap(path, dtype=np.uint16, mode="r", offset=offset, shape=(n_chunk, rows, nv))
    return n_ctx, n_vocab, tokens, lp


def decode_llama(block: np.ndarray, n_vocab: int) -> np.ndarray:
    """uint16 rows [scale f32, min_log_prob f32, q...] -> log-probs (values at the floor stay at the floor)."""
    head = np.ascontiguousarray(block[:, :4]).view(np.float32)
    scale, lo = head[:, 0:1].astype(np.float64), head[:, 1:2].astype(np.float64)
    return lo + scale * block[:, 4:4 + n_vocab].astype(np.float64)


def boot_ci(per_window_sum: np.ndarray, per_window_n: np.ndarray, n_boot: int = 2000):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(per_window_sum), size=(n_boot, len(per_window_sum)))
    est = per_window_sum[idx].sum(axis=1) / per_window_n[idx].sum(axis=1)
    return [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def engine_divergence(ref: Path, cand: Path):
    mr, R = engine_rows(ref)
    mc, C = engine_rows(cand)
    assert [(r["window"], r["position"], r["target"]) for r in mr["rows"]] == \
           [(r["window"], r["position"], r["target"]) for r in mc["rows"]]
    win = np.array([r["window"] for r in mr["rows"]])
    dec = np.array([r["phase"] == "decode" for r in mr["rows"]])
    kld = np.empty(len(win))
    same = np.empty(len(win), dtype=bool)
    for s in range(0, len(win), 256):
        e = min(len(win), s + 256)
        a, b = log_softmax_bf16(np.asarray(R[s:e])), log_softmax_bf16(np.asarray(C[s:e]))
        kld[s:e] = (np.exp(a) * (a - b)).sum(axis=1)
        same[s:e] = a.argmax(axis=1) == b.argmax(axis=1)
    k, w = kld[dec], win[dec]
    ws = np.array([k[w == i].sum() for i in np.unique(w)])
    wn = np.array([(w == i).sum() for i in np.unique(w)])
    counts = {}
    for name, m in (("reference", mr), ("candidate", mc)):
        h = sum(x["decode_hits"] for x in m["per_window"])
        ms = sum(x["decode_misses"] for x in m["per_window"])
        ch = sum(x["changed_routes"] for x in m["per_window"])
        counts[name] = {"capacity": m["capacity"], "routing": m["routing"], "hits": h, "misses": ms,
                        "miss_rate": ms / (h + ms) if h + ms else None,
                        "misses_per_token": ms / int(dec.sum()),
                        "changed_per_token_layer": ch / (int(dec.sum()) * 48)}
    return {"rows": int(dec.sum()), "mean_kld": float(k.mean()), "kld_ci95": boot_ci(ws, wn),
            "kld_p99": float(np.quantile(k, 0.99)), "same_top1": float(same[dec].mean()),
            "per_window_mean": (ws / wn).tolist(), "counters": counts}


def sim_run(d: Path, n_layers: int = 48):
    kd = json.loads((d / "kld.json").read_text())
    ch = np.array(kd["chunks"], dtype=np.float64)  # count, sum_kld, sum_nll, sum_nll_base, n_same_top
    s = json.loads((d / "stats.json").read_text())
    L = s["layers"]
    tok = L[0]["decode"]["tokens"]
    acc = sum(l["decode"]["accesses"] for l in L)
    meta = json.loads((d / "meta.json").read_text())
    return {"capacity": meta.get("capacity"), "factor": meta["factor"], "protect": meta["protect"],
            "persistent_cache": meta["env"].get("LLAMA_CPS_RESET") == "0",
            "rows": int(ch[:, 0].sum()), "mean_kld": float(ch[:, 1].sum() / ch[:, 0].sum()),
            "kld_ci95": boot_ci(ch[:, 1], ch[:, 0]), "same_top1": float(ch[:, 4].sum() / ch[:, 0].sum()),
            "per_window_mean": (ch[:, 1] / ch[:, 0]).tolist(),
            "miss_rate": sum(l["decode"]["misses"] for l in L) / acc,
            "misses_per_token": sum(l["decode"]["misses"] for l in L) / tok,
            "changed_per_token_layer": sum(l["decode"]["changed"] for l in L) / (tok * len(L)),
            "biased_frac": sum(l["decode"]["biased"] for l in L) / (tok * len(L))}


def cross_engine(ref: Path, base: Path):
    m, E = engine_rows(ref)
    n_ctx, n_vocab, tokens, lp = llama_base(base)
    rows = m["rows"]
    win = np.array([r["window"] for r in rows])
    pos = np.array([r["position"] for r in rows])  # position of the target token
    tgt = np.array([r["target"] for r in rows])
    first = n_ctx // 2
    out_kld, out_same, out_w = [], [], []
    for w in np.unique(win):
        sel = np.where((win == w) & (pos - 1 >= first))[0]  # logits at positions first..n_ctx-2
        j = pos[sel] - 1 - first
        assert (tokens[w, pos[sel]] == tgt[sel]).all(), "token streams differ between engines"
        a = log_softmax_bf16(np.asarray(E[sel]))
        block = np.asarray(lp[w, j])
        b = decode_llama(block, n_vocab)
        # entries above the floor are true log-probs (to 16/65535 nats); the floor (max - 16 nats) is one
        # lumped tail category, which gives a lower bound on the full-vocabulary KLD
        head = block[:, 4:4 + n_vocab] > 0
        pa = np.exp(a)
        k_head = np.where(head, pa * (a - b), 0.0).sum(axis=1)
        p_tail = np.clip(np.where(head, 0.0, pa).sum(axis=1), 1e-300, None)
        q_tail = np.clip(1.0 - np.where(head, np.exp(b), 0.0).sum(axis=1), 1e-300, None)
        out_kld.append(k_head + p_tail * (np.log(p_tail) - np.log(q_tail)))
        out_same.append(a.argmax(axis=1) == b.argmax(axis=1))
        out_w.append(np.full(len(sel), w))
    k, s, w = np.concatenate(out_kld), np.concatenate(out_same), np.concatenate(out_w)
    ws = np.array([k[w == i].sum() for i in np.unique(w)])
    wn = np.array([(w == i).sum() for i in np.unique(w)])
    return {"rows": int(len(k)), "kld_engine_to_llama": float(k.mean()), "kld_ci95": boot_ci(ws, wn),
            "kld_p99": float(np.quantile(k, 0.99)), "same_top1": float(s.mean()), "tokens_identical": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-ref", required=True)
    ap.add_argument("--engine-bias", required=True)
    ap.add_argument("--engine-ctrl")
    ap.add_argument("--llama-base", required=True, help="reference on the instrument path (factor 1, full capacity)")
    ap.add_argument("--llama-base-stock", help="reference on the stock routing path, for the cross-engine check")
    ap.add_argument("--sim-runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"cross_engine_unbiased": cross_engine(Path(a.engine_ref), Path(a.llama_base)),
           "engine_bias_vs_ref": engine_divergence(Path(a.engine_ref), Path(a.engine_bias))}
    if a.engine_ctrl:
        res["engine_ctrl_vs_ref"] = engine_divergence(Path(a.engine_ref), Path(a.engine_ctrl))
    res["simulator"] = {d.name: sim_run(d) for d in sorted(Path(a.sim_runs).iterdir()) if (d / "kld.json").exists()}
    if a.llama_base_stock:
        res["cross_engine_unbiased_stock_path"] = cross_engine(Path(a.engine_ref), Path(a.llama_base_stock))
    # H5, paired over windows: engine / simulator direct divergence for the same setting (223/512, 2/2)
    e = np.array(res["engine_bias_vs_ref"]["per_window_mean"])
    idx = np.random.default_rng(SEED).integers(0, len(e), size=(2000, len(e)))
    res["h5_paired"] = {}
    for name in ("c223_f2_j2_warm", "c223_f2_j2_cold"):
        if name not in res["simulator"]:
            continue
        sr = res["simulator"][name]
        s = np.array(sr["per_window_mean"])
        ratio = e[idx].mean(axis=1) / s[idx].mean(axis=1)
        ec = res["engine_bias_vs_ref"]["counters"]["candidate"]["changed_per_token_layer"]
        res["h5_paired"][name] = {
            "engine_over_simulator": float(e.mean() / s.mean()),
            "ci95": [float(np.quantile(ratio, 0.025)), float(np.quantile(ratio, 0.975))],
            "per_window_correlation": float(np.corrcoef(e, s)[0, 1]),
            "kld_per_changed_route": {"engine": float(e.mean() / ec), "simulator": float(s.mean() / sr["changed_per_token_layer"])},
            "engine_mean_within_simulator_ci": bool(sr["kld_ci95"][0] <= e.mean() <= sr["kld_ci95"][1])}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "h5.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_window_mean"} if isinstance(v, dict) else v
                      for k, v in res.items() if k != "simulator"}, indent=1))
    for name, r in res["simulator"].items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "per_window_mean"})


if __name__ == "__main__":
    main()
