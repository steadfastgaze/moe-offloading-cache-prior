#!/usr/bin/env python3
"""KLD against the released-BF16 Qwen3.8 teacher, for MoEspresso recordings and llama.cpp log-prob files.

The teacher stores, per scored row, the top-64 logits and the full log-partition. The KLD is computed over the
teacher's top-64 tokens plus one lumped remainder category, which is a lower bound on the full-vocabulary KLD
(merging categories cannot increase a KL divergence). The teacher's remainder mass is reported alongside.

Rows: window w, logits at position j in 511..1022 (j = 511 is the engine's prefill row; 512..1022 are decode).

Usage: teacher_kld.py --teacher work/teacher/run-w16/head.npz --windows work/teacher/windows-w16.json
                      --engine NAME=DIR ... --llama NAME=FILE ... --pairs BIASED:UNBIASED ... --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEED = 20261107


def log_softmax_bf16(words):
    x = (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


class Teacher:
    def __init__(self, path: Path, windows: Path):
        z = np.load(path)
        self.w, self.j = z["window_index"], z["token_offset"]
        self.ids, self.lp = z["top_ids"], z["top_logits"] - z["log_partition"][:, None]
        self.argmax, self.tgt, self.nll = z["argmax"], z["target_ids"], z["target_nll"]
        self.key = {(int(w), int(j)): i for i, (w, j) in enumerate(zip(self.w, self.j))}
        win = json.loads(windows.read_text())["windows"]
        for i in range(0, len(self.w), 997):  # spot-check targets against the window file
            assert win[self.w[i]]["target_ids"][self.j[i]] == self.tgt[i]

    def score(self, rows: np.ndarray, cand_logprob: np.ndarray) -> dict:
        """rows: teacher row indices; cand_logprob: [len(rows), vocab] log-probs (or a callable per block)."""
        lp = self.lp[rows]
        p = np.exp(lp)
        q = np.take_along_axis(cand_logprob, self.ids[rows], axis=1)
        p_rest = np.clip(1.0 - p.sum(axis=1), 1e-300, None)
        q_rest = np.clip(1.0 - np.exp(q).sum(axis=1), 1e-300, None)
        kld = (p * (lp - q)).sum(axis=1) + p_rest * (np.log(p_rest) - np.log(q_rest))
        nll = -cand_logprob[np.arange(len(rows)), self.tgt[rows]]
        same = cand_logprob.argmax(axis=1) == self.argmax[rows]
        return {"kld": kld, "dnll": nll - self.nll[rows], "same": same, "p_rest": p_rest}


def engine_candidate(t: Teacher, d: Path):
    m = json.loads((d / "meta.json").read_text())
    n, v = len(m["rows"]), m["vocabulary"]
    L = np.memmap(d / "logits.bf16le", dtype=np.uint16, mode="r").reshape(n, v)
    idx = np.array([t.key[(r["window"], r["position"] - 1)] for r in m["rows"]])
    assert (t.tgt[idx] == np.array([r["target"] for r in m["rows"]])).all(), "targets differ from the teacher's"
    out = []
    for s in range(0, n, 256):
        e = min(n, s + 256)
        out.append(t.score(idx[s:e], log_softmax_bf16(np.asarray(L[s:e]))))
    return idx, {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def llama_candidate(t: Teacher, path: Path):
    """llama-perplexity --kl-divergence-base file: 16-bit log-probs for logits at positions n_ctx/2 .. n_ctx-2.
    Values at the encoding floor (max - 16 nats) are kept at the floor."""
    with open(path, "rb") as f:
        assert f.read(8) == b"_logits_"
        n_ctx = int(np.frombuffer(f.read(4), "<u4")[0])
        n_vocab, n_chunk = (int(x) for x in np.frombuffer(f.read(8), "<i4"))
        f.seek(4 * n_ctx * n_chunk, 1)
        off = f.tell()
    nv = 2 * ((n_vocab + 1) // 2) + 4
    rows = n_ctx - 1 - n_ctx // 2
    lp = np.memmap(path, dtype=np.uint16, mode="r", offset=off, shape=(n_chunk, rows, nv))
    idx_all, out = [], []
    for w in range(n_chunk):
        block = np.asarray(lp[w])
        head = np.ascontiguousarray(block[:, :4]).view(np.float32).astype(np.float64)
        logp = head[:, 1:2] + head[:, 0:1] * block[:, 4:4 + n_vocab].astype(np.float64)
        idx = np.array([t.key[(w, n_ctx // 2 + r)] for r in range(rows)])
        idx_all.append(idx)
        out.append(t.score(idx, logp))
    return np.concatenate(idx_all), {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def summarise(t: Teacher, idx, r, decode_only=True):
    sel = t.j[idx] >= 512 if decode_only else np.ones(len(idx), bool)
    w = t.w[idx][sel]
    ids = np.unique(w)
    res = {"rows": int(sel.sum())}
    rng = np.random.default_rng(SEED)
    b = rng.integers(0, len(ids), size=(2000, len(ids)))
    for k in ("kld", "dnll", "same", "p_rest"):
        x = r[k][sel].astype(np.float64)
        sums = np.array([x[w == i].sum() for i in ids])
        cnt = np.array([(w == i).sum() for i in ids])
        est = sums[b].sum(axis=1) / cnt[b].sum(axis=1)
        res[k] = {"mean": float(x.mean()), "ci95": [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]}
        res[k]["per_window"] = (sums / cnt).tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--engine", nargs="*", default=[])
    ap.add_argument("--llama", nargs="*", default=[])
    ap.add_argument("--pairs", nargs="*", default=[], help="BIASED:UNBIASED increments, paired over windows")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = Teacher(Path(a.teacher), Path(a.windows))
    res = {"teacher_nll_decode": float(t.nll[t.j >= 512].mean()), "candidates": {}}
    for spec in a.engine:
        name, d = spec.split("=", 1)
        res["candidates"][name] = summarise(t, *engine_candidate(t, Path(d)))
    for spec in a.llama:
        name, p = spec.split("=", 1)
        res["candidates"][name] = summarise(t, *llama_candidate(t, Path(p)))
    res["increments"] = {}
    rng = np.random.default_rng(SEED)
    for spec in a.pairs:
        bn, un = spec.split(":")
        B, U = res["candidates"][bn]["kld"], res["candidates"][un]["kld"]
        d = np.array(B["per_window"]) - np.array(U["per_window"])
        bs = rng.integers(0, len(d), size=(2000, len(d)))
        res["increments"][spec] = {"dkld": B["mean"] - U["mean"],
                                   "ci95": [float(np.quantile(d[bs].mean(1), 0.025)), float(np.quantile(d[bs].mean(1), 0.975))],
                                   "relative_to_unbiased": (B["mean"] - U["mean"]) / U["mean"]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "teacher_kld.json").write_text(json.dumps(res, indent=1))
    print(f"teacher decode NLL {res['teacher_nll_decode']:.4f}")
    for n, c in res["candidates"].items():
        print(f"{n:28s} KLD>= {c['kld']['mean']:.4f} [{c['kld']['ci95'][0]:.4f}, {c['kld']['ci95'][1]:.4f}]  "
              f"dNLL {c['dnll']['mean']:+.4f}  top1 {c['same']['mean']:.3f}  teacher tail {c['p_rest']['mean']:.4f}")
    for k, v in res["increments"].items():
        print(f"increment {k}: {v['dkld']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] ({100 * v['relative_to_unbiased']:+.0f}%)")


if __name__ == "__main__":
    main()
