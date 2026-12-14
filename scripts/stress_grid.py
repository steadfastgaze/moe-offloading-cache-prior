#!/usr/bin/env python3
"""Amendment 2 grid: Qwen3.8 at budget 0.2202 on the author's held-out
panel, scored against the study's own BF16 teacher run on the same windows (stress_windows.py, then the teacher).

Conditions (canonical window order: order-g, then order-tool):
  L      context 2048, prefill 1024, cold cache per window
  Sg     context 2048, prefill 64, one cache across the windows, grouped by panel
  Sx     as Sg, panels interleaved
  toolL  the 4 tool-reasoning windows, context 4096, prefill 2048, cold   (descriptive)
  toolS  the same, prefill 64, one cache                                  (descriptive)

Per run: llama-perplexity reads the exact token stream (LLAMA_CPS_TOKENS), starts decode at LLAMA_CPS_FIRST and
streams its log-probabilities through a pipe to the scorer, which asserts that every chunk's tokens are the window's
input_ids. A CPS1 trace is replayed by cache_turnover.py (record-for-record miss check) into per-position loads.
Written per run: bins.json (per window and 64-token position bin: rows, KLD, NLL and top-1 sums), kld.json
(analyze.py schema, primary rows 1024-2046 or, for the tool panel, all scored rows), meta.json, stats.json,
turnover.{json,npz}. Per-row arrays stay in work/stress/rows/.

Usage: stress_grid.py --cond Sg --types q2mix q4_k [--policies 1:2 2:2 ...] [--tag qwen38-stress]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
from teacher_kld import Teacher  # noqa: E402

M, FRAC = "qwen38", 0.2202
STRESS = cps.WORK / "stress"
BIN = cps.LLAMA / "build-cps-stress" / "bin"
CONDS = {
    "L": dict(order="g", ctx=2048, first=1024, persistent=False),
    "Sg": dict(order="g", ctx=2048, first=64, persistent=True),
    "Sx": dict(order="x", ctx=2048, first=64, persistent=True),
    "toolL": dict(order="tool", ctx=4096, first=2048, persistent=False),
    "toolS": dict(order="tool", ctx=4096, first=64, persistent=True),
}
POLICIES = {"q4_k": cps.POLICIES, "q2mix": [("1", 2), ("2", 2), ("inf", 1)]}
BIN_W, BIN_START = 64, 64


def canonical() -> list[str]:
    return json.loads((STRESS / "order-g.json").read_text()) + json.loads((STRESS / "order-tool.json").read_text())


def multi_teacher() -> Teacher:
    """Teacher over the four batch runs, keyed by (window_id, position); t.w is the canonical window ordinal."""
    canon = {wid: i for i, wid in enumerate(canonical())}
    parts = []
    for b in ("wiki", "c4code", "spine", "tool"):
        z = np.load(STRESS / f"run-{b}" / "head.npz")
        wins = json.loads((STRESS / f"teacher-{b}.json").read_text())["windows"]
        wid = np.array([w["provenance"]["window_id"] for w in wins])
        for i in range(0, len(z["window_index"]), 997):  # spot-check targets against the window file
            assert wins[z["window_index"][i]]["target_ids"][z["token_offset"][i]] == z["target_ids"][i]
        parts.append((z, wid))
    t = object.__new__(Teacher)
    cat = lambda k: np.concatenate([z[k] for z, _ in parts])  # noqa: E731
    names = np.concatenate([wid[z["window_index"]] for z, wid in parts])
    t.w = np.array([canon[n] for n in names])
    t.j = cat("token_offset")
    t.ids, t.lp = cat("top_ids"), cat("top_logits") - cat("log_partition")[:, None]
    t.argmax, t.tgt, t.nll = cat("argmax"), cat("target_ids"), cat("target_nll")
    t.key = {(int(w), int(j)): i for i, (w, j) in enumerate(zip(t.w, t.j))}
    return t


def score_stream(t: Teacher, f, first: int, wids: list[int], expect: np.ndarray) -> dict:
    """Read a --kl-divergence-base stream sequentially (works on a pipe): header, tokens, then per chunk the 16-bit
    log-probs of rows first .. n_ctx-2."""
    assert f.read(8) == b"_logits_"
    n_ctx = int(np.frombuffer(f.read(4), "<u4")[0])
    n_vocab, n_chunk = (int(x) for x in np.frombuffer(f.read(8), "<i4"))
    toks = np.frombuffer(f.read(4 * n_ctx * n_chunk), "<i4").reshape(n_chunk, n_ctx)
    assert n_chunk == len(wids) and np.array_equal(toks, expect.reshape(n_chunk, n_ctx)), "chunk tokens differ from the windows"
    nv = 2 * ((n_vocab + 1) // 2) + 4
    rows = n_ctx - 1 - first
    out = {k: [] for k in ("w", "pos", "kld", "dnll", "same", "p_rest")}
    for c in range(n_chunk):
        buf = f.read(2 * rows * nv)
        assert len(buf) == 2 * rows * nv, "stream ended early"
        block = np.frombuffer(buf, np.uint16).reshape(rows, nv)
        head = np.ascontiguousarray(block[:, :4]).view(np.float32).astype(np.float64)
        logp = head[:, 1:2] + head[:, 0:1] * block[:, 4:4 + n_vocab].astype(np.float64)
        idx = np.array([t.key[(wids[c], first + r)] for r in range(rows)])
        r = t.score(idx, logp)
        out["w"].append(np.full(rows, wids[c], np.int16))
        out["pos"].append(np.arange(first, first + rows, dtype=np.int16))
        for k in ("kld", "dnll", "same", "p_rest"):
            out[k].append(r[k])
    assert f.read(1) == b"", "trailing bytes in the stream"
    return {k: np.concatenate(v) for k, v in out.items()}


def run_one(t: Teacher, tag: str, cond: str, q: str, factor: str, protect: int):
    c = CONDS[cond]
    rid = cps.run_id(q, FRAC, factor, protect, "lfu")
    out = cps.ROOT / "results" / tag / cond / "runs" / rid
    if (out / "meta.json").exists():
        return None
    out.mkdir(parents=True, exist_ok=True)
    order = json.loads((STRESS / f"order-{c['order']}.json").read_text())
    canon = {wid: i for i, wid in enumerate(canonical())}
    wids = [canon[w] for w in order]
    tokens_file = STRESS / f"tokens-{c['order']}.i32"
    expect = np.fromfile(tokens_file, dtype="<i4")
    cap = cps.slots(M, q, FRAC)
    fifo = cps.WORK / "kld" / M / f"{tag}__{cond}__{rid}.fifo"
    trace = cps.WORK / "traces" / f"{tag}__{cond}__{rid}.cps1"
    for p in (fifo, trace):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.unlink(missing_ok=True)
    os.mkfifo(fifo)
    env = {"LLAMA_CPS": "1", "LLAMA_CPS_FACTOR": str(factor), "LLAMA_CPS_PROTECT": str(protect),
           "LLAMA_CPS_CAPACITY": str(cap), "LLAMA_CPS_POLICY": "lfu", "LLAMA_CPS_SEED": "cold",
           "LLAMA_CPS_STATS": str(out / "stats.json"), "LLAMA_CPS_TOKENS": str(tokens_file),
           "LLAMA_CPS_FIRST": str(c["first"]), "LLAMA_CPS_TRACE": str(trace)}
    if c["persistent"]:
        env["LLAMA_CPS_RESET"] = "0"
    cmd = [str(BIN / "llama-perplexity"), "-m", str(cps.mdir(M) / f"exps-{q}.gguf"), "-f", str(cps.WIKI / "wiki.test.raw"),
           "-c", str(c["ctx"]), "-b", str(c["ctx"]), "-ub", str(c["ctx"]), "--chunks", str(len(order)), "-ngl", "99",
           "--no-warmup", "--kl-divergence-base", str(fifo)]
    t0 = time.time()
    with open(out / "perplexity.log", "w") as log:
        log.write("# env " + json.dumps(env) + "\n# cmd " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **env})
        try:
            with open(fifo, "rb") as f:
                res = score_stream(t, f, c["first"], wids, expect)
        finally:
            rc = proc.wait()
            fifo.unlink(missing_ok=True)
    if rc != 0:
        raise SystemExit(f"{cond}/{rid}: llama-perplexity failed ({rc}), see {out / 'perplexity.log'}")
    dt = time.time() - t0
    rows_dir = STRESS / "rows" / tag / cond
    rows_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rows_dir / f"{rid}.npz", **res)
    # per window (canonical ordinal) and 64-token position bin
    nb = (c["ctx"] - BIN_START + BIN_W - 1) // BIN_W
    b = (res["pos"].astype(int) - BIN_START) // BIN_W
    ok = b >= 0
    acc = {k: np.zeros((len(canon), nb)) for k in ("count", "sum_kld", "sum_dnll", "sum_same")}
    for k, v in (("count", np.ones(len(b))), ("sum_kld", res["kld"]), ("sum_dnll", res["dnll"]), ("sum_same", res["same"])):
        np.add.at(acc[k], (res["w"][ok].astype(int), b[ok]), v[ok])
    present = sorted(set(wids))
    (out / "bins.json").write_text(json.dumps({"bin_start": BIN_START, "bin_width": BIN_W, "windows": [canonical()[i] for i in present],
                                               **{k: acc[k][present].tolist() for k in acc}}))
    prim = res["pos"] >= (1024 if cond in ("L", "Sg", "Sx") else c["first"])
    chunks = []
    for i in present:
        s = prim & (res["w"] == i)
        chunks.append([int(s.sum()), float(res["kld"][s].sum()), float(res["dnll"][s].sum()), 0.0, int(res["same"][s].sum())])
    panels = json.loads((STRESS / "panels.json").read_text())
    (out / "kld.json").write_text(json.dumps({
        "n_ctx": c["ctx"], "first": c["first"], "chunks": chunks, "window_ids": [canonical()[i] for i in present],
        "panels": [panels[canonical()[i]] for i in present],
        "fields": ["count", "sum_kld", "sum_dnll", "zero", "n_same_top"],
        "rows": "positions 1024-2046" if cond in ("L", "Sg", "Sx") else f"positions {c['first']}-{c['ctx'] - 2}",
        "reference": "study BF16 teacher on the same windows, top-64 + remainder (lower bound)",
        "mean_teacher_tail": float(res["p_rest"][prim].mean())}))
    meta = {"model": M, "condition": cond, "quant": q, "frac": FRAC, "factor": str(factor), "protect": protect,
            "policy": "lfu", "seed": "persistent" if c["persistent"] else "cold", "ctx": c["ctx"], "first": c["first"],
            "order": c["order"], "tokens_sha256": hashlib.sha256(expect.tobytes()).hexdigest(), "capacity": cap,
            "chunks": len(order), "env": env, "cmd": cmd, "seconds": round(dt, 1), "llama_commit": cps.git_head(cps.LLAMA),
            "binary": str(BIN), "reference": "study BF16 teacher (archived streamed teacher), stress batches"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log = open(out / "trace-analysis.log", "w")
    subprocess.Popen([sys.executable, str(Path(__file__).parent / "cache_turnover.py"), str(trace), str(out)],
                     stdout=log, stderr=subprocess.STDOUT)
    return float(res["kld"][prim].mean()), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=list(CONDS))
    ap.add_argument("--types", nargs="+", required=True)
    ap.add_argument("--policies", nargs="*", help="factor:protect pairs (default: Amendment 2's set per arm)")
    ap.add_argument("--tag", default="qwen38-stress")
    a = ap.parse_args()
    t = multi_teacher()
    for q in a.types:
        pols = [(f, int(j)) for f, j in (x.split(":") for x in a.policies)] if a.policies else POLICIES[q]
        for factor, protect in pols:
            r = run_one(t, a.tag, a.cond, q, factor, protect)
            if r:
                print(f"{a.cond} {cps.run_id(q, FRAC, factor, protect, 'lfu')}: KLD>= {r[0]:.4f} (primary rows), {r[1]:.0f}s", flush=True)


if __name__ == "__main__":
    main()
