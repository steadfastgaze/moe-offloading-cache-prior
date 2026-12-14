#!/usr/bin/env python3
"""Qwen3.8-Flash-Next grid, scored against the released-BF16 teacher.

Qwen3.8 has no BF16 GGUF (335 GB), so instead of llama-perplexity's own KLD mode each run writes its
log-probabilities for the teacher windows (--kl-divergence-base, instrument on in the perplexity path) and
teacher_kld scores them against the teacher's top-64 logits plus remainder: a lower bound on the full-vocabulary
KLD against BF16. The result is written in analyze.py's schema (per-window sums in kld.json, meta.json, the
instrument's stats.json), so the bootstrap, matched comparisons, Pareto sets and plots apply unchanged, with
windows as the bootstrap unit.

Usage: qwen38_grid.py --tag qwen38-wiki64 --teacher work/teacher/run-w64/head.npz --windows work/teacher/windows-w64.json
                      --chunks 64 --types q2mix q4_k --fracs 0.125 0.2202 0.25 0.375 0.5 0.75 [--policies 1:2 2:2 ...]
                      [--persistent]  (cache kept across windows; use a separate --tag)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
from teacher_kld import Teacher, llama_candidate  # noqa: E402

M = "qwen38"
_HASHES: dict = {}


def binary_hashes() -> dict:
    """sha256 of the measuring binary and its libraries. A run's llama_commit is the llama.cpp HEAD at run time, which
    can be later than the build; the hashes are what identify the build."""
    if not _HASHES:
        for f in sorted(cps.BIN_CPS.iterdir()):
            if f.is_file() and not f.is_symlink() and (f.name == "llama-perplexity" or f.suffix == ".dylib"):
                _HASHES[f.name] = cps.sha256(f)
    return _HASHES


def run_one(q: str, frac: float, factor: str, protect: int, policy: str, chunks: int, out: Path, t: Teacher,
            teacher_path: str, capacity: int | None = None, persistent: bool = False, trace: Path | None = None):
    """policy: 'lfu' (halving every 128 touches), 'lfu-h<N>' (every N touches; N = 0: never) or 'lru'."""
    out.mkdir(parents=True, exist_ok=True)
    cap = capacity if capacity is not None else cps.slots(M, q, frac)
    tmp = cps.WORK / "kld" / M / f"{out.name}.logprobs.kld"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    env = {"LLAMA_CPS": "1", "LLAMA_CPS_FACTOR": str(factor), "LLAMA_CPS_PROTECT": str(protect),
           "LLAMA_CPS_CAPACITY": str(cap), "LLAMA_CPS_POLICY": "lru" if policy == "lru" else "lfu",
           "LLAMA_CPS_SEED": "cold",
           "LLAMA_CPS_STATS": str(out / "stats.json"), "LLAMA_CPS_KLD_DUMP": str(cps.WORK / "kld" / M / f"{out.parent.parent.name}__{out.name}.json")}
    if policy.startswith("lfu-h"):
        env["LLAMA_CPS_LFU_HALVE"] = policy[len("lfu-h"):]
    if trace is not None:  # CPS1: selections and misses per routed token, for the offline cache replay
        env["LLAMA_CPS_TRACE"] = str(trace)
    if persistent:  # one cache for the whole run: cold only before the first window, as in the engine
        env["LLAMA_CPS_RESET"] = "0"
        env["LLAMA_CPS_KLD_DUMP"] = env["LLAMA_CPS_KLD_DUMP"].replace(".json", ".persistent.json")
    cmd = [str(cps.BIN_CPS / "llama-perplexity"), "-m", str(cps.mdir(M) / f"exps-{q}.gguf"),
           "-f", str(cps.WIKI / "wiki.test.raw"), "-c", "1024", "-b", "1024", "-ub", "1024", "--chunks", str(chunks),
           "-ngl", "99", "--no-warmup", "--kl-divergence-base", str(tmp)]
    dt = cps.run(cmd, out / "perplexity.log", env)
    idx, r = llama_candidate(t, tmp)
    tmp.unlink()
    w = t.w[idx]
    rows = []
    for i in np.unique(w):
        s = w == i
        rows.append([int(s.sum()), float(r["kld"][s].sum()), float((r["dnll"][s] + t.nll[idx][s]).sum()),
                     float(t.nll[idx][s].sum()), int(r["same"][s].sum())])
    (out / "kld.json").write_text(json.dumps({"n_ctx": 1024, "first": 512, "chunks": rows,
                                              "fields": ["count", "sum_kld", "sum_nll", "sum_nll_base", "n_same_top"],
                                              "reference": "released-BF16 teacher, top-64 + remainder (lower bound)",
                                              "teacher": teacher_path, "mean_teacher_tail": float(r["p_rest"].mean())}))
    r["kld"].astype(np.float32).tofile(env["LLAMA_CPS_KLD_DUMP"] + ".kld.f32")
    meta = {"model": M, "corpus": "wiki", "ctx": 1024, "quant": q, "frac": frac, "factor": str(factor),
            "protect": protect, "policy": policy, "seed": "persistent" if persistent else "cold", "env": env, "cmd": cmd, "seconds": round(dt, 1),
            "llama_commit": cps.git_head(cps.LLAMA), "binary": str(cps.BIN_CPS), "binary_sha256": binary_hashes(),
            "capacity": cap, "chunks": chunks,
            "reference": "released-BF16 teacher (top-64 + remainder)"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--chunks", type=int, required=True)
    ap.add_argument("--types", nargs="+", required=True)
    ap.add_argument("--fracs", nargs="+", type=float, required=True)
    ap.add_argument("--policies", nargs="*", help="factor:protect pairs (default: the pilot set)")
    ap.add_argument("--policy", default="lfu")
    ap.add_argument("--persistent", action="store_true", help="keep the cache across windows (sensitivity check)")
    ap.add_argument("--trace-then", help="write a CPS1 trace per run and start this command on it in the background "
                                         "(trace path and run directory appended)")
    a = ap.parse_args()
    t = Teacher(Path(a.teacher), Path(a.windows))
    res = cps.ROOT / "results" / a.tag / "runs"
    pols = [(f, int(j)) for f, j in (x.split(":") for x in a.policies)] if a.policies else cps.POLICIES
    for q in a.types:
        for frac in a.fracs:
            cap = cps.slots(M, q, frac)
            if cap is None:
                print(f"{q} at budget {frac:g}: infeasible, skipped", flush=True)
                continue
            for factor, protect in (pols if cap < cps.MODELS[M]["n_expert"] else [("1", 2)]):
                rid = cps.run_id(q, frac, factor, protect, a.policy)
                out = res / rid
                if (out / "meta.json").exists():
                    continue
                t0 = time.time()
                tr = cps.WORK / "traces" / f"{rid}.cps1" if a.trace_then else None
                if tr:
                    tr.parent.mkdir(parents=True, exist_ok=True)
                rows = run_one(q, frac, factor, protect, a.policy, a.chunks, out, t, a.teacher, persistent=a.persistent,
                               trace=tr)
                if tr:  # analysed in the background while the next run uses the GPU; the analysis deletes the trace
                    log = open(out / "trace-analysis.log", "w")
                    subprocess.Popen(a.trace_then.split() + [str(tr), str(out)], stdout=log, stderr=subprocess.STDOUT)
                ch = np.array(rows)
                print(f"{rid}: cap {cap}, KLD>= {ch[:, 1].sum() / ch[:, 0].sum():.4f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
