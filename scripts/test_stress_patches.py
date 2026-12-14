#!/usr/bin/env python3
"""Instrument tests required by Amendment 2 before its grid counts (results/tests/stress-instrument.json).

A. Reproduction: build-cps-stress with LLAMA_CPS_TOKENS (Amendment 1's 64 windows as a token stream),
   LLAMA_CPS_FIRST=512 and the log-probs streamed through a pipe reproduces Amendment 1's Q4_K 2:2 run at 112 slots
   bit for bit: per-row KLD and the instrument's counters.
B. The same build without the new variables (tokenizing -f, default first), also through a pipe: identical too.
C. New stream, context 2048, first 64: zero misses and no rerouting at full capacity with a seeded resident cache.
D. New stream, context 2048, first 64, 112 slots: exact replay of CPS2 traces by the independent selector and cache
   for original, 2:2 and x-inf/1, with a cold cache per window and with one cache across windows.

Usage: test_stress_patches.py [A B C D]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
from stress_grid import BIN, STRESS, score_stream  # noqa: E402
from teacher_kld import Teacher  # noqa: E402

M = "qwen38"
OUT = cps.ROOT / "results" / "tests" / "stress-instrument.json"
TMP = cps.WORK / "tests" / "stress"
REF = cps.ROOT / "results" / "qwen38-wiki64" / "runs" / "q4_k__m0.2202__a2_j2__lfu"


def base_env(cap, factor, protect, stats):
    return {"LLAMA_CPS": "1", "LLAMA_CPS_FACTOR": factor, "LLAMA_CPS_PROTECT": str(protect), "LLAMA_CPS_CAPACITY": str(cap),
            "LLAMA_CPS_POLICY": "lfu", "LLAMA_CPS_SEED": "cold", "LLAMA_CPS_STATS": str(stats)}


def llama(q, ctx, chunks, env, log, fifo=None):
    cmd = [str(BIN / "llama-perplexity"), "-m", str(cps.mdir(M) / f"exps-{q}.gguf"), "-f", str(cps.WIKI / "wiki.test.raw"),
           "-c", str(ctx), "-b", str(ctx), "-ub", str(ctx), "--chunks", str(chunks), "-ngl", "99", "--no-warmup"]
    if fifo:
        cmd += ["--kl-divergence-base", str(fifo)]
    f = open(log, "w")
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env})


def counters(stats):
    s = json.loads(Path(stats).read_text())
    return {f"{ph}_{k}": sum(l[ph][k] for l in s["layers"]) for ph in ("prefill", "decode")
            for k in ("tokens", "misses", "changed", "biased")}


def test_reproduction(use_new: bool):
    t = Teacher(cps.WORK / "teacher" / "run-w64" / "head.npz", cps.WORK / "teacher" / "windows-w64.json")
    wins = json.loads((cps.WORK / "teacher" / "windows-w64.json").read_text())["windows"]
    toks = np.concatenate([np.asarray(w["input_ids"] + w["target_ids"][-1:], dtype="<i4") for w in wins])
    tf = TMP / "tokens-w64.i32"
    toks.tofile(tf)
    name = "A" if use_new else "B"
    fifo = TMP / f"{name}.fifo"
    fifo.unlink(missing_ok=True)
    os.mkfifo(fifo)
    env = base_env(112, "2", 2, TMP / f"{name}-stats.json")
    if use_new:
        env.update({"LLAMA_CPS_TOKENS": str(tf), "LLAMA_CPS_FIRST": "512"})
    p = llama("q4_k", 1024, 64, env, TMP / f"{name}.log", fifo)
    with open(fifo, "rb") as f:
        r = score_stream(t, f, 512, list(range(64)), toks)
    rc = p.wait()
    fifo.unlink()
    ref = np.fromfile(json.loads((REF / "meta.json").read_text())["env"]["LLAMA_CPS_KLD_DUMP"] + ".kld.f32", dtype=np.float32)
    same_kld = bool(np.array_equal(r["kld"].astype(np.float32), ref))
    s_new = json.loads((TMP / f"{name}-stats.json").read_text())["layers"]
    s_ref = json.loads((REF / "stats.json").read_text())["layers"]
    return {"returncode": rc, "rows": int(len(ref)), "per_row_kld_identical": same_kld,
            "max_abs_diff": float(np.abs(r["kld"].astype(np.float32) - ref).max()), "stats_identical": s_new == s_ref,
            "pass": rc == 0 and same_kld and s_new == s_ref}


def test_full_capacity():
    env = base_env(512, "2", 2, TMP / "C-stats.json")
    env.update({"LLAMA_CPS_SEED": "full", "LLAMA_CPS_TOKENS": str(STRESS / "tokens-g.i32"), "LLAMA_CPS_FIRST": "64"})
    rc = llama("q4_k", 2048, 2, env, TMP / "C.log").wait()
    c = counters(TMP / "C-stats.json")
    return {"returncode": rc, "counters": c, "pass": rc == 0 and c["prefill_misses"] == 0 and c["decode_misses"] == 0
            and c["decode_changed"] == 0 and c["decode_tokens"] == 48 * 2 * (2048 - 64)}  # summed over the 48 layers


def test_replay():
    res = {}
    for persistent in (False, True):
        for factor, protect in (("1", 2), ("2", 2), ("inf", 1)):
            name = f"D-f{factor}-j{protect}-{'persistent' if persistent else 'cold'}"
            trace = TMP / f"{name}.cps2"
            env = base_env(112, factor, protect, TMP / f"{name}-stats.json")
            env.update({"LLAMA_CPS_TOKENS": str(STRESS / "tokens-g.i32"), "LLAMA_CPS_FIRST": "64",
                        "LLAMA_CPS_TRACE": str(trace), "LLAMA_CPS_TRACE_PROBS": "1"})
            if persistent:
                env["LLAMA_CPS_RESET"] = "0"
            rc = llama("q4_k", 2048, 2, env, TMP / f"{name}.log").wait()
            cmd = [sys.executable, str(Path(__file__).parent / "replay_check.py"), str(trace), "--factor",
                   "inf" if factor == "inf" else factor, "--protect", str(protect), "--capacity", "112", "--n-prefill", "64"]
            if persistent:
                cmd.append("--persistent")
            out = subprocess.run(cmd, capture_output=True, text=True)
            r = json.loads(out.stdout) if out.returncode == 0 else {"error": out.stderr[-2000:]}
            r["returncode"] = rc
            res[name] = r
            trace.unlink(missing_ok=True)
    return {"runs": res, "pass": all(r.get("exact") and r["returncode"] == 0 for r in res.values())}


def main():
    which = sys.argv[1:] or ["A", "B", "C", "D"]
    TMP.mkdir(parents=True, exist_ok=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.update({"binary": str(BIN), "llama_commit": cps.git_head(cps.LLAMA)})
    if "A" in which:
        res["A_reproduction_new_inputs"] = test_reproduction(True)
    if "B" in which:
        res["B_reproduction_default_inputs"] = test_reproduction(False)
    if "C" in which:
        res["C_full_capacity_ctx2048_first64"] = test_full_capacity()
    if "D" in which:
        res["D_exact_replay_ctx2048_first64"] = test_replay()
    res["pass"] = all(v.get("pass") for k, v in res.items() if isinstance(v, dict))
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v.get("pass") if isinstance(v, dict) else v for k, v in res.items()}, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
