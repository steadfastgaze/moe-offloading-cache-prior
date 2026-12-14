#!/usr/bin/env python3
"""Exact forms of instrument tests 2 and 4 on a deterministic CPU build.

On Metal, tests 2 and 4 can only pass within a tolerance: the fused top-k kernel and the batch-size dependent
matmul kernels change the last bits of the router probabilities. This script repeats them on CPU builds where
every op computes each output element in the same order whatever the batch size:

  cmake -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF -DGGML_ACCELERATE=OFF \\
        -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod

and with flash attention off (the CPU flash-attention kernel switches to a tiled path for batched queries).
The stock binary is the same configuration built from `git archive d38bea3422`.

2. factor 1 reproduces stock: stock vs patched-off (full printed output) and patched-off vs patched factor 1,
   at full capacity and at a constrained cache (per-token KLD, bit for bit)
4. batched teacher-forced selections equal ubatch=1 sequential ones: traces and per-token KLD, bit for bit,
   for unbiased and biased configurations; the near-tie rate is reported

Usage: run_tests_cpudet.py <model> <quant> [--frac 0.25]
Writes results/tests/<model>-<quant>-cpudet.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
from run_tests import counters, summary, token_cmp  # noqa: E402

BIN = cps.LLAMA / "build-cpudet" / "bin"
STOCK_SRC = cps.WORK / "src" / "llama-stock-d38bea3422"
BIN_STOCK = STOCK_SRC / "build-cpudet" / "bin"
ARGS = ["-fa", "off"]


def printed(log: Path) -> list[str]:
    """Every numeric result line llama-perplexity prints (per-chunk table and final statistics)."""
    keep = re.compile(r"^\s*\d+\s+[\d.]+\s+±|^(Mean|Median|Maximum|Minimum|RMS|Same top|\s*\d+\.\d+%)")
    return [ln.rstrip() for ln in log.read_text().splitlines() if keep.search(ln)]


def system_info(log: Path) -> str:
    m = re.search(r"system_info: (.*)", log.read_text())
    return m.group(1).strip() if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("quant")
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--corpus", default="wiki")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--only", nargs="*", default=["2", "4"])
    a = ap.parse_args()
    m, q = a.model, a.quant
    out = cps.ROOT / "results" / "tests" / f"{m}-{q}-cpudet.json"
    tdir = cps.WORK / "tests" / f"{m}-{q}-cpudet"
    res = json.loads(out.read_text()) if out.exists() else {}
    res["llama_commit"] = cps.git_head(cps.LLAMA)
    res["stock_source"] = "git archive d38bea3422"
    res["flags"] = ("GGML_METAL=OFF GGML_BLAS=OFF GGML_LLAMAFILE=OFF GGML_CPU_REPACK=OFF GGML_ACCELERATE=OFF "
                    "GGML_NATIVE=OFF GGML_CPU_ARM_ARCH=armv8.2-a+dotprod; run with -fa off")
    n_expert = cps.MODELS[m]["n_expert"]
    cap = cps.slots(m, q, a.frac)
    base8 = cps.mdir(m) / f"base-{a.corpus}-c{a.ctx}-n8.kld"
    run = dict(model=m, corpus=a.corpus, ctx=a.ctx, q=q, base=base8, extra_args=ARGS)

    if "2" in a.only:
        stock = cps.kld_run(**run, out_dir=tdir / "t2_stock", binary=BIN_STOCK, cps=False)
        off = cps.kld_run(**run, out_dir=tdir / "t2_patched_off", binary=BIN, cps=False)
        on_full = cps.kld_run(**run, out_dir=tdir / "t2_factor1_full", binary=BIN, capacity=n_expert, factor="1")
        on_cap = cps.kld_run(**run, out_dir=tdir / f"t2_factor1_cap{cap}", binary=BIN, capacity=cap, factor="1")
        ps, po = printed(stock / "perplexity.log"), printed(off / "perplexity.log")
        res["test2_factor1_reproduces_stock"] = {
            "system_info": {"stock": system_info(stock / "perplexity.log"), "patched": system_info(off / "perplexity.log")},
            "summaries": {k: summary(d / "perplexity.log") for k, d in
                          (("stock", stock), ("patched_off", off), ("factor1_full", on_full), (f"factor1_cap{cap}", on_cap))},
            "stock_vs_patched_off_printed_lines": len(ps),
            "stock_eq_patched_off_all_printed": ps == po,
            "tokens_patched_off_vs_factor1_full": token_cmp(off, on_full),
            f"tokens_patched_off_vs_factor1_cap{cap}": token_cmp(off, on_cap),
            f"factor1_cap{cap}_counters": counters(on_cap),
        }

    if "4" in a.only:
        t4 = {}
        configs = (("unbiased", "1", 2, "lfu", cap), ("f2_j1", "2", 1, "lfu", cap), ("inf_j1", "inf", 1, "lfu", cap),
                   ("lru_f4_j2", "4", 2, "lru", int(cap * 1.5)))
        for label, factor, protect, policy, c in configs:
            dirs = {}
            for ub in (a.ctx, 1):
                name = f"cpudet_t4_{m}_{label}_ub{ub}"
                dirs[ub] = cps.kld_run(**run, out_dir=tdir / name, binary=BIN, capacity=c, factor=factor,
                                       protect=protect, policy=policy, ubatch=ub, trace=True)
            cmp = subprocess.run([sys.executable, str(Path(__file__).parent / "compare_traces.py"),
                                  str(cps.WORK / "traces" / f"cpudet_t4_{m}_{label}_ub{a.ctx}.bin"),
                                  str(cps.WORK / "traces" / f"cpudet_t4_{m}_{label}_ub1.bin")],
                                 capture_output=True, text=True)
            t4[label] = {"capacity": c, "factor": factor, "protect": protect, "policy": policy,
                         "compare": json.loads(cmp.stdout) if cmp.returncode == 0 else cmp.stdout + cmp.stderr,
                         "tokens": token_cmp(dirs[a.ctx], dirs[1]),
                         "counters_equal": counters(dirs[a.ctx]) == counters(dirs[1]),
                         "decode_biased": counters(dirs[a.ctx])["decode_biased"],
                         "decode_changed": counters(dirs[a.ctx])["decode_changed"]}
        res["test4_batched_vs_sequential"] = t4

    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
