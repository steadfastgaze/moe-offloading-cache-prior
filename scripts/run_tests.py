#!/usr/bin/env python3
"""Instrument tests 2-4 (test 1, selector parity, is scripts/cps_parity).

2. factor 1 reproduces stock KLD: stock binary vs patched binary with the instrument off and on
3. full capacity, seeded resident: zero misses, zero changed routes, KLD identical to factor 1
4. batched teacher-forced selections equal ubatch=1 sequential ones (traces), biased and unbiased

Usage: run_tests.py <model> <quant> [--frac 0.25] [--trace-chunks 8]
Writes results/tests/<model>-<quant>.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

SUMMARY = {
    "ppl_q": r"Mean PPL\(Q\)\s*:\s*([\d.]+)",
    "kld_mean": r"Mean\s+KLD:\s*([\d.]+)",
    "kld_max": r"Maximum KLD:\s*([\d.]+)",
    "kld_p99": r"99\.0%\s+KLD:\s*([\d.]+)",
    "same_top": r"Same top p:\s*([\d.]+)",
}


def summary(log: Path) -> dict:
    text = log.read_text()
    return {k: (m.group(1) if (m := re.search(p, text)) else None) for k, p in SUMMARY.items()}


def chunks(run_dir: Path):
    return json.loads((run_dir / "kld.json").read_text())["chunks"]


def tokens(run_dir: Path) -> np.ndarray:
    """Per-token KLD in evaluation order; unlike the per-chunk sums it does not depend on thread scheduling."""
    dump = json.loads((run_dir / "meta.json").read_text())["env"]["LLAMA_CPS_KLD_DUMP"]
    return np.fromfile(dump + ".kld.f32", dtype=np.float32)


def token_cmp(a: Path, b: Path) -> dict:
    x, y = tokens(a), tokens(b)
    d = np.abs(x.astype(np.float64) - y)
    return {"n": int(len(x)), "identical_frac": float(np.mean(x == y)), "max_abs_diff": float(d.max()),
            "mean_kld_a": float(x.mean()), "mean_kld_b": float(y.mean()),
            "tokens_diff_gt_1e-3": int(np.sum(d > 1e-3))}


def counters(run_dir: Path) -> dict:
    s = json.loads((run_dir / "stats.json").read_text())
    tot = {}
    for layer in s["layers"]:
        for ph in ("prefill", "decode"):
            for k, v in layer[ph].items():
                tot[f"{ph}_{k}"] = tot.get(f"{ph}_{k}", 0) + v
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("quant")
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--corpus", default="wiki")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--only", nargs="*", default=["2", "3", "4"])
    a = ap.parse_args()
    m, q = a.model, a.quant
    out = cps.ROOT / "results" / "tests"
    tdir = cps.WORK / "tests" / f"{m}-{q}"
    n_expert = cps.MODELS[m]["n_expert"]
    res_path = out / f"{m}-{q}.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    res["llama_commit"] = cps.git_head(cps.LLAMA)

    if "2" in a.only:
        stock = cps.kld_run(m, a.corpus, a.ctx, q, out_dir=tdir / "t2_stock", binary=cps.BIN_STOCK, cps=False)
        off = cps.kld_run(m, a.corpus, a.ctx, q, out_dir=tdir / "t2_patched_off", cps=False)
        on = cps.kld_run(m, a.corpus, a.ctx, q, out_dir=tdir / "t2_patched_factor1", capacity=n_expert, factor="1")
        s = {k: summary(d / "perplexity.log") for k, d in (("stock", stock), ("patched_off", off), ("patched_factor1", on))}
        res["test2_factor1_reproduces_stock"] = {
            "summaries": s,
            "stock_eq_patched_off": s["stock"] == s["patched_off"],
            "stock_eq_patched_factor1": s["stock"] == s["patched_factor1"],
            "tokens_patched_off_vs_factor1": token_cmp(off, on),
            "factor1_counters": counters(on),
        }
        # the stock Metal path fuses softmax + top-k + weight gather into one kernel; the custom op breaks that
        # fusion. With fusion disabled in both runs, the two paths must agree token for token.
        nf = {"GGML_METAL_FUSION_DISABLE": "1"}
        stock_nf = cps.kld_run(m, a.corpus, a.ctx, q, out_dir=tdir / "t2_stock_nofusion", binary=cps.BIN_STOCK,
                               cps=False, extra_env=nf)
        off_nf = cps.kld_run(m, a.corpus, a.ctx, q, out_dir=tdir / "t2_patched_off_nofusion", cps=False, extra_env=nf)
        on_nf = cps.kld_run(m, a.corpus, a.ctx, q, out_dir=tdir / "t2_patched_factor1_nofusion", capacity=n_expert,
                            factor="1", extra_env=nf)
        t2 = res["test2_factor1_reproduces_stock"]
        t2["summaries_nofusion"] = {k: summary(d / "perplexity.log") for k, d in
                                    (("stock", stock_nf), ("patched_off", off_nf), ("patched_factor1", on_nf))}
        t2["nofusion_stock_eq_patched_off"] = t2["summaries_nofusion"]["stock"] == t2["summaries_nofusion"]["patched_off"]
        t2["tokens_nofusion_patched_off_vs_factor1"] = token_cmp(off_nf, on_nf)

    if "3" in a.only:
        full = cps.kld_run(m, a.corpus, a.ctx, q, out_dir=tdir / "t3_full_seeded_factor2", capacity=n_expert,
                           factor="2", protect=2, seed="full")
        c = counters(full)
        ref = tdir / "t2_patched_factor1"
        res["test3_full_capacity"] = {
            "counters": c,
            "zero_misses": c["prefill_misses"] == 0 and c["decode_misses"] == 0,
            "zero_changed": c["decode_changed"] == 0 and c["decode_biased"] == 0,
            "tokens_vs_factor1": token_cmp(ref, full),
        }

    if "4" in a.only:
        base8 = cps.mdir(m) / f"base-{a.corpus}-c{a.ctx}-n8.kld"
        if not base8.exists():
            subprocess.run([sys.executable, str(Path(__file__).parent / "cps.py"), "base", m, "--corpus", a.corpus,
                            "--ctx", str(a.ctx), "--chunks", "8", "--suffix=-n8"], check=True)
        cap = cps.slots(m, q, a.frac)
        t4 = {}
        for label, factor, protect in (("unbiased", "1", 2), ("biased_f2_j1", "2", 1)):
            dirs = {}
            for ub in (a.ctx, 1):
                name = f"t4_{label}_ub{ub}"
                dirs[ub] = cps.kld_run(m, a.corpus, a.ctx, q, out_dir=tdir / name, capacity=cap, factor=factor,
                                       protect=protect, ubatch=ub, trace=True, base=base8)
            cmp = subprocess.run([sys.executable, str(Path(__file__).parent / "compare_traces.py"),
                                  str(cps.WORK / "traces" / f"t4_{label}_ub{a.ctx}.bin"),
                                  str(cps.WORK / "traces" / f"t4_{label}_ub1.bin")], capture_output=True, text=True)
            t4[label] = {"capacity": cap, "factor": factor, "protect": protect,
                         "compare": json.loads(cmp.stdout) if cmp.returncode == 0 else cmp.stdout + cmp.stderr,
                         "kld_batched": summary(dirs[a.ctx] / "perplexity.log"),
                         "kld_ubatch1": summary(dirs[1] / "perplexity.log")}
        res["test4_batched_vs_sequential"] = t4

    out.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "llama_commit"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
