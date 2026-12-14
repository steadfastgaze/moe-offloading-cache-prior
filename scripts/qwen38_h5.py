#!/usr/bin/env python3
"""H5, simulator side: Qwen3.8-Flash-Next in llama.cpp on the same Q2 GGUF that MoEspresso records.

Reference: unbiased logits of the same GGUF (direct divergence, as in the engine comparison). Windows are the
first 16 wikitext-2 test chunks of 1024 tokens; scored rows are logits at positions 512..1022, the engine's
decode rows with prefill 512 and 511 steps.

Usage: qwen38_h5.py [--only base tests runs]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

M, Q = "qwen38", "q2mix"
D = cps.mdir(M)
RES = cps.ROOT / "results" / "qwen38-h5"


def base(chunks: int, out: Path):
    if out.exists():
        return
    cps.run([str(cps.BIN_CPS / "llama-perplexity"), "-m", str(D / f"exps-{Q}.gguf"), "-f", str(cps.WIKI / "wiki.test.raw"),
             "-c", "1024", "-b", "1024", "--chunks", str(chunks), "--kl-divergence-base", str(out), "-ngl", "99",
             "--no-warmup"], out.with_suffix(".log"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["base", "tests", "runs"])
    a = ap.parse_args()
    b16 = D / "base-wiki-c1024-n16.kld"
    if "base" in a.only:
        base(16, b16)
        base(2, D / "base-wiki-c1024-n2.kld")
    if "tests" in a.only:
        # full capacity, seeded resident: zero misses and zero changed routes
        t3 = cps.kld_run(M, "wiki", 1024, Q, capacity=512, factor="2", protect=2, seed="full", base=b16,
                         out_dir=cps.WORK / "tests" / "qwen38-q2mix" / "t3_full_seeded_factor2")
        from run_tests import counters
        c = counters(t3)
        (cps.ROOT / "results" / "tests").mkdir(parents=True, exist_ok=True)
        (cps.ROOT / "results" / "tests" / "qwen38-q2mix-t3.json").write_text(json.dumps(
            {"test": "full capacity, seeded resident, factor 2", "counters": c,
             "zero_misses": c["prefill_misses"] == 0 and c["decode_misses"] == 0,
             "zero_changed": c["decode_changed"] == 0 and c["decode_biased"] == 0}, indent=1))
        subprocess.run([sys.executable, str(Path(__file__).parent / "run_replay.py"), M, Q, "--chunks-suffix=-n2",
                        "--configs", "1:2:223:lfu", "2:2:223:lfu", "inf:1:223:lfu"], check=True)
    # Reference for the runs: the instrument path at factor 1 and full capacity, ubatch 1024. On this model the
    # stock Metal routing path differs from the instrument path by 0.013 KLD even with fusion off (results/
    # qwen38-h5/floor); against a same-path reference the factor-1 control is exactly 0.
    bcps = D / "base-cpsf1-wiki-c1024-n16.kld"
    if "runs" in a.only:
        runs = [("c223_f1_j2_cold", 223, "1", 2, {}), ("c223_f2_j2_cold", 223, "2", 2, {}),
                ("c223_f2_j2_warm", 223, "2", 2, {"LLAMA_CPS_RESET": "0"}), ("c128_f2_j2_cold", 128, "2", 2, {}),
                ("c384_f2_j2_cold", 384, "2", 2, {}), ("c223_f1_j2_warm", 223, "1", 2, {"LLAMA_CPS_RESET": "0"})]
        for name, cap, f, j, env in runs:
            out = RES / "runs" / name
            if (out / "meta.json").exists():
                continue
            cps.kld_run(M, "wiki", 1024, Q, capacity=cap, factor=f, protect=j, base=bcps, out_dir=out,
                        extra_env=env | {"LLAMA_CPS_KLD_DUMP": str(cps.WORK / "kld" / M / f"h5_{name}.json")})
            print(name, flush=True)


if __name__ == "__main__":
    main()
