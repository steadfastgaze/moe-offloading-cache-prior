#!/usr/bin/env python3
"""Repeat part of a pilot grid on the deterministic CPU build (see run_tests_cpudet.py), where batched
teacher-forced selections are exactly the sequential decode selections, to check that the Metal results do
not depend on Metal numerics.

Usage: check_cpudet.py <model> --tag <results tag> --frac 0.25 --runs q4_k:1:2 q4_k:2:2 iq2_s:1:2 ...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
from run_tests_cpudet import ARGS, BIN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="quant:factor:protect")
    ap.add_argument("--corpus", default="wiki")
    ap.add_argument("--ctx", type=int, default=1024)
    a = ap.parse_args()
    res = cps.ROOT / "results" / a.tag / "runs"
    dump = cps.WORK / "kld" / a.tag
    dump.mkdir(parents=True, exist_ok=True)
    for spec in a.runs:
        q, factor, protect = spec.split(":")
        rid = cps.run_id(q, a.frac, factor, int(protect), "lfu")
        if (res / rid / "meta.json").exists():
            continue
        t0 = time.time()
        cps.kld_run(a.model, a.corpus, a.ctx, q, frac=a.frac, factor=factor, protect=int(protect), out_dir=res / rid,
                    binary=BIN, extra_args=ARGS, extra_env={"LLAMA_CPS_KLD_DUMP": str(dump / f"{rid}.json")})
        print(f"{rid}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
