#!/usr/bin/env python3
"""Exact replay test (test 4, replay form) on the measuring binary.

Each configuration runs batched with CPS2 traces (the router probabilities every layer saw), then
scripts/replay_check.py replays every layer sequentially with an independent selector and cache.

Usage: run_replay.py <model> <quant> --chunks-suffix=-n8 --configs 2:1:16:lfu inf:1:16:lfu 4:2:24:lru
Writes results/tests/<model>-<quant>-replay.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("quant")
    ap.add_argument("--chunks-suffix", required=True, help="suffix of the reference logits file, e.g. -n8")
    ap.add_argument("--configs", nargs="+", required=True, help="factor:protect:capacity:policy")
    ap.add_argument("--corpus", default="wiki")
    ap.add_argument("--ctx", type=int, default=1024)
    a = ap.parse_args()
    m, q = a.model, a.quant
    base = cps.mdir(m) / f"base-{a.corpus}-c{a.ctx}{a.chunks_suffix}.kld"
    out = cps.ROOT / "results" / "tests" / f"{m}-{q}-replay.json"
    res = {"test": "exact replay of batched traces by an independent sequential implementation",
           "binary": str(cps.BIN_CPS), "llama_commit": cps.git_head(cps.LLAMA), "model": f"{m} {q}",
           "base": base.name, "results": {}}
    for spec in a.configs:
        factor, protect, cap, policy = spec.split(":")
        name = f"replay_{m}_f{factor}_j{protect}_c{cap}_{policy}"
        d = cps.kld_run(m, a.corpus, a.ctx, q, capacity=int(cap), factor=factor, protect=int(protect), policy=policy,
                        trace=True, base=base, out_dir=cps.WORK / "tests" / "replay" / name,
                        extra_env={"LLAMA_CPS_TRACE_PROBS": "1"})
        trace = cps.WORK / "traces" / f"{name}.bin"
        r = subprocess.run([sys.executable, str(Path(__file__).parent / "replay_check.py"), str(trace),
                            "--factor", factor, "--protect", protect,
                            "--capacity", cap, "--policy", policy, "--n-prefill", str(a.ctx // 2)],
                           capture_output=True, text=True, check=True)
        rr = json.loads(r.stdout)
        stats = json.loads((d / "stats.json").read_text())
        rr["instrument_token_counts_consistent"] = stats.get("token_counts_consistent")
        res["results"][f"f{factor}_j{protect}_c{cap}_{policy}"] = rr
        print(name, rr["exact"], rr["records"], flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
