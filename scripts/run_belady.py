#!/usr/bin/env python3
"""Belady (exact-routing) traffic bound for a model's arms, as in the pilot.

One traced run with original routing per arm (routing does not depend on residency), then offline_traffic.py
replays the trace at every budget's slot count with LFU, LRU and Belady eviction. Offline LFU must reproduce
the instrument's own counters (a consistency check on the trace).

Usage: run_belady.py MODEL --tag oos-MODEL-wiki --types q4_k iq3_s
Writes results/<tag>/offline/traffic_<quant>.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

FRACS = (0.125, 0.25, 0.375, 0.5, 0.75)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--types", nargs="+", required=True)
    a = ap.parse_args()
    m = cps.MODELS[a.model]
    out_dir = cps.ROOT / "results" / a.tag / "offline"
    out_dir.mkdir(parents=True, exist_ok=True)
    for q in a.types:
        out = out_dir / f"traffic_{q}.json"
        if out.exists():
            continue
        name = f"belady_{a.model}_{q}"
        d = cps.kld_run(a.model, "wiki", 1024, q, capacity=m["n_expert"], factor="1", trace=True,
                        out_dir=cps.WORK / "tests" / "belady" / name)
        stats = json.loads((d / "stats.json").read_text())
        bpe = stats["layers"][0]["bytes_per_expert"]
        caps = sorted({c for f in FRACS if (c := cps.slots(a.model, q, f)) is not None})
        r = subprocess.run([sys.executable, str(Path(__file__).parent / "offline_traffic.py"),
                            str(cps.WORK / "traces" / f"{name}.bin"), "--capacities", *map(str, caps),
                            "--bytes-per-expert", str(bpe), "--n-expert", str(m["n_expert"])],
                           capture_output=True, text=True, check=True)
        out.write_text(json.dumps(json.loads(r.stdout.strip().splitlines()[-1]), indent=1))
        (cps.WORK / "traces" / f"{name}.bin").unlink()  # large; the offline results are what is kept
        print(q, "done", flush=True)


if __name__ == "__main__":
    main()
