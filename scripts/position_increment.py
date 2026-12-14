#!/usr/bin/env python3
"""Does the Cache-Prior cost grow with distance from the prefill? Bias increment (biased minus unbiased KLD on the
same rows) by decode position, from the per-token KLD dumps of a qwen38_grid tag, with the paired window bootstrap.

Usage: position_increment.py results/qwen38-wiki64 [--frac 0.2202]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

BINS = [(0, 64), (64, 128), (128, 256), (256, 384), (384, 511)]


def load(base: Path, rid: str) -> np.ndarray:
    meta = json.loads((base / "runs" / rid / "meta.json").read_text())
    x = np.fromfile(meta["env"]["LLAMA_CPS_KLD_DUMP"] + ".kld.f32", dtype=np.float32).astype(np.float64)
    ch = np.array(json.loads((base / "runs" / rid / "kld.json").read_text())["chunks"])
    x = x.reshape(len(ch), -1)
    assert np.allclose(x.sum(1), ch[:, 1], rtol=1e-4), f"{rid}: rows are not window-major"
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag_dir")
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.125, 0.2202, 0.25])
    a = ap.parse_args()
    base = Path(a.tag_dir)
    idx = np.random.default_rng(20261106).integers(0, 64, size=(2000, 64))
    lines = ["# Bias increment by decode position", "",
             "Biased minus unbiased KLD on the same rows (same arm, budget and windows), mean over windows by decode",
             "position (0 = first token after the 512-token prefill). 95% paired window-bootstrap CIs. Late minus early:",
             "positions 256-510 minus 0-127. Exploratory, not pre-registered.", "",
             "| Arm | Slots | Policy | " + " | ".join(f"{lo}-{hi - 1}" for lo, hi in BINS) + " | Late − early |",
             "|---|---:|---|" + "---|" * (len(BINS) + 1)]
    for q in ("q2mix", "q4_k"):
        for f in a.fracs:
            o = cps.run_id(q, f, "1", 2, "lfu")
            if not (base / "runs" / o / "meta.json").exists():
                continue
            B = load(base, o)
            for fac, j in (("2", 2), ("4", 1), ("inf", 1)):
                rid = cps.run_id(q, f, fac, j, "lfu")
                A = load(base, rid)
                cells = []
                for lo, hi in BINS:
                    d = (A[:, lo:hi] - B[:, lo:hi]).mean(1)
                    bs = d[idx].mean(1)
                    cells.append(f"{d.mean():+.4f} [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}]")
                late = (A[:, 256:] - B[:, 256:]).mean(1) - (A[:, :128] - B[:, :128]).mean(1)
                bl = late[idx].mean(1)
                cells.append(f"{late.mean():+.4f} [{np.quantile(bl, .025):+.3f}, {np.quantile(bl, .975):+.3f}]")
                cap = json.loads((base / "runs" / rid / "meta.json").read_text())["capacity"]
                lines.append(f"| {q.upper()} | {cap} | {fac}:{j} | " + " | ".join(cells) + " |")
    (base / "position_increment.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
