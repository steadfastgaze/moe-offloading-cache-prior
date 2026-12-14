#!/usr/bin/env python3
"""Sizing inputs for a confirmatory on-policy KLD run, from the pilot's per-question files.

Post hoc: written after the pilot's numbers existed, and not part of the pilot's fixed report. For the pair of interest it gives the difference
and its standard error over questions, the ratio of the two KLDs, the number of questions where the difference is
negative, and the standard error projected to other numbers of questions (SE times sqrt(n pilot / n)); on each
configuration's own answers and on the all-resident configuration's answers. Same bootstrap as the pilot's tables.
Writes results/qwen38-onpolicy/sizing.md.

Usage: onpolicy_size.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import onpolicy_analyze as oa  # noqa: E402
import onpolicy_windows as ow  # noqa: E402

A, B = oa.INTEREST
PART = {"gsm8k": 48, "humaneval": 24}  # questions per part of the draft amendment
TEXTS = {"own answers": "{c}", "the all-resident configuration's answers": "{c}__on__" + ow.CEILING}


def main():
    L = ["# Pilot: sizing inputs for a confirmatory run", "",
         "**Pilot, not evidence, and post hoc:** computed after the pilot's numbers existed; not part of its fixed",
         f"report. Pair: `{A}` minus `{B}`. Intervals are 95% bootstraps over questions, as in `pilot.md`.", ""]
    for task in ow.PILOT:
        L += [f"## {task}", "",
              "| Text | Questions | Difference in KLD | SE | Ratio of the two KLDs | Questions with a negative difference |",
              "|---|---:|---:|---:|---:|---:|"]
        proj = []
        for label, name in TEXTS.items():
            a, b = oa.load(task, name.format(c=A)), oa.load(task, name.format(c=B))
            assert a["id"] == b["id"]
            n = len(a["id"])
            idx = np.random.default_rng(oa.SEED).integers(0, n, size=(oa.B, n))
            pa, ra = oa.ratio(a["kld"], a["rows"], idx)
            pb, rb = oa.ratio(b["kld"], b["rows"], idx)
            d = oa.ci(pa - pb, ra - rb)
            r = oa.ci(pa / pb, ra / rb)
            neg = int((a["kld"] / a["rows"] < b["kld"] / b["rows"]).sum())
            L.append(f"| {label} | {n} | {oa.sign(d)} | {d['se']:.5f} | {oa.f(r, 3)} | {neg} of {n} |")
            proj.append((label, n, d))
        L += ["", "Projected standard error of the difference, if the spread between questions is the pilot's:", "",
              "| Text | Questions | SE | Half the pilot's difference, in SE |", "|---|---:|---:|---:|"]
        for label, n, d in proj:
            for parts in (1, 2, 3):
                m = parts * PART[task]
                se = d["se"] * (n / m) ** 0.5
                L.append(f"| {label} | {m} | {se:.5f} | {abs(d['value']) / 2 / se:.1f} |")
        L.append("")
    out = oa.RES / "sizing.md"
    out.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
