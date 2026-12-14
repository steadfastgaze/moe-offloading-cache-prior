#!/usr/bin/env python3
"""Cache-unaware baseline: top-k reduction (original routing, k-1 and k-2 experts) vs the same arm's Cache-Prior
frontier at equal decode traffic (log-log interpolation along the frontier, as in analyze.matched).

Usage: topk_compare.py results/oos-MODEL-wiki   (reads results/oos-MODEL-wiki-topk/runs, writes .../topk_compare.md)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze import front_of, interp, load_run  # noqa: E402

base = Path(sys.argv[1])
grid = json.loads((base / "summary.json").read_text())["rows"]
lines = ["# Top-k reduction vs Cache-Prior at equal traffic", "",
         "Ratio = Cache-Prior frontier KLD / top-k-reduction KLD at the top-k run's traffic (same arm, same budget).",
         "< 1: Cache-Prior is cheaper.", "", "| Arm | Budget | k | MiB/token | KLD top-k | KLD Cache-Prior | Ratio |", "|---|---|---|---|---|---|---|"]
for d in sorted((base.parent / (base.name + "-topk") / "runs").iterdir()):
    r = load_run(d)
    if not r:
        continue
    m = r["meta"]
    ch = r["chunks"]
    kld = ch[:, 1].sum() / ch[:, 0].sum()
    t = r["bytes_per_token"] / 2**20
    fh = front_of([x for x in grid if x["quant"] == m["quant"] and x["frac"] == m["frac"]])
    cp = interp(fh, t, "mib_per_token", "kld", [x["kld"] for x in fh])
    lines.append(f"| {m['quant'].upper()} | {m['frac']:g} | {m['topk']} | {t:.1f} | {kld:.4f} | "
                 f"{'out of range' if cp is None else f'{cp:.4f}'} | {'' if cp is None else f'{cp / kld:.2f}'} |")
(base.parent / (base.name + "-topk") / "topk_compare.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
