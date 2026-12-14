#!/usr/bin/env python3
"""Why generation test 1 (instrument at factor 1 = instrument off) fails: a diagnostic, not a test.

Reruns test 1's pairs (Q2 mix at 223 slots, Q4_K at 112, instrument at factor 1 vs off) on the same 8 GSM8K prompts
with the driver's --top2 dump, and measures, per prompt:
- on the shared prefix (identical context in both paths): the difference between the paths' top-1 logits, i.e. the
  numerical noise between the two routing paths;
- at the first divergence: whether the two paths chose between the same two tokens in swapped order, and the top-1
  minus top-2 margin in each path;
- for scale: the distribution of the margin over all shared steps.

Output: results/tests/generation-path-divergence.json.
Usage: diag_path_divergence.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
import generation_grid as gg  # noqa: E402

N = 8
D = cps.WORK / "generation" / "diag"
F1 = {"LLAMA_CPS_FACTOR": "1", "LLAMA_CPS_PROTECT": "2"}


def go(name, config, env_over=None, instrument=True):
    d = D / name
    if d.exists():
        shutil.rmtree(d)  # created by this script
    gg.run("gsm8k", config, d, d / "stats", env_over=env_over, limit=N, instrument=instrument, extra=["--top2"])
    return {g["id"]: g for g in gg.read_jsonl(d / "generations.jsonl")}


def compare(a, b):
    """a, b: generations of the same prompts on two paths, with top2 per step."""
    per, noise, margins = [], [], []
    for q in a:
        ta, tb = np.array(a[q]["top2"]), np.array(b[q]["top2"])  # rows [id1, l1, id2, l2]
        n = min(len(ta), len(tb))
        div = next((i for i in range(n) if ta[i, 0] != tb[i, 0]), None)
        shared = n if div is None else div
        noise += list(np.abs(ta[:shared, 1] - tb[:shared, 1]))
        margins += list(ta[:shared, 1] - ta[:shared, 3])
        row = {"id": q, "first_divergence": div, "shared_steps": int(shared)}
        if div is not None:
            row.update({"swap": bool(ta[div, 0] == tb[div, 2] and ta[div, 2] == tb[div, 0]),
                        "margin_a": float(ta[div, 1] - ta[div, 3]), "margin_b": float(tb[div, 1] - tb[div, 3]),
                        "tokens": [int(ta[div, 0]), int(tb[div, 0])]})
        per.append(row)
    noise, margins = np.array(noise), np.array(margins)
    divs = [r for r in per if r["first_divergence"] is not None]
    return {"per_prompt": per, "shared_steps": int(len(noise)),
            "path_noise_top1_logit": {"median": float(np.median(noise)), "p99": float(np.quantile(noise, 0.99)),
                                      "max": float(noise.max())},
            "margin_shared_steps": {"p01": float(np.quantile(margins, 0.01)), "p05": float(np.quantile(margins, 0.05)),
                                    "median": float(np.median(margins))},
            "share_of_shared_steps_with_margin_below_max_divergence_margin":
                float(np.mean(margins <= max(max(abs(r["margin_a"]), abs(r["margin_b"])) for r in divs))) if divs else None,
            "divergences": len(divs), "all_swaps": all(r["swap"] for r in divs)}


def main():
    D.mkdir(parents=True, exist_ok=True)
    res = {"prompts": N, "binary_sha256": gg.sha256(gg.BIN), "llama_cpp_head": gg.git_head(gg.LLAMA)}
    res["q2_223"] = compare(go("q2_f1_223", "q2_223_orig"), go("q2_off", "q2_223_orig", instrument=False))
    res["q4_k_112"] = compare(go("q4_f1_112", "q4k_112_4x1", F1), go("q4_off", "q4k_112_4x1", instrument=False))
    out = cps.ROOT / "results" / "tests" / "generation-path-divergence.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k in ("q2_223", "q4_k_112"):
        r = res[k]
        print(k, {x: r[x] for x in ("divergences", "all_swaps", "path_noise_top1_logit", "margin_shared_steps",
                                     "share_of_shared_steps_with_margin_below_max_divergence_margin")})
        for p in r["per_prompt"]:
            if p["first_divergence"] is not None:
                print("  ", p)


if __name__ == "__main__":
    main()
