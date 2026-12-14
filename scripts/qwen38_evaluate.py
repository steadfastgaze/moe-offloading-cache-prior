#!/usr/bin/env python3
"""Mechanical evaluation of Amendment 1: Qwen3.8 Q4_K + Cache-Prior vs the
shipped 2-bit mix, against the released-BF16 teacher. Exploratory comparisons that were not pre-registered are
written to a separate section and labelled as such.

Inputs: results/<tag>/summary.json and matched.md (analyze.py), results/<tag>/runs/*/kld.json (for paired bootstraps).
Usage: qwen38_evaluate.py results/qwen38-wiki64
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze import front_of, interp, load_run, ratio_stats  # noqa: E402
from evaluate_frozen import CI, ROW, fmt  # noqa: E402

SHIPPED = 0.2202
H, L = "q4_k", "q2mix"


def matched(base: Path) -> dict:
    """analyze.py's matched.md, keyed by (budget, H, L)."""
    out = {}
    for line in (base / "matched.md").read_text().splitlines():
        m = ROW.match(line)
        if m:
            f, h, l, _, _, kr, _ = m.groups()
            c = CI.match(kr)
            out[(float(f), h, l)] = {"ratio": float(c[1]), "lo": float(c[2]), "hi": float(c[3])} if c else {"ratio": None}
    return out


def ci(x: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag_dir")
    a = ap.parse_args()
    base = Path(a.tag_dir)
    summ = json.loads((base / "summary.json").read_text())
    rows = summ["rows"]
    runs = {d.name: load_run(d) for d in sorted((base / "runs").iterdir()) if (d / "meta.json").exists()}
    n = summ["n_chunks"]
    idx = np.random.default_rng(20261106).integers(0, n, size=(summ["boot"], n))  # analyze.py's resamples
    boot = {k: ratio_stats(r["chunks"], idx)["kld"] for k, r in runs.items()}
    by = {r["id"]: r for r in rows}

    def paired(x: str, y: str) -> dict:
        r = boot[x] / boot[y]
        lo, hi = ci(r)
        return {"a": x, "b": y, "ratio": by[x]["kld"] / by[y]["kld"], "lo": lo, "hi": hi}

    def sel(q, f):
        return [r for r in rows if r["quant"] == q and r["frac"] == f]

    def orig(q, f):
        o = [r for r in sel(q, f) if r["factor"] == "1"]
        return o[0] if o else None

    ev = {"tag": str(base), "n_windows": n, "boot": summ["boot"]}
    full_h = [r for r in rows if r["quant"] == H and r["capacity"] == 512 and r["factor"] == "1"][0]
    full_l = [r for r in rows if r["quant"] == L and r["capacity"] == 512 and r["factor"] == "1"][0]
    ev["quantisation_cost"] = {H: {"kld": full_h["kld"], "ci": [full_h["kld_lo"], full_h["kld_hi"]]},
                               L: {"kld": full_l["kld"], "ci": [full_l["kld_lo"], full_l["kld_hi"]]},
                               "ratio": paired(full_h["id"], full_l["id"])}

    # ---- pre-registered: prediction 1 (H1, 512 experts) and prediction 2 (H7) coincide with two arms
    mt = matched(base)
    fracs = sorted({r["frac"] for r in rows if r["quant"] == L})
    per = {}
    for f in fracs:
        x = mt.get((f, "Q4_K", "Q2MIX"))
        per[f"{f:g}"] = {"ratio": fmt(x), "reachable": bool(x and x.get("ratio") is not None),
                         "holds": None if not x or x.get("ratio") is None else x["hi"] < 1}
    reach = [v for v in per.values() if v["reachable"]]
    ev["prediction_1_H1"] = {"per_budget": per, "holds": bool(reach) and all(v["holds"] for v in reach),
                             "unreachable": [f for f, v in per.items() if not v["reachable"]]}
    ev["prediction_2_H7"] = {"same_test_as": "prediction_1_H1", "holds": ev["prediction_1_H1"]["holds"],
                             "second_half": "not tested (no Q6_K arm)"}

    lo_s = orig(L, SHIPPED)
    cand = [r for r in sel(H, SHIPPED) if r["mib_per_token"] <= lo_s["mib_per_token"]]
    best = min(cand, key=lambda r: r["kld"]) if cand else None
    sp = {"q2_original": {"id": lo_s["id"], "capacity": lo_s["capacity"], "mib_per_token": lo_s["mib_per_token"],
                          "kld": lo_s["kld"]}}
    if best:
        p = paired(best["id"], lo_s["id"])
        sp["q4_k_best_at_no_more_traffic"] = {"id": best["id"], "capacity": best["capacity"],
                                              "mib_per_token": best["mib_per_token"], "kld": best["kld"],
                                              "traffic_ratio": best["mib_per_token"] / lo_s["mib_per_token"], "paired": p}
        sp["holds"] = p["hi"] < 1
    else:
        sp["holds"] = False
    ev["shipped_point"] = sp

    # ---- exploratory (not pre-registered)
    x = {}
    inc = {}
    for q in (H, L):
        for f in sorted({r["frac"] for r in rows if r["quant"] == q}):
            o = orig(q, f)
            for r in sel(q, f):
                if r["factor"] == "2" and r["protect"] == 2 and o:
                    d = boot[r["id"]] - boot[o["id"]]
                    inc[f"{q}@{f:g}"] = {"capacity": r["capacity"], "dkld": r["kld"] - o["kld"], "ci": list(ci(d)),
                                         "rel": r["kld"] / o["kld"] - 1,
                                         "traffic_reduction": o["mib_per_token"] / r["mib_per_token"]}
    x["bias_increment_2_2"] = inc

    ff = {}
    for f in fracs:
        fh, fl = front_of(sel(H, f)), front_of(sel(L, f))
        if not fh or not fl:
            continue
        t = fh[0]["mib_per_token"]  # lowest traffic Q4_K reaches at this budget
        kl = interp(fl, t, "mib_per_token", "kld", [boot[r["id"]] for r in fl])
        e = {"q4_k_min_mib_per_token": t, "q4_k_kld_there": fh[0]["kld"], "q2_min_mib_per_token": fl[0]["mib_per_token"]}
        if kl is not None:
            r = boot[fh[0]["id"]] / kl
            e["ratio_vs_q2_frontier_at_that_traffic"] = {"ratio": float(fh[0]["kld"] / interp(
                fl, t, "mib_per_token", "kld", [r_["kld"] for r_ in fl])), "ci": list(ci(r))}
        ff[f"{f:g}"] = e
    x["frontier_vs_frontier"] = ff

    ship = [r for r in sel(L, SHIPPED) if r["factor"] == "2" and r["protect"] == 2][0]
    cross = {"q2_shipped_config": {"id": ship["id"], "mib_per_token": ship["mib_per_token"], "kld": ship["kld"],
                                   "resident_mib": ship["resident_mib"]}, "q4_k_budgets": {}}
    for f in sorted({r["frac"] for r in rows if r["quant"] == H}):
        fh = front_of(sel(H, f))
        if fh[0]["capacity"] >= 512:
            continue
        kb = interp(fh, ship["mib_per_token"], "mib_per_token", "kld", [boot[r["id"]] for r in fh])
        e = {"capacity": fh[0]["capacity"], "ram_ratio": fh[0]["resident_mib"] / ship["resident_mib"],
             "min_mib_per_token": fh[0]["mib_per_token"]}
        if kb is not None:
            kp = interp(fh, ship["mib_per_token"], "mib_per_token", "kld", [r["kld"] for r in fh])
            e["kld_at_q2_shipped_traffic"] = float(kp)
            e["ratio_vs_q2_shipped"] = {"ratio": float(kp / ship["kld"]), "ci": list(ci(kb / boot[ship["id"]]))}
        cross["q4_k_budgets"][f"{f:g}"] = e
    x["cross_budget_vs_q2_shipped"] = cross

    o, best3 = orig(H, 0.5), None
    for r in sel(H, 0.5):
        if r["factor"] == "2" and o and r["mib_per_token"] < o["mib_per_token"]:
            c = (r["kld"] - o["kld"]) / math.log2(o["mib_per_token"] / r["mib_per_token"])
            if best3 is None or c < best3["cost_per_halving"]:
                best3 = {"cost_per_halving": c, "protect": r["protect"], "traffic_ratio": o["mib_per_token"] / r["mib_per_token"]}
    x["h3_statistic_q4_k_f0.5"] = best3
    ev["exploratory"] = x

    (base / "amendment1.json").write_text(json.dumps(ev, indent=1))
    L_ = ["# Amendment 1: Qwen3.8 Q4_K + Cache-Prior vs the shipped 2-bit mix", "",
          f"Generated by `scripts/qwen38_evaluate.py` from `{base.name}` ({n} windows, {summ['boot']} paired bootstrap "
          "resamples). KLD is a lower bound against the released-BF16 teacher (top-64 + remainder).", "",
          "## Quantisation cost (full capacity, original routing)", "",
          f"- Q4_K: {full_h['kld']:.4f} [{full_h['kld_lo']:.4f}, {full_h['kld_hi']:.4f}]",
          f"- Q2 mix: {full_l['kld']:.4f} [{full_l['kld_lo']:.4f}, {full_l['kld_hi']:.4f}]",
          f"- Ratio: {ev['quantisation_cost']['ratio']['ratio']:.3f} [{ev['quantisation_cost']['ratio']['lo']:.3f}, "
          f"{ev['quantisation_cost']['ratio']['hi']:.3f}]", "",
          "## Pre-registered", "",
          f"**Prediction 1 (H1 for 512 experts) and prediction 2 (H7): "
          f"{'hold' if ev['prediction_1_H1']['holds'] else 'do not hold'}.** Q4_K + Cache-Prior vs Q2 at Q2's "
          "original-routing traffic, per budget (95% upper bound must be < 1 where reachable):", "",
          "| Budget | KLD ratio [CI] | Holds |", "|---|---|---|"]
    for f, v in per.items():
        L_.append(f"| {f} | {v['ratio']} | {'–' if v['holds'] is None else ('yes' if v['holds'] else 'no')} |")
    L_ += ["", f"**Shipped point (budget {SHIPPED}): {'holds' if sp['holds'] else 'does not hold'}.**"]
    if best:
        b = sp["q4_k_best_at_no_more_traffic"]
        L_.append(f"Q4_K `{b['id']}` at {b['capacity']} slots streams {b['mib_per_token']:.1f} MiB/token "
                  f"({b['traffic_ratio']:.2f}× Q2's {lo_s['mib_per_token']:.1f} at {lo_s['capacity']} slots, unbiased) at KLD "
                  f"{b['kld']:.4f} vs {lo_s['kld']:.4f}: ratio {b['paired']['ratio']:.3f} [{b['paired']['lo']:.3f}, {b['paired']['hi']:.3f}].")
    L_ += ["", "## Exploratory (not pre-registered)", "", "### Bias increment, 2:2 against original routing, same arm and budget", "",
           "| Arm @ budget | Slots | ΔKLD [CI] | Relative | Traffic ÷ |", "|---|---|---|---|---|"]
    for k, v in inc.items():
        L_.append(f"| {k} | {v['capacity']} | {v['dkld']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | {v['rel']:+.1%} | {v['traffic_reduction']:.1f} |")
    L_ += ["", "### Frontier vs frontier at the lowest traffic Q4_K reaches (both arms with Cache-Prior)", "",
           "Where Q2 fits entirely (512 slots), only its original routing was run, so its frontier is one point.", "",
           "| Budget | Q4_K min MiB/token (KLD) | Q2 min MiB/token | Q4_K / Q2 frontier at that traffic [CI] |", "|---|---|---|---|"]
    for f, v in ff.items():
        r = v.get("ratio_vs_q2_frontier_at_that_traffic")
        L_.append(f"| {f} | {v['q4_k_min_mib_per_token']:.2f} ({v['q4_k_kld_there']:.4f}) | {v['q2_min_mib_per_token']:.2f} | "
                  + (f"{r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" if r else
                     "below Q2's lowest traffic" if v["q4_k_min_mib_per_token"] < v["q2_min_mib_per_token"] else
                     "above Q2's highest traffic") + " |")
    s = cross["q2_shipped_config"]
    L_ += ["", f"### Q4_K at larger budgets vs the shipped configuration (Q2, 2:2, 223 slots: {s['mib_per_token']:.2f} MiB/token, "
           f"KLD {s['kld']:.4f})", "",
           "| Q4_K budget | Slots | RAM vs shipped | Min MiB/token | KLD ratio at shipped traffic [CI] |", "|---|---|---|---|---|"]
    for f, v in cross["q4_k_budgets"].items():
        r = v.get("ratio_vs_q2_shipped")
        L_.append(f"| {f} | {v['capacity']} | {v['ram_ratio']:.2f}× | {v['min_mib_per_token']:.2f} | "
                  + (f"{r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" if r else "unreachable") + " |")
    if best3:
        L_ += ["", f"### H3 statistic on Qwen3.8 (Q4_K, f = 0.5)", "",
               f"{best3['cost_per_halving']:.4f} KLD per halving of decode traffic (×{best3['traffic_ratio']:.2f}, protect "
               f"{best3['protect']}). Qwen3.8 has a shared expert; this was measured after the shared-expert pattern was "
               "noted and is not a pre-registered test of it."]
    (base / "amendment1.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
