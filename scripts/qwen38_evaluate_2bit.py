#!/usr/bin/env python3
"""The fairer 2-bit test on Qwen3.8: Q4_K + Cache-Prior against a 2-bit arm
at the same resident bytes, judged as the plan says. Quantities the plan reports without a prediction go to a separate
section.

P1: per budget, Q4_K's Cache-Prior frontier interpolated log-log at the lower arm's original-routing traffic; the KLD
    ratio's 95% upper bound must be below 1 wherever that traffic is reachable (analyze.py's matched comparison, at
    full precision).
P2: at the reference budget, the Q4_K run with the lowest KLD among those that stream no more than the lower arm with
    original routing; the paired ratio's 95% upper bound must be below 1.

Inputs: <tag>/summary.json (analyze.py, with the same --also) and runs/*/kld.json of every folder given.
Usage: qwen38_evaluate_2bit.py results/qwen38-wiki64-iq2s --also results/qwen38-wiki64 [--lower iq2_s] [--other q2mix]
                               [--out DIR]
With --lower q2mix and no --other it recomputes the main test (results/qwen38-wiki64/amendment1.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze import front_of, interp, load_run, ratio_stats

REF = 0.2202
H = "q4_k"


def ci(x: np.ndarray) -> list[float]:
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag_dir")
    ap.add_argument("--also", nargs="*", default=[])
    ap.add_argument("--lower", default="iq2_s")
    ap.add_argument("--other", default=None, help="a second 2-bit arm to compare the lower arm with")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = Path(a.tag_dir)
    out = Path(a.out) if a.out else base
    L, O = a.lower, a.other
    summ = json.loads((base / "summary.json").read_text())
    rows, n = summ["rows"], summ["n_chunks"]
    runs = {d.name: load_run(d) for b in [base] + [Path(x) for x in a.also] if (b / "runs").is_dir()
            for d in sorted((b / "runs").iterdir()) if (d / "meta.json").exists()}
    assert set(runs) == {r["id"] for r in rows}, "summary.json was not made from these folders"
    idx = np.random.default_rng(20261106).integers(0, n, size=(summ["boot"], n))  # analyze.py's resamples
    boot = {k: ratio_stats(r["chunks"], idx)["kld"] for k, r in runs.items()}

    def sel(q, f):
        return [r for r in rows if r["quant"] == q and r["frac"] == f]

    def orig(q, f):
        o = [r for r in sel(q, f) if r["factor"] == "1"]
        return o[0] if o else None

    def full(q):
        return [r for r in rows if r["quant"] == q and r["capacity"] == 512 and r["factor"] == "1"][0]

    def paired(x: str, y: str) -> dict:
        by = {r["id"]: r for r in rows}
        return {"a": x, "b": y, "ratio": by[x]["kld"] / by[y]["kld"], "ci": ci(boot[x] / boot[y])}

    def matched(hq: str, lq: str, f: float) -> dict | None:
        """hq's frontier at lq's original-routing traffic, as a ratio to lq's KLD there; None if lq has no such run."""
        lo = orig(lq, f)
        fh = front_of(sel(hq, f))
        if lo is None or not fh:
            return None
        e = {"lower": lo["id"], "lower_capacity": lo["capacity"], "lower_mib_per_token": lo["mib_per_token"],
             "lower_kld": lo["kld"], "higher_capacity": fh[0]["capacity"]}
        kb = interp(fh, lo["mib_per_token"], "mib_per_token", "kld", [boot[r["id"]] for r in fh])
        if kb is None:
            return e | {"reachable": False, "why": "below the higher arm's lowest traffic"
                        if lo["mib_per_token"] < fh[0]["mib_per_token"] else "above the higher arm's highest traffic"}
        kp = interp(fh, lo["mib_per_token"], "mib_per_token", "kld", [r["kld"] for r in fh])
        b = kb / boot[lo["id"]]
        return e | {"reachable": True, "ratio": float(kp / lo["kld"]), "ci": ci(b), "_boot": b}

    ev = {"higher": H, "lower": L, "other": O, "n_windows": n,
          "boot": summ["boot"], "folders": [str(base)] + list(a.also)}
    fh_, fl_ = full(H), full(L)
    ev["quantisation_cost"] = {q: {"kld": r["kld"], "ci": [r["kld_lo"], r["kld_hi"]], "capacity": r["capacity"]}
                               for q, r in ((H, fh_), (L, fl_))}
    ev["quantisation_cost"][f"{H}_over_{L}"] = paired(fh_["id"], fl_["id"])

    # ---- P1
    fracs = sorted({r["frac"] for r in rows if r["quant"] == L and r["frac"] is not None})
    per, mboot = {}, {}
    for f in fracs:
        m = matched(H, L, f)
        mboot[f] = m.pop("_boot", None)
        m["holds"] = (m["ci"][1] < 1) if m["reachable"] else None
        per[f"{f:g}"] = m
    reach = [v for v in per.values() if v["reachable"]]
    ev["P1"] = {"per_budget": per, "reachable": len(reach), "unreachable": [f for f, v in per.items() if not v["reachable"]],
                "holds": bool(reach) and all(v["holds"] for v in reach)}

    # ---- P2
    lo = orig(L, REF)
    cand = [r for r in sel(H, REF) if r["mib_per_token"] <= lo["mib_per_token"]]
    p2 = {"lower": {"id": lo["id"], "capacity": lo["capacity"], "mib_per_token": lo["mib_per_token"], "kld": lo["kld"]},
          "candidates": len(cand)}
    if cand:
        best = min(cand, key=lambda r: r["kld"])
        p2["higher"] = {"id": best["id"], "capacity": best["capacity"], "mib_per_token": best["mib_per_token"],
                        "kld": best["kld"], "traffic_ratio": best["mib_per_token"] / lo["mib_per_token"]}
        p2["paired"] = paired(best["id"], lo["id"])
        p2["holds"] = p2["paired"]["ci"][1] < 1
    else:
        p2["holds"] = False
    ev["P2"] = p2

    # ---- reported without a prediction
    x = {}
    if O:
        fo_ = full(O)
        ev["quantisation_cost"][O] = {"kld": fo_["kld"], "ci": [fo_["kld_lo"], fo_["kld_hi"]], "capacity": fo_["capacity"]}
        ev["quantisation_cost"][f"{L}_over_{O}"] = paired(fl_["id"], fo_["id"])
        ev["quantisation_cost"][f"{L}_over_{H}"] = paired(fl_["id"], fh_["id"])
        change, cross = {}, {}
        for f in fracs:
            mo = matched(H, O, f)
            bo = mo.pop("_boot", None) if mo else None
            e = {"vs_lower": {k: v for k, v in per[f"{f:g}"].items() if k in ("reachable", "ratio", "ci")},
                 "vs_other": {k: v for k, v in (mo or {}).items() if k in ("reachable", "ratio", "ci")}}
            if mboot[f] is not None and bo is not None:
                e["difference"] = {"value": per[f"{f:g}"]["ratio"] - mo["ratio"], "ci": ci(mboot[f] - bo)}
            change[f"{f:g}"] = e
            c = matched(L, O, f)
            if c:
                c.pop("_boot", None)
                cross[f"{f:g}"] = c
        x["ratio_vs_lower_minus_ratio_vs_other"] = change
        x[f"{L}_with_bias_vs_{O}_original"] = cross
    inc = {}
    for f in fracs:
        o = orig(L, f)
        for r in sel(L, f):
            if r["factor"] == "2" and r["protect"] == 2 and o:
                inc[f"{f:g}"] = {"capacity": r["capacity"], "dkld": r["kld"] - o["kld"], "ci": ci(boot[r["id"]] - boot[o["id"]]),
                                 "rel": r["kld"] / o["kld"] - 1, "traffic_reduction": o["mib_per_token"] / r["mib_per_token"]}
    x["bias_increment_2_2_lower"] = inc
    ff = {}
    for f in fracs:
        fh, fl = front_of(sel(H, f)), front_of(sel(L, f))
        t = fh[0]["mib_per_token"]  # the lowest traffic the higher arm reaches at this budget
        e = {"higher_min_mib_per_token": t, "higher_kld_there": fh[0]["kld"], "lower_min_mib_per_token": fl[0]["mib_per_token"]}
        kl = interp(fl, t, "mib_per_token", "kld", [boot[r["id"]] for r in fl])
        if kl is not None:
            e["ratio"] = float(fh[0]["kld"] / interp(fl, t, "mib_per_token", "kld", [r["kld"] for r in fl]))
            e["ci"] = ci(boot[fh[0]["id"]] / kl)
        ff[f"{f:g}"] = e
    x["frontier_vs_frontier"] = ff
    ev["without_a_prediction"] = x

    out.mkdir(parents=True, exist_ok=True)
    (out / "fairer-2bit.json").write_text(json.dumps(ev, indent=1))

    def fr(v):
        return f"{v['ratio']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" if v.get("ratio") is not None else "unreachable"

    q = ev["quantisation_cost"]
    T = [f"# Qwen3.8: Q4_K with Cache-Prior against {L.upper()} at the same resident bytes", "",
         f"Written by `scripts/qwen38_evaluate_2bit.py` from {', '.join('`' + Path(s).name + '`' for s in ev['folders'])} "
         f"({n} windows, {summ['boot']} paired bootstrap resamples, 95% intervals). KLD is a lower bound against the "
         "released-BF16 teacher (top 64 tokens plus the remainder).", "",
         "## Quantisation cost (all 512 experts resident, original routing)", "",
         "| Arm | KLD |", "|---|---:|"]
    for k in [H, L] + ([O] if O else []):
        T.append(f"| {k.upper()} | {q[k]['kld']:.4f} [{q[k]['ci'][0]:.4f}, {q[k]['ci'][1]:.4f}] |")
    T += ["", f"- {H.upper()} over {L.upper()}: {fr(q[f'{H}_over_{L}'])}"]
    if O:
        T += [f"- {L.upper()} over {O.upper()}: {fr(q[f'{L}_over_{O}'])}", f"- {L.upper()} over {H.upper()}: {fr(q[f'{L}_over_{H}'])}"]
    p1 = ev["P1"]
    T += ["", "## Predictions", "",
          f"**P1: {'holds' if p1['holds'] else 'does not hold'}** at {sum(1 for v in reach if v['holds'])} of {p1['reachable']} "
          f"reachable budgets ({len(p1['unreachable'])} unreachable). {H.upper()} with Cache-Prior against {L.upper()} at "
          f"{L.upper()}'s original-routing traffic; the upper bound must be below 1.", "",
          f"| Budget | Slots, {H.upper()} | Slots, {L.upper()} | {L.upper()} original: MiB/token, KLD | KLD ratio | Holds |",
          "|---|---:|---:|---|---|---|"]
    for f, v in per.items():
        T.append(f"| {f} | {v['higher_capacity']} | {v['lower_capacity']} | {v['lower_mib_per_token']:.1f}, {v['lower_kld']:.4f} | "
                 f"{fr(v) if v['reachable'] else 'unreachable: ' + v['why']} | {'–' if v['holds'] is None else 'yes' if v['holds'] else 'no'} |")
    T += ["", f"**P2 (budget {REF}): {'holds' if p2['holds'] else 'does not hold'}.**"]
    if cand:
        b = p2["higher"]
        T.append(f"{H.upper()} `{b['id']}` at {b['capacity']} slots streams {b['mib_per_token']:.1f} MiB/token "
                 f"({b['traffic_ratio']:.2f}× the {lo['mib_per_token']:.1f} of {L.upper()} at {lo['capacity']} slots, original "
                 f"routing) at KLD {b['kld']:.4f} against {lo['kld']:.4f}: ratio {fr(p2['paired'])}.")
    else:
        T.append(f"No {H.upper()} run at this budget streams as little as {L.upper()} with original routing "
                 f"({lo['mib_per_token']:.1f} MiB/token).")
    T += ["", "## Reported without a prediction"]
    if O:
        T += ["", f"### The matched ratio against {L.upper()} and against {O.upper()}", "",
              f"The same {H.upper()} runs, compared with each 2-bit arm at that arm's own original-routing traffic. The "
              "difference is paired over windows. It does not separate the importance matrix from the 2-bit type.", "",
              f"| Budget | Against {L.upper()} | Against {O.upper()} | Difference |", "|---|---|---|---|"]
        for f, v in change.items():
            d = v.get("difference")
            T.append(f"| {f} | {fr(v['vs_lower'])} | {fr(v['vs_other'])} | "
                     + (f"{d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" if d else "–") + " |")
        T += ["", f"### {L.upper()} with Cache-Prior against {O.upper()} with original routing, at {O.upper()}'s traffic", "",
              f"| Budget | Slots, {L.upper()} | Slots, {O.upper()} | KLD ratio |", "|---|---:|---:|---|"]
        for f, v in cross.items():
            T.append(f"| {f} | {v['higher_capacity']} | {v['lower_capacity']} | {fr(v) if v['reachable'] else 'unreachable: ' + v['why']} |")
    T += ["", f"### Bias increment on {L.upper()}, 2:2 against original routing", "",
          "| Budget | Slots | ΔKLD | Relative | Traffic ÷ |", "|---|---:|---|---:|---:|"]
    for f, v in inc.items():
        T.append(f"| {f} | {v['capacity']} | {v['dkld']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | {v['rel']:+.1%} | {v['traffic_reduction']:.1f} |")
    T += ["", f"### Frontier against frontier at the lowest traffic {H.upper()} reaches (both arms with Cache-Prior)", "",
          f"| Budget | {H.upper()} min MiB/token (KLD) | {L.upper()} min MiB/token | {H.upper()} over {L.upper()}'s frontier there |",
          "|---|---|---:|---|"]
    for f, v in ff.items():
        T.append(f"| {f} | {v['higher_min_mib_per_token']:.2f} ({v['higher_kld_there']:.4f}) | {v['lower_min_mib_per_token']:.2f} | "
                 + (fr(v) if "ratio" in v else f"below {L.upper()}'s lowest traffic" if v["higher_min_mib_per_token"] < v["lower_min_mib_per_token"]
                    else f"above {L.upper()}'s highest traffic") + " |")
    (out / "fairer-2bit.md").write_text("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
