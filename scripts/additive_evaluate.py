#!/usr/bin/env python3
"""Evaluation of the additive-bias check on Granite.

A1: per budget, Q4_K's frontier under the published additive rule, interpolated log-log at IQ2_S's original-routing
    traffic; the KLD ratio's 95% upper bound must be below 1 wherever that traffic is reachable.
Without a prediction: the additive frontier over the study's (multiplicative) frontier at the same traffic, every new
run, and the logit range per layer.

The comparison runs are the frozen grid's (results/oos-granite-wiki) if gate B0 passed, and the reruns of the new
binary (results/granite-additive/runs) if it did not, as the plan says.
Usage: additive_evaluate.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
from additive_check import FRACS, FROZEN, H, L, LAMBDAS, RES, TESTS  # noqa: E402
from analyze import front_of, interp, load_run, ratio_stats  # noqa: E402

BOOT = 2000


def ci(x: np.ndarray) -> list[float]:
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def main():
    b0 = json.loads((TESTS / "granite-additive-b0.json").read_text())
    for g in ("b1", "b2", "b3"):
        assert json.loads((TESTS / f"granite-additive-{g}.json").read_text())["pass"], f"gate {g} did not pass"
    new = {d.name: load_run(d) for d in sorted((RES / "runs").iterdir()) if (d / "meta.json").exists()}
    frozen = {d.name: load_run(d) for d in sorted((FROZEN / "runs").iterdir())
              if (d / "meta.json").exists() and d.name.split("__")[0] in (H, L)}
    additive = {k: r for k, r in new.items() if r["meta"].get("rule") == "additive"}
    reruns = {k: r for k, r in new.items() if r["meta"].get("rule") != "additive"}
    assert len(additive) == len(FRACS) * 2 * len(LAMBDAS), f"{len(additive)} additive runs"
    comparison = frozen if b0["pass"] else reruns
    runs = comparison | additive
    n = len(next(iter(runs.values()))["chunks"])
    assert all(len(r["chunks"]) == n for r in runs.values())
    idx = np.random.default_rng(20261106).integers(0, n, size=(BOOT, n))  # analyze.py's resamples
    full = np.arange(n)[None, :]

    rows = []
    for k, r in runs.items():
        m = r["meta"]
        b = ratio_stats(r["chunks"], idx)["kld"]
        rows.append({"id": k, "quant": m["quant"], "frac": m.get("frac"), "factor": m["factor"], "protect": m["protect"],
                     "rule": m.get("rule", "multiplicative"), "lambda": m.get("lambda"), "capacity": r["capacity"],
                     "kld": float(ratio_stats(r["chunks"], full)["kld"][0]), "kld_ci": ci(b), "_boot": b,
                     "mib_per_token": r["bytes_per_token"] / 2**20,
                     "changed_per_token_layer": r["changed_per_token_layer"]})
    boot = {r["id"]: r["_boot"] for r in rows}

    def sel(q, f, rule=None):
        return [r for r in rows if r["quant"] == q and r["frac"] == f and (rule is None or r["rule"] == rule)]

    def at(front, lo):
        """The frontier at lo's traffic: point, bootstrap array; None if out of its range."""
        kb = interp(front, lo["mib_per_token"], "mib_per_token", "kld", [boot[r["id"]] for r in front])
        if kb is None:
            return None, None
        return float(interp(front, lo["mib_per_token"], "mib_per_token", "kld", [r["kld"] for r in front])), kb

    ev = {"n_windows": n, "boot": BOOT,
          "b0_pass": b0["pass"], "comparison_runs": str((FROZEN if b0["pass"] else RES).relative_to(cps.ROOT)),
          "budgets": {}}
    for f in FRACS:
        lo = [r for r in sel(L, f) if r["factor"] == "1"][0]
        original = [r for r in sel(H, f) if r["factor"] == "1"]
        fa = front_of(sel(H, f, "additive") + original)
        fm = front_of(sel(H, f, "multiplicative"))
        e = {"lower": {"id": lo["id"], "capacity": lo["capacity"], "mib_per_token": lo["mib_per_token"], "kld": lo["kld"]},
             "higher_capacity": fa[0]["capacity"],
             "additive_traffic_range": [fa[0]["mib_per_token"], fa[-1]["mib_per_token"]],
             "additive_frontier": [r["id"] for r in fa], "multiplicative_frontier": [r["id"] for r in fm]}
        pa, ba = at(fa, lo)
        pm, bm = at(fm, lo)
        if ba is not None:
            e["additive"] = {"reachable": True, "ratio": pa / lo["kld"], "ci": ci(ba / boot[lo["id"]])}
            e["additive"]["holds"] = e["additive"]["ci"][1] < 1
        else:
            e["additive"] = {"reachable": False, "holds": None}
        e["multiplicative"] = ({"reachable": True, "ratio": pm / lo["kld"], "ci": ci(bm / boot[lo["id"]])}
                               if bm is not None else {"reachable": False})
        if ba is not None and bm is not None:
            e["additive_over_multiplicative"] = {"ratio": pa / pm, "ci": ci(ba / bm)}
        ev["budgets"][f"{f:g}"] = e
    reach = [e["additive"] for e in ev["budgets"].values() if e["additive"]["reachable"]]
    ev["A1"] = {"reachable": len(reach), "unreachable": [f for f, e in ev["budgets"].items() if not e["additive"]["reachable"]],
                "holds": bool(reach) and all(v["holds"] for v in reach)}

    ev["runs"] = [{k: v for k, v in r.items() if k != "_boot"} for r in sorted(
        (r for r in rows if r["rule"] == "additive"), key=lambda r: (r["frac"], -r["protect"], float(r["lambda"])))]
    ref = json.loads((RES / "runs" / f"{H}__m0.25__add0.2_j2__lfu" / "stats.json").read_text())
    rng = sorted(layer["logit_range_mean"] for layer in ref["layers"])
    ev["logit_range"] = {"run": f"{H}__m0.25__add0.2_j2__lfu", "layers": len(rng), "min": rng[0],
                         "median": float(np.median(rng)), "max": rng[-1],
                         "factor_by_lambda": {lam: [math.exp(float(lam) * rng[0]), math.exp(float(lam) * float(np.median(rng))),
                                                    math.exp(float(lam) * rng[-1])] for lam in LAMBDAS}}
    if not b0["pass"]:
        ev["reruns_against_frozen"] = {k: {"kld": [r["kld"] for r in rows if r["id"] == k][0],
                                           "frozen_kld": float(ratio_stats(frozen[k]["chunks"], full)["kld"][0]),
                                           "mib_per_token_equal": frozen[k]["bytes_per_token"] == reruns[k]["bytes_per_token"]}
                                       for k in reruns}
    (RES / "additive.json").write_text(json.dumps(ev, indent=1))

    def fr(v):
        return f"{v['ratio']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" if v.get("ratio") is not None else "unreachable"

    a1 = ev["A1"]
    T = ["# The additive-bias check on Granite", "",
         f"Written by `scripts/additive_evaluate.py` ({n} windows, {BOOT} paired bootstrap resamples, 95% intervals). "
         "Comparison runs: "
         f"`{ev['comparison_runs']}`" + ("." if b0["pass"] else " (gate B0 did not pass; reruns with the new binary)."), "",
         "## Prediction", "",
         f"**A1: {'holds' if a1['holds'] else 'does not hold'}** at {sum(1 for v in reach if v['holds'])} of {a1['reachable']} "
         f"reachable budgets ({len(a1['unreachable'])} unreachable). Q4_K with the published additive rule against IQ2_S "
         "with original routing, at IQ2_S's traffic; the upper bound must be below 1.", "",
         "| Budget | Slots, Q4_K | Slots, IQ2_S | IQ2_S original: MiB/token, KLD | Additive rule | Study's rule | Holds |",
         "|---|---:|---:|---|---|---|---|"]
    for f, e in ev["budgets"].items():
        lo, a = e["lower"], e["additive"]
        T.append(f"| {f} | {e['higher_capacity']} | {lo['capacity']} | {lo['mib_per_token']:.1f}, {lo['kld']:.4f} | {fr(a)} | "
                 f"{fr(e['multiplicative'])} | {'–' if a['holds'] is None else 'yes' if a['holds'] else 'no'} |")
    T += ["", "## Reported without a prediction", "",
          "### The two rules at the same traffic", "",
          "KLD of the additive rule's frontier over KLD of the study's rule's frontier, both at IQ2_S's traffic. Below 1: "
          "the additive rule is cheaper there. An interval that contains 1 is not resolved.", "",
          "| Budget | Additive over study's rule |", "|---|---|"]
    for f, e in ev["budgets"].items():
        T.append(f"| {f} | {fr(e['additive_over_multiplicative']) if 'additive_over_multiplicative' in e else '–'} |")
    lr = ev["logit_range"]
    T += ["", "### Logit range per layer", "",
          f"Mean logit range over the {lr['layers']} routed layers (run `{lr['run']}`): {lr['min']:.2f} to {lr['max']:.2f}, "
          f"median {lr['median']:.2f}. The factor on a resident expert's probability that it implies:", "",
          "| λ | Narrowest layer | Median layer | Widest layer |", "|---|---:|---:|---:|"]
    for lam, v in lr["factor_by_lambda"].items():
        T.append(f"| {lam} | {v[0]:.3g} | {v[1]:.3g} | {v[2]:.3g} |")
    T += ["", "### Every additive run", "",
          "| Budget | Slots | λ | J | MiB/token | KLD | Changed routes per token and layer | On the frontier |",
          "|---|---:|---|---:|---:|---|---:|---|"]
    for r in ev["runs"]:
        on = r["id"] in ev["budgets"][f"{r['frac']:g}"]["additive_frontier"]
        T.append(f"| {r['frac']:g} | {r['capacity']} | {r['lambda']} | {r['protect']} | {r['mib_per_token']:.1f} | "
                 f"{r['kld']:.4f} [{r['kld_ci'][0]:.4f}, {r['kld_ci'][1]:.4f}] | {r['changed_per_token_layer']:.2f} | {'yes' if on else ''} |")
    if not b0["pass"]:
        T += ["", "### Reruns of the comparison runs against the frozen grid's", "",
              "| Run | KLD, new binary | KLD, frozen grid | Same traffic |", "|---|---:|---:|---|"]
        for k, v in ev["reruns_against_frozen"].items():
            T.append(f"| `{k}` | {v['kld']:.6f} | {v['frozen_kld']:.6f} | {'yes' if v['mib_per_token_equal'] else 'no'} |")
    (RES / "additive.md").write_text("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
