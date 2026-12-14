#!/usr/bin/env python3
"""Mechanical evaluation of Amendment 2, written before its grid ran.

Inputs: results/qwen38-stress/<cond>/runs/<run>/{kld.json, bins.json, turnover.npz, meta.json, stats.json}.
Bootstrap: windows resampled within panel (stratified), 2,000 resamples, seed 20261106. Traffic per decoded token
comes from the replayed trace (turnover.npz loads, per window and position), so that it covers exactly the rows a
comparison uses: decode positions 1024-2047 for the primary rows of L, Sg and Sx.

Decision rules (Amendment 2):
- ratio predictions: hold if the 95% upper bound < 1, fail if the lower bound > 1, otherwise inconclusive;
- equivalence predictions: hold if the 95% CI of the difference lies within +-15% of the reference increment, fail if
  it lies entirely outside, otherwise inconclusive.

Writes results/qwen38-stress/amendment2.{json,md}.
Usage: stress_analyze.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

BASE = cps.ROOT / "results" / "qwen38-stress"
SEED, B, MARGIN = 20261106, 2000, 0.15
PANELS = ["heldout_wikitext_test", "heldout_c4", "heldout_code", "heldout_spine"]
PRIMARY = (1024, 2047)  # decode positions (traffic) / scored rows 1024..2046 (KLD)
Q4_POL = [(f, j) for f, j in cps.POLICIES]


def rid(q, f, j):
    return cps.run_id(q, 0.2202, f, j, "lfu")


class Run:
    def __init__(self, cond, q, f, j):
        d = BASE / cond / "runs" / rid(q, f, j)
        self.ok = (d / "turnover.npz").exists()
        if not self.ok:
            return
        self.meta = json.loads((d / "meta.json").read_text())
        b = json.loads((d / "bins.json").read_text())
        self.windows = b["windows"]
        self.count, self.kld = np.array(b["count"]), np.array(b["sum_kld"])  # windows x 64-token bins (from 64)
        self.bin_start, self.bin_w = b["bin_start"], b["bin_width"]
        st = json.loads((d / "stats.json").read_text())["layers"]
        self.bytes_per_expert, self.n_layers = st[0]["bytes_per_expert"], len(st)
        z = np.load(d / "turnover.npz")
        order = json.loads((cps.WORK / "stress" / f"order-{self.meta['order']}.json").read_text())
        pos_in_run = {w: i for i, w in enumerate(order)}
        rows = [pos_in_run[w] for w in self.windows]  # npz rows are in run (stream) order
        self.loads = z["loads"][rows]  # mean misses per layer, windows x decode position (t = pos - first)
        self.retained = z["retained"][rows]
        self.first = self.meta["first"]

    def kld_rows(self, lo, hi):
        """Per-window (sum KLD, rows) over scored positions lo .. hi-1 (bin aligned)."""
        a, b_ = (lo - self.bin_start) // self.bin_w, (hi - self.bin_start + self.bin_w - 1) // self.bin_w
        return self.kld[:, a:b_].sum(1), self.count[:, a:b_].sum(1)

    def bytes_rows(self, lo, hi):
        """Per-window decode bytes and tokens over positions lo .. hi-1."""
        t0, t1 = lo - self.first, hi - self.first
        return self.loads[:, t0:t1].sum(1) * self.n_layers * self.bytes_per_expert, np.full(len(self.windows), t1 - t0)


def strat_idx(panels: list[str]) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(np.array(panels) == p) for p in sorted(set(panels))]
    return np.concatenate([g[rng.integers(0, len(g), size=(B, len(g)))] for g in groups], axis=1)


def ratio_of_sums(num, den, idx):
    return num[idx].sum(1) / den[idx].sum(1)


def interp_loglog(xs, ys, x):
    o = np.argsort(xs)
    xs, ys = np.asarray(xs)[o], np.asarray(ys)[o]
    if x < xs.min() or x > xs.max():
        return None
    i = int(np.clip(np.searchsorted(xs, x), 1, len(xs) - 1))
    w = (np.log(x) - np.log(xs[i - 1])) / (np.log(xs[i]) - np.log(xs[i - 1]))
    return np.exp((1 - w) * np.log(ys[i - 1]) + w * np.log(ys[i]))


def matched(cond, sel=None):
    """Q4_K + Cache-Prior frontier vs Q2 original at Q2's traffic, primary rows. sel: window mask (panel subset)."""
    q2 = Run(cond, "q2mix", "1", 2)
    q4 = {p: Run(cond, "q4_k", *p) for p in Q4_POL}
    if not q2.ok or not all(r.ok for r in q4.values()):
        return None
    panels = json.loads((cps.WORK / "stress" / "panels.json").read_text())
    pan = [panels[w] for w in q2.windows]
    m = np.ones(len(pan), bool) if sel is None else np.array([p == sel for p in pan])
    idx = strat_idx([p for p, k in zip(pan, m) if k])
    sub = np.flatnonzero(m)

    def point(r):
        kn, kd = r.kld_rows(*PRIMARY)
        bn, bd = r.bytes_rows(*PRIMARY)
        return kn[sub], kd[sub], bn[sub].sum() / bd[sub].sum() / 2**20

    kn2, kd2, t2 = point(q2)
    k2 = kn2.sum() / kd2.sum()
    pts = [(p, *point(r)) for p, r in q4.items()]
    front, best = [], np.inf  # lower-left frontier: traffic ascending, KLD descending
    for p, kn, kd, t in sorted(pts, key=lambda x: x[3]):
        k = kn.sum() / kd.sum()
        if k < best:
            front.append((p, kn, kd, t, k))
            best = k
    xs = [f[3] for f in front]
    kp = interp_loglog(xs, [f[4] for f in front], t2)
    out = {"q2_original_mib_per_token": t2, "q2_original_kld": k2, "windows": int(m.sum()),
           "q4_frontier": [{"policy": f"{p[0]}:{p[1]}", "mib_per_token": t, "kld": k} for p, _, _, t, k in front]}
    if kp is None:
        out["ratio"] = None
        out["note"] = "unreachable" if t2 < min(xs) else "above Q4_K's highest traffic"
        return out
    kb = [ratio_of_sums(kn, kd, idx) for _, kn, kd, _, _ in front]
    rb = np.array([interp_loglog(xs, [kb[i][b] for i in range(len(front))], t2) for b in range(B)]) / ratio_of_sums(kn2, kd2, idx)
    out.update({"ratio": float(kp / k2), "ci": [float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))]})
    return out


def verdict_ratio(r):
    if not r or r.get("ratio") is None:
        return "not reachable"
    return "holds" if r["ci"][1] < 1 else "fails" if r["ci"][0] > 1 else "inconclusive"


def increment(cond, q, f, j, lo, hi):
    a, o = Run(cond, q, f, j), Run(cond, q, "1", 2)
    if not (a.ok and o.ok):
        return None
    an, ad = a.kld_rows(lo, hi)
    on, od = o.kld_rows(lo, hi)
    return a.windows, an / ad - on / od  # per-window increment (same rows in both runs)


def equivalence(diff_w, ref_level, panels):
    idx = strat_idx(panels)
    bs = diff_w[idx].mean(1)
    lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    m = MARGIN * abs(ref_level)
    v = "holds" if -m < lo and hi < m else "fails" if lo > m or hi < -m else "inconclusive"
    return {"difference": float(diff_w.mean()), "ci": [lo, hi], "margin": m, "reference_increment": float(ref_level),
            "verdict": v}


def main():
    panels = json.loads((cps.WORK / "stress" / "panels.json").read_text())
    ev = {"bootstrap": {"resamples": B, "seed": SEED, "stratified_by": "panel"}, "margin": MARGIN}
    ev["P1"] = {c: matched(c) for c in ("L", "Sg", "Sx")}
    for c, r in ev["P1"].items():
        if r:
            r["verdict"] = verdict_ratio(r)
    ev["P2"] = {p: matched("L", p) for p in PANELS}
    for p, r in ev["P2"].items():
        if r:
            r["verdict"] = verdict_ratio(r)
    p3 = {}
    for c in ("L", "Sg", "Sx"):
        a, b = Run(c, "q2mix", "2", 2), Run(c, "q4_k", "inf", 1)
        if a.ok and b.ok:
            ab, at = a.bytes_rows(*PRIMARY)
            bb, bt = b.bytes_rows(*PRIMARY)
            idx = strat_idx([panels[w] for w in a.windows])
            d = (bb[idx].sum(1) / bt[idx].sum(1) - ab[idx].sum(1) / at[idx].sum(1)) / 2**20
            p3[c] = {"q2_2_2_mib_per_token": float(ab.sum() / at.sum() / 2**20),
                     "q4_inf_1_mib_per_token": float(bb.sum() / bt.sum() / 2**20),
                     "difference_ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}
            p3[c]["verdict"] = "holds" if p3[c]["difference_ci"][0] > 0 else "fails" if p3[c]["difference_ci"][1] < 0 else "inconclusive"
    ev["P3"] = p3
    for name, (ca, cb) in (("P4", ("Sg", "L")), ("P5", ("Sx", "Sg"))):
        res = {}
        for f, j in (("2", 2), ("inf", 1)):
            x, y = increment(ca, "q4_k", f, j, 1024, 2047), increment(cb, "q4_k", f, j, 1024, 2047)
            if x and y:
                assert x[0] == y[0]
                res[f"{f}:{j}"] = equivalence(x[1] - y[1], y[1].mean(), [panels[w] for w in x[0]])
        ev[name] = res
    res = {}
    for f, j in (("2", 2), ("inf", 1)):
        late, early = increment("Sg", "q4_k", f, j, 1024, 2047), increment("Sg", "q4_k", f, j, 192, 1024)
        if late and early:
            res[f"{f}:{j}"] = equivalence(late[1] - early[1], early[1].mean(), [panels[w] for w in late[0]])
    ev["P6"] = res
    # reported, not tested: Q2's 2:2 increments (too small for the margin) and per-panel increments
    rep = {}
    for c in ("L", "Sg", "Sx"):
        for q, f, j in (("q2mix", "2", 2), ("q2mix", "inf", 1), ("q4_k", "2", 2), ("q4_k", "inf", 1)):
            x = increment(c, q, f, j, 1024, 2047)
            if x:
                pan = [panels[w] for w in x[0]]
                rep[f"{c}:{q}:{f}:{j}"] = {"all": float(x[1].mean()),
                                           **{p: float(x[1][np.array(pan) == p].mean()) for p in PANELS}}
    ev["increments_reported"] = rep
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "amendment2.json").write_text(json.dumps(ev, indent=1, default=float))
    L = ["# Amendment 2: evaluation", "", "Generated by `scripts/stress_analyze.py`. Windows resampled within panel; "
         "KLD lower bounds against the study's BF16 teacher on the same windows. Primary rows: positions 1024-2046.", ""]
    for c, r in ev["P1"].items():
        if r:
            L.append(f"- P1 {c}: {r['verdict']}" + (f", ratio {r['ratio']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]" if r.get("ratio") else f" ({r.get('note')})")
                     + f"; Q2 original {r['q2_original_mib_per_token']:.1f} MiB/token, KLD {r['q2_original_kld']:.4f}")
    for p, r in ev["P2"].items():
        if r:
            L.append(f"- P2 {p}: {r['verdict']}" + (f", ratio {r['ratio']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]" if r.get("ratio") else ""))
    for c, r in ev["P3"].items():
        L.append(f"- P3 {c}: {r['verdict']}: Q2 2:2 {r['q2_2_2_mib_per_token']:.2f} vs Q4_K x-inf/1 {r['q4_inf_1_mib_per_token']:.2f} MiB/token")
    for name in ("P4", "P5", "P6"):
        for k, r in ev[name].items():
            L.append(f"- {name} {k}: {r['verdict']}: difference {r['difference']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}], "
                     f"margin ±{r['margin']:.4f} (15% of {r['reference_increment']:.4f})")
    (BASE / "amendment2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
