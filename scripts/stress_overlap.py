#!/usr/bin/env python3
"""Post hoc check of Amendment 2's rows against the calibration text. Not declared in the amendment.

The author's corpus separates calibration from held-out text through the score mask: held-out target positions covered
by an exact 64-token sequence of the calibration-statistics text are left out of the author's scoring. Amendment 2's
windows (stress_windows.py) replace the masks with "every row from 64", so the study scores rows that the author's
mask leaves out. This script counts them with the author's method (calibration: input-token sequences over stats_mask;
held-out: target-token sequences) and reports what they change:

- the rows each condition scored that lie in such a sequence, per panel;
- P6, the one prediction that uses rows below 1024, with and without them;
- Table A9's KLD on the tool windows, on those rows and on the rest, and its ratio with the rest only.

Checked before anything is reported: the calibration sequences and the spine panel's spans and positions equal the
author's records (disjointness.json, corpus_plan.json); no covered row is in the author's score mask; the per-row
files reproduce the committed bins, the committed P6 and Table A9.

Inputs: the author's windows.json, disjointness.json and corpus_plan.json (read only), work/stress/rows (per-row
KLD) and results/qwen38-stress. Writes results/qwen38-stress-overlap/overlap.{json,md}: counts, window ids, positions
and KLD, no text.

Usage: stress_overlap.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
import stress_analyze as sa  # noqa: E402

AUTHOR = Path.home() / ".cache/huggingface/hub/Qwen3.8-Flash-Next-MoEspressoV2-research/calibration/multicorpus_v1"
ROWS = cps.WORK / "stress" / "rows" / "qwen38-stress"
OUT = cps.ROOT / "results" / "qwen38-stress-overlap"
W = 64
TOOL = "heldout_tool_reasoning"
TOOL_RUNS = [("q2mix", "1", 2), ("q2mix", "2", 2), ("q2mix", "inf", 1)] + [("q4_k", f, j) for f, j in sa.Q4_POL]
FIRST = {"L": 1024, "Sg": 64, "Sx": 64, "toolL": 2048, "toolS": 2048}  # first scored row of each condition's tables


def sequences(ids, ok):
    """Start positions and byte keys of the 64-token sequences ids[s:s+64] whose positions are all selected by ok."""
    ids, ok = np.asarray(ids, dtype=np.int64), np.asarray(ok, dtype=bool)
    v = np.lib.stride_tricks.sliding_window_view(ids, W)
    for s in np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok, W).all(axis=1)):
        yield int(s), v[s].tobytes()


def coverage():
    """Per held-out window: the rows whose target lies in a 64-token sequence of the calibration-statistics text."""
    src = json.loads((AUTHOR / "windows.json").read_text())
    cal, n_cal = set(), 0
    for w in src["windows"]:
        if w["provenance"]["partition"] == "train":
            for _, k in sequences(w["input_ids"], w["stats_mask"]):
                cal.add(k)
                n_cal += 1
    rec = json.loads((AUTHOR / "disjointness.json").read_text())["widths"][str(W)]
    assert (n_cal, len(cal)) == (rec["calibration_segments"], rec["unique_calibration_segments"]), (n_cal, len(cal))
    cov, panel, spans = {}, {}, {}
    for w in src["windows"]:
        pv = w["provenance"]
        if pv["partition"] != "validation":
            continue
        n = len(w["input_ids"])
        c = np.zeros(n, bool)
        hits = [s for s, k in sequences(w["target_ids"], np.ones(n, bool)) if k in cal]
        for s in hits:
            c[s:s + W] = True
        assert not (c & np.asarray(w["score_mask"], bool)).any(), pv["window_id"]  # the author's mask leaves them out
        cov[pv["window_id"]], panel[pv["window_id"]], spans[pv["window_id"]] = c, pv["panel"], len(hits)
    filt = json.loads((AUTHOR / "corpus_plan.json").read_text())["overlap_filter"]["panels"]
    for p, f in filt.items():  # the panels where the author's filter removed scored positions
        ws = [w for w in cov if panel[w] == p]
        assert (sum(spans[w] for w in ws), sum(int(cov[w].sum()) for w in ws)) == (f["matched_spans"], f["positions_removed"])
    return cov, panel, spans, {"calibration_sequences": n_cal, "unique": len(cal)}


def ranges(c):
    idx = np.flatnonzero(c)
    return [[int(r[0]), int(r[-1])] for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)] if len(idx) else []


class Rows:
    """A run's per-row KLD with, per row, whether it is covered. Checked against the run's committed bins."""

    def __init__(self, cond, q, f, j, cov):
        self.run = sa.Run(cond, q, f, j)
        z = np.load(ROWS / cond / f"{sa.rid(q, f, j)}.npz")
        ws = np.unique(z["w"])  # stream indices; the tool runs count on from the 85 prose windows
        self.wi = np.searchsorted(ws, z["w"])
        self.pos, self.kld = z["pos"].astype(int), z["kld"]
        self.bin = (self.pos - self.run.bin_start) // self.run.bin_w
        binned = np.zeros_like(self.run.kld)
        np.add.at(binned, (self.wi, self.bin), self.kld)
        assert np.allclose(binned, self.run.kld, rtol=1e-9, atol=1e-12), (cond, q, f, j)
        self.cov = np.array([cov[self.run.windows[i]][p] for i, p in zip(self.wi, self.pos)])

    def without(self):
        """The run with the covered rows taken out of its bins."""
        r = self.run
        r.kld, r.count = r.kld.copy(), r.count.copy()
        np.subtract.at(r.kld, (self.wi[self.cov], self.bin[self.cov]), self.kld[self.cov])
        np.subtract.at(r.count, (self.wi[self.cov], self.bin[self.cov]), 1)
        return r


def p6(cov, panels, drop):
    out = {}
    for f, j in (("2", 2), ("inf", 1)):
        a, o = Rows("Sg", "q4_k", f, j, cov), Rows("Sg", "q4_k", "1", 2, cov)
        a, o = (a.without(), o.without()) if drop else (a.run, o.run)

        def inc(lo, hi):
            an, ad = a.kld_rows(lo, hi)
            on, od = o.kld_rows(lo, hi)
            return an / ad - on / od
        late, early = inc(1024, 2047), inc(192, 1024)
        out[f"{f}:{j}"] = sa.equivalence(late - early, early.mean(), [panels[w] for w in a.windows])
    return out


def tool(cov, committed):
    """Table A9's KLD on the covered rows and on the rest; its ratio with the rest only (traffic unchanged)."""
    out = {}
    for cond in ("toolL", "toolS"):
        t = {}
        for q, f, j in TOOL_RUNS:
            r = Rows(cond, q, f, j, cov)
            rows = r.pos >= FIRST[cond]
            bn, bd = r.run.bytes_rows(2048, 4095)
            t[f"{q}:{f}:{j}"] = {"kld": float(r.kld[rows].mean()), "kld_covered": float(r.kld[rows & r.cov].mean()),
                                 "kld_rest": float(r.kld[rows & ~r.cov].mean()), "mib": float(bn.sum() / bd.sum() / 2**20),
                                 "rows": int(rows.sum()), "rows_covered": int((rows & r.cov).sum())}
            assert abs(t[f"{q}:{f}:{j}"]["kld"] - committed[cond][f"{q}:{f}:{j}"]["kld"]) < 1e-9

        def ratio(key):
            front, best = [], np.inf
            for x, y in sorted((v["mib"], v[key]) for k, v in t.items() if k.startswith("q4_k")):
                if y < best:
                    front.append((x, y))
                    best = y
            kp = sa.interp_loglog([p[0] for p in front], [p[1] for p in front], t["q2mix:1:2"]["mib"])
            return None if kp is None else float(kp / t["q2mix:1:2"][key])
        assert abs(ratio("kld") - committed[cond]["ratio"]) < 1e-9
        t["ratio"], t["ratio_rest"] = ratio("kld"), ratio("kld_rest")
        out[cond] = t
    return out


def main():
    cov, panel, spans, cal = coverage()
    panels = json.loads((cps.WORK / "stress" / "panels.json").read_text())
    res = {"method": "the author's: calibration = input-token sequences over stats_mask, held-out = target-token "
                     "sequences; width 64; a row is covered when its target lies in a matching sequence",
           "calibration": cal, "panels": {}, "windows": {}}
    for p in sa.PANELS + [TOOL]:
        ws = [w for w in cov if panel[w] == p]
        conds = ("toolL", "toolS") if p == TOOL else ("L", "Sg", "Sx")
        res["panels"][p] = {"windows": len(ws), "windows_hit": sum(bool(cov[w].any()) for w in ws),
                            "spans": sum(spans[w] for w in ws), "covered_positions": sum(int(cov[w].sum()) for w in ws),
                            "scored_rows": {c: sum(len(cov[w]) - 1 - FIRST[c] for w in ws) for c in conds},
                            "scored_rows_covered": {c: sum(int(cov[w][FIRST[c]:-1].sum()) for w in ws) for c in conds}}
        res["windows"].update({w: ranges(cov[w]) for w in ws if cov[w].any()})

    committed = json.loads((sa.BASE / "amendment2.json").read_text())["P6"]
    res["P6"] = {"as_committed": p6(cov, panels, False), "without_covered_rows": p6(cov, panels, True)}
    for k, v in res["P6"]["as_committed"].items():
        assert abs(v["difference"] - committed[k]["difference"]) < 1e-12 and np.allclose(v["ci"], committed[k]["ci"])
    a = Rows("Sg", "q4_k", "1", 2, cov)
    res["P6"]["rows_dropped"] = int((a.cov & (a.pos >= 192)).sum())

    # the covered prose rows against the same rows of the panel's other windows, per run of S-g and S-x
    rank = []
    for cond in ("Sg", "Sx"):
        for q, f, j in [("q2mix", "1", 2), ("q2mix", "2", 2), ("q2mix", "inf", 1)] + [("q4_k", f_, j_) for f_, j_ in sa.Q4_POL]:
            r = Rows(cond, q, f, j, cov)
            for i in np.unique(r.wi[r.cov]):
                w = r.run.windows[i]
                at = np.isin(r.pos, r.pos[r.cov & (r.wi == i)])
                here = float(r.kld[at & (r.wi == i)].mean())
                others = np.array([r.kld[at & (r.wi == k)].mean() for k, v in enumerate(r.run.windows)
                                   if panels[v] == panels[w] and k != i])
                rank.append({"condition": cond, "run": f"{q}:{f}:{j}", "window": w, "rows": int((r.cov & (r.wi == i)).sum()),
                             "kld": here, "others_mean": float(others.mean()), "others_min": float(others.min()),
                             "others_max": float(others.max()), "rank": int((others < here).sum()) + 1, "of": len(others) + 1})
    res["prose_rows_against_other_windows"] = rank
    res["tool"] = tool(cov, json.loads((cps.ROOT / "docs" / "paper" / "appendix-data.json").read_text())["stress"]["tool"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "overlap.json").write_text(json.dumps(res, indent=1) + "\n")

    L = ["# Amendment 2: rows that repeat calibration text", "",
         "Written by `scripts/stress_overlap.py`. A post hoc check, not declared in the amendment.", "",
         "- **What it checks.** The author's corpus keeps calibration and held-out text apart through the score mask:",
         "  a held-out position whose target lies in a 64-token sequence of the calibration text is not scored.",
         "  Amendment 2 scores every row from 64 on, so it scores rows that mask leaves out.",
         "- **Method.** The author's, reproduced: the same "
         f"{cal['calibration_sequences']:,} calibration sequences ({cal['unique']:,} unique)",
         "  and, on the spine panel, the same spans and positions as the author's filter.", "",
         "## Rows scored by the study that repeat calibration text", "",
         "| Panel | Windows hit | Condition | Rows scored | Rows that repeat calibration text |", "|---|---:|---|---:|---:|"]
    for p, v in res["panels"].items():
        for c, n in v["scored_rows"].items():
            L.append(f"| {p} | {v['windows_hit']} of {v['windows']} | {c} | {n:,} | {v['scored_rows_covered'][c]:,} |")
    L += ["", "toolL and toolS: rows 2048–4094, as in Table A9. Positions per window are in `overlap.json`.", "",
          "## P6, the one prediction that uses rows below 1024", "",
          f"{res['P6']['rows_dropped']} of its rows repeat calibration text (rows 192 on, one spine window).", "",
          "| P6 | As committed | Without those rows | Verdict |", "|---|---|---|---|"]
    for k, v in res["P6"]["as_committed"].items():
        x = res["P6"]["without_covered_rows"][k]
        L.append(f"| {k} | {v['difference']:+.5f} [{v['ci'][0]:+.5f}, {v['ci'][1]:+.5f}] | "
                 f"{x['difference']:+.5f} [{x['ci'][0]:+.5f}, {x['ci'][1]:+.5f}] | {v['verdict']} → {x['verdict']} |")
    ranks = [r["rank"] for r in rank]
    L += ["", "P1–P5 use rows 1024–2046 and contain none of these rows.", "",
          f"On those rows the window's KLD ranks {min(ranks)} to {max(ranks)} of {rank[0]['of']} among the spine windows, "
          f"over the {len(rank)} runs of S-g and S-x.", "",
          "## Table A9, the tool windows (descriptive)", "",
          "| Condition | Run | KLD, all rows (Table A9) | Rows that repeat calibration text | The rest |", "|---|---|---:|---:|---:|"]
    for c, t in res["tool"].items():
        for k, v in t.items():
            if isinstance(v, dict):
                L.append(f"| {c} | {k} | {v['kld']:.3f} | {v['kld_covered']:.3f} | {v['kld_rest']:.3f} |")
    n = res["tool"]["toolL"]["q2mix:1:2"]
    L += ["", f"Rows: {n['rows']:,} in all, {n['rows_covered']:,} repeat calibration text.", "",
          "| Condition | Ratio, all rows (Table A9) | Ratio, the rest only |", "|---|---:|---:|"]
    L += [f"| {c} | {t['ratio']:.3f} | {t['ratio_rest']:.3f} |" for c, t in res["tool"].items()]
    L += ["", "Ratio: Q4_K's frontier at Q2's original-routing traffic over Q2's KLD. The traffic is the whole decode's "
              "in both columns."]
    (OUT / "overlap.md").write_text("\n".join(L) + "\n")
    print((OUT / "overlap.md").read_text())


if __name__ == "__main__":
    main()
