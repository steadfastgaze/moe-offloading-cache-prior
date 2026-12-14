#!/usr/bin/env python3
"""Figures, tables and numbers for the paper appendix on 2, 3 and 4 bits.

Inputs: the frozen grid v1 runs of the five smaller models (results/<tag>/runs/*/{meta,kld,stats}.json), the same files
analyze.py and evaluate_frozen.py read. Granite, Trinity and LFM2 are out-of-sample under the frozen plan; OLMoE and
Qwen3.6 are the in-sample pilots. No new runs.

Pre-registered (frozen plan): the one-step ratios (H7) and the ratios against IQ2_S (H6 and the primary estimand);
this script recomputes them with analyze.py's bootstrap and asserts that they equal the committed matched.md tables
(the pilots' at the 1,000 resamples they were made with; everything reported here uses 2,000).
Exploratory (written after the grid): the direct IQ3_S-vs-Q4_K comparison at IQ2_S's traffic (Holm over its cells),
the split of each step into the KLD the extra bits save and the KLD the bias costs to pay for their bytes, and Q4_K's
bias cost per halving of traffic for one step vs two.

Outputs: results/derived/figures/b1-b3 *.png, results/derived/ladder-data.json and results/derived/ladder-tables.md.
Usage: ladder_appendix.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze  # noqa: E402
import cps  # noqa: E402

OUT = cps.ROOT / "results" / "derived"
FIG = OUT / "figures"
SEED, B = 20261106, 2000
MODELS = [  # name, tag, label, n_expert, top-k, shared expert, router, sample
    ("lfm2", "oos-lfm2-wiki", "LFM2-8B-A1B", 32, 4, False, "sigmoid", "out-of-sample"),
    ("granite", "oos-granite-wiki", "Granite-4.0-H-Tiny", 64, 6, True, "softmax", "out-of-sample"),
    ("olmoe", "pilot-olmoe-wiki", "OLMoE-1B-7B", 64, 8, False, "softmax", "in-sample pilot"),
    ("trinity", "oos-trinity-wiki", "Trinity-Nano-Preview", 128, 8, True, "sigmoid", "out-of-sample"),
    ("qwen36", "pilot-qwen36-wiki", "Qwen3.6-35B-A3B", 256, 8, True, "softmax", "in-sample pilot"),
]
LADDER = ["iq2_xs", "iq2_s", "iq3_s", "q4_k", "q6_k"]
NAME = {"iq2_xs": "IQ2_XS", "iq2_s": "IQ2_S", "iq3_s": "IQ3_S", "q4_k": "Q4_K", "q6_k": "Q6_K"}
BPW = {q: 8 * cps.TYPE_BLOCK[q][0] / cps.TYPE_BLOCK[q][1] for q in LADDER}
STEPS = [("iq2_s", "iq3_s"), ("iq3_s", "q4_k"), ("q4_k", "q6_k"), ("iq2_s", "q4_k")]  # (lower L, higher H)


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def load(tag, boot=B):
    """Runs of one model with analyze.py's per-run bootstrap (same seed, same resamples, so matched.md reproduces)."""
    runs = [r for d in sorted((cps.ROOT / "results" / tag / "runs").iterdir()) if d.is_dir() and (r := analyze.load_run(d))]
    n = len(runs[0]["chunks"])
    assert all(len(r["chunks"]) == n for r in runs)
    idx = np.random.default_rng(SEED).integers(0, n, size=(boot, n))
    full = np.arange(n)[None, :]
    rows = []
    for r in runs:
        m = r["meta"]
        rows.append({"id": r["id"], "quant": m["quant"], "frac": m.get("frac"), "factor": m["factor"],
                     "protect": m["protect"], "mib_per_token": r["bytes_per_token"] / 2**20,
                     "capacity": r["capacity"], "n_expert": r["n_expert"],
                     "kld": float(analyze.ratio_stats(r["chunks"], full)["kld"][0]),
                     "boot": analyze.ratio_stats(r["chunks"], idx)["kld"]})
    return rows, n


def at(front, T, key):
    """Point estimate or bootstrap vector of the frontier's KLD at traffic T (log-log); None if out of reach."""
    vals = [f["kld"] for f in front] if key == "kld" else [f["boot"] for f in front]
    return analyze.interp(front, T, "mib_per_token", "kld", vals)


def model_numbers(name, tag, boot=B):
    rows, n = load(tag, boot)
    fracs = sorted({r["frac"] for r in rows})
    orig = {}  # quantisation cost: original routing does not depend on the budget; check, then take the first budget
    for q in LADDER:
        o = [r for r in rows if r["quant"] == q and r["factor"] == "1"]
        if o:
            ks = [r["kld"] for r in o]
            assert max(ks) - min(ks) < 1e-3 * max(ks), (name, q, ks)  # Metal run-to-run noise only
            orig[q] = {"kld": o[0]["kld"], "ci": ci(o[0]["boot"]), "spread_across_budgets": max(ks) - min(ks)}
    budgets = {}
    for f in fracs:
        sel = [r for r in rows if r["frac"] == f]
        o = {q: next((r for r in sel if r["quant"] == q and r["factor"] == "1"), None) for q in LADDER}
        front = {q: analyze.front_of([r for r in sel if r["quant"] == q]) for q in LADDER}
        b = {"slots": {q: o[q]["capacity"] for q in LADDER if o[q]},
             "orig_mib": {q: o[q]["mib_per_token"] for q in LADDER if o[q]},
             "min_mib": {q: min(r["mib_per_token"] for r in sel if r["quant"] == q) for q in LADDER if o[q]}}
        # every arm against IQ2_S at IQ2_S's original traffic (pre-registered), and Q4_K against IQ3_S there (exploratory)
        L = o["iq2_s"]
        vs2 = {}
        for q in ("iq3_s", "q4_k", "q6_k"):
            if not o[q] or not L:
                continue
            kb = at(front[q], L["mib_per_token"], "boot")
            vs2[q] = None if kb is None else {
                "kld": float(at(front[q], L["mib_per_token"], "kld")),
                "ratio": float(at(front[q], L["mib_per_token"], "kld") / L["kld"]), "ci": ci(kb / L["boot"])}
        b["vs_iq2_s"] = vs2
        if vs2.get("iq3_s") and vs2.get("q4_k"):
            k3 = at(front["iq3_s"], L["mib_per_token"], "boot")
            k4 = at(front["q4_k"], L["mib_per_token"], "boot")
            r = vs2["q4_k"]["kld"] / vs2["iq3_s"]["kld"]
            c = ci(k4 / k3)
            # two-sided bootstrap p for ratio = 1 (resolution 1/B); Holm over all cells in summary()
            p = min(1.0, 2 * min(np.mean(k4 / k3 >= 1), np.mean(k4 / k3 <= 1)))
            b["q4_k_vs_iq3_s_at_iq2_s"] = {"ratio": r, "ci": c, "p": float(p),
                                           "verdict": "Q4_K" if c[1] < 1 else "IQ3_S" if c[0] > 1 else "tie"}
        # each step split into the KLD the extra bits save and the KLD the bias costs to pay for their bytes
        steps = {}
        for lq, hq in STEPS:
            if not o[lq] or not o[hq]:
                continue
            T = o[lq]["mib_per_token"]
            key = f"{lq}>{hq}"
            gain = o[lq]["boot"] - o[hq]["boot"]
            s = {"T": T, "need": o[hq]["mib_per_token"] / T, "gain": o[lq]["kld"] - o[hq]["kld"], "gain_ci": ci(gain)}
            kb = at(front[hq], T, "boot")
            if kb is None:
                s.update(reachable=False)
            else:
                kp = float(at(front[hq], T, "kld"))
                s.update(reachable=True, bias=kp - o[hq]["kld"], bias_ci=ci(kb - o[hq]["boot"]),
                         ratio=kp / o[lq]["kld"], ratio_ci=ci(kb / o[lq]["boot"]),
                         net=s["gain"] - (kp - o[hq]["kld"]), net_ci=ci(o[lq]["boot"] - kb))
            steps[key] = s
        b["steps"] = steps
        budgets[f"{f:g}"] = b
    return {"n_chunks": n, "orig": orig, "budgets": budgets}


def check_matched(data):
    """The pre-registered ratios recomputed here must equal analyze.py's committed matched.md to the printed digits.

    The pilots' committed tables used 1,000 resamples (summary.json "boot"); they are checked at that count. This
    appendix reports every model at the frozen plan's 2,000."""
    row = re.compile(r"^\| ([\d.]+) \| (\w+) \| (\w+) \| [\d.]+, [\d.]+ \| ([\d.]+) \[([\d.]+), ([\d.]+)\] \|")
    out = {}
    for name, tag, *_ in MODELS:
        nb = json.loads((cps.ROOT / "results" / tag / "summary.json").read_text())["boot"]
        d_ = data[name] if nb == B else model_numbers(name, tag, nb)
        n = 0
        for line in (cps.ROOT / "results" / tag / "matched.md").read_text().splitlines():
            m = row.match(line)
            if not m or m[3].lower() != "iq2_s" and (m[2].lower(), m[3].lower()) not in STEPS:
                continue
            b = d_["budgets"][m[1]]
            H, L = m[2].lower(), m[3].lower()
            x = b["vs_iq2_s"][H] if L == "iq2_s" and H in b["vs_iq2_s"] else b["steps"].get(f"{L}>{H}")
            if x is None or "ratio" not in x:
                continue
            c = x.get("ci") or x["ratio_ci"]
            assert f"{x['ratio']:.2f} [{c[0]:.2f}, {c[1]:.2f}]" == f"{m[4]} [{m[5]}, {m[6]}]", (name, line, x["ratio"], c)
            n += 1
        out[name] = {"ratios_equal": n, "resamples_of_committed_table": nb}
    return out


def summary(data) -> dict:
    """Counts and ranges the text quotes, over every (model, budget) cell where the comparison is defined."""
    s = {"one_step": {}, "partner": {"IQ3_S": [], "Q4_K": [], "tie": [], "only_IQ3_S": []}, "convexity": []}
    for name, *_ in MODELS:
        d = data[name]
        for f, b in d["budgets"].items():
            for k, st in b["steps"].items():
                e = s["one_step"].setdefault(k, {"cells": 0, "below_1": 0, "above_1": 0, "unreachable": 0, "ratios": []})
                if not st["reachable"]:
                    e["unreachable"] += 1
                    continue
                e["cells"] += 1
                e["below_1"] += st["ratio_ci"][1] < 1
                e["above_1"] += st["ratio_ci"][0] > 1
                e["ratios"].append(st["ratio"])
            p = b.get("q4_k_vs_iq3_s_at_iq2_s")
            if p:
                s["partner"][p["verdict"]].append(f"{name}@{f}")
            elif b["vs_iq2_s"].get("iq3_s"):
                s["partner"]["only_IQ3_S"].append(f"{name}@{f}")
            # Q4_K's bias cost per halving of traffic: at the cut that pays one step (to IQ3_S's traffic) vs two (to IQ2_S's)
            one, two = b["steps"].get("iq3_s>q4_k"), b["steps"].get("iq2_s>q4_k")
            if one and two and one["reachable"] and two["reachable"]:
                c1, c2 = one["bias"] / np.log2(one["need"]), two["bias"] / np.log2(two["need"])
                s["convexity"].append({"cell": f"{name}@{f}", "per_halving_one_step": c1, "per_halving_two_steps": c2,
                                       "ratio": c2 / c1})
    # Holm adjustment over every direct IQ3_S-vs-Q4_K comparison
    cells = sorted(((name, f) for name, *_ in MODELS for f, b in data[name]["budgets"].items()
                    if b.get("q4_k_vs_iq3_s_at_iq2_s")), key=lambda c: data[c[0]]["budgets"][c[1]]["q4_k_vs_iq3_s_at_iq2_s"]["p"])
    run = 0.0
    for i, (name, f) in enumerate(cells):
        x = data[name]["budgets"][f]["q4_k_vs_iq3_s_at_iq2_s"]
        run = max(run, min(1.0, x["p"] * (len(cells) - i)))
        x["p_holm"] = run
        x["verdict_holm"] = x["verdict"] if run < 0.05 else "tie"
    s["holm_family"] = len(cells)
    for e in s["one_step"].values():
        e["range"] = [min(e["ratios"]), max(e["ratios"])] if e["ratios"] else None
    s["orig_step_factor"] = {name: {f"{a}>{b_}": data[name]["orig"][a]["kld"] / data[name]["orig"][b_]["kld"]
                                    for a, b_ in STEPS[:3] if a in data[name]["orig"] and b_ in data[name]["orig"]}
                             for name, *_ in MODELS}
    s["byte_ratio"] = {f"{a}>{b_}": cps.TYPE_BLOCK[b_][0] / cps.TYPE_BLOCK[a][0] for a, b_ in STEPS}
    # each step's saving as a share of the previous step's (original routing)
    s["saving_share"] = {}
    for name, *_ in MODELS:
        o = {q: v["kld"] for q, v in data[name]["orig"].items()}
        s["saving_share"][name] = {"3>4 vs 2>3": (o["iq3_s"] - o["q4_k"]) / (o["iq2_s"] - o["iq3_s"]),
                                   "4>6 vs 3>4": (o["q4_k"] - o["q6_k"]) / (o["iq3_s"] - o["q4_k"])}
    return s


# ------------------------------------------------------------------------------------------------------------ tables

def label(name):
    m = next(x for x in MODELS if x[0] == name)
    return f"{m[2]} ({m[3]}{', shared' if m[5] else ''}{', pilot' if m[7] != 'out-of-sample' else ''})"


def r_ci(x, d=2, key="ci"):
    return f"{x['ratio']:.{d}f} [{x[key][0]:.{d}f}, {x[key][1]:.{d}f}]"


def tables(data) -> dict:
    t = {}
    # B1: quantisation cost of each arm (original routing: the cache changes traffic, not outputs)
    rows = ["| Model (experts) | IQ2_XS | IQ2_S | IQ3_S | Q4_K | Q6_K | IQ2_S/IQ3_S | IQ3_S/Q4_K | Q4_K/Q6_K |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, *_ in MODELS:
        o = data[name]["orig"]
        cells = [f"{o[q]['kld']:.4f}" if q in o else "–" for q in LADDER]
        fac = data["_summary"]["orig_step_factor"][name]
        rows.append(f"| {label(name)} | " + " | ".join(cells) + " | " +
                    " | ".join(f"{fac[k]:.2f}×" for k in ("iq2_s>iq3_s", "iq3_s>q4_k", "q4_k>q6_k")) + " |")
    br = data["_summary"]["byte_ratio"]
    rows.append(f"| Bits per weight (bytes ratio of the step) | {BPW['iq2_xs']:.2f} | {BPW['iq2_s']:.2f} | "
                f"{BPW['iq3_s']:.2f} | {BPW['q4_k']:.2f} | {BPW['q6_k']:.2f} | {br['iq2_s>iq3_s']:.2f}× | "
                f"{br['iq3_s>q4_k']:.2f}× | {br['q4_k>q6_k']:.2f}× |")
    t["B1"] = "\n".join(rows)
    # B2: one step at a time (pre-registered H7), ratio at the lower arm's original traffic
    rows = ["| Model (experts) | Budget | IQ2_S → IQ3_S | IQ3_S → Q4_K | Q4_K → Q6_K |", "|---|---:|---|---|---|"]
    for name, *_ in MODELS:
        for f, b in data[name]["budgets"].items():
            c = []
            for k in ("iq2_s>iq3_s", "iq3_s>q4_k", "q4_k>q6_k"):
                st = b["steps"].get(k)
                c.append("infeasible" if st is None else "out of reach" if not st["reachable"] else r_ci(st, key="ratio_ci"))
            rows.append(f"| {label(name)} | {f} | " + " | ".join(c) + " |")
    t["B2"] = "\n".join(rows)
    # B3: the partner for the bias at IQ2_S's traffic
    rows = ["| Model (experts) | Budget | IQ2_S original: MiB/token | IQ3_S + bias vs IQ2_S | Q4_K + bias vs IQ2_S | "
            "Q6_K + bias vs IQ2_S | Q4_K vs IQ3_S, both biased (exploratory) | Better partner (Holm) |",
            "|---|---:|---:|---|---|---|---|---|"]
    for name, *_ in MODELS:
        for f, b in data[name]["budgets"].items():
            v = b["vs_iq2_s"]
            c = ["infeasible" if q not in v else "out of reach" if v[q] is None else r_ci(v[q]) for q in ("iq3_s", "q4_k", "q6_k")]
            p = b.get("q4_k_vs_iq3_s_at_iq2_s")
            if p:
                dd = r_ci(p, 3) + (f", p {p['p']:.3f}" if p["p"] > 0 else ", p < 0.001")
                best = {"tie": "neither"}.get(p["verdict_holm"], p["verdict_holm"])
                if p["verdict"] != p["verdict_holm"]:
                    best += f" ({p['verdict']} before the Holm adjustment)"
            elif v.get("iq3_s"):
                dd, best = "–", "IQ3_S (only one in reach)"
            else:
                dd, best = "–", "none in reach"
            rows.append(f"| {label(name)} | {f} | {b['orig_mib']['iq2_s']:.1f} | " + " | ".join(c) + f" | {dd} | {best} |")
    t["B3"] = "\n".join(rows)
    # B4: each step split into what the bits save and what the bias costs, at budget 0.25 (all models, all reachable)
    def split_rows(fracs):
        out = ["| Model (experts) | Budget | Step | Traffic cut needed | KLD the bits save | KLD the bias costs [95% CI] | "
               "Net KLD change | Ratio |", "|---|---:|---|---:|---:|---|---:|---:|"]
        for name, *_ in MODELS:
            for f, b in data[name]["budgets"].items():
                if f not in fracs:
                    continue
                for k in ("iq2_s>iq3_s", "iq3_s>q4_k", "iq2_s>q4_k", "q4_k>q6_k"):
                    st = b["steps"].get(k)
                    if st is None:
                        continue
                    lq, hq = k.split(">")
                    step = f"{NAME[lq]} → {NAME[hq]}"
                    if not st["reachable"]:
                        out.append(f"| {label(name)} | {f} | {step} | ×{st['need']:.2f} | {st['gain']:.4f} | out of reach | – | – |")
                        continue
                    lo_ = f"{st['bias_ci'][0]:.4f}".replace("-", "−")
                    net = f"{-st['net']:+.4f}".replace("-", "−")
                    out.append(f"| {label(name)} | {f} | {step} | ×{st['need']:.2f} | {st['gain']:.4f} | "
                               f"{st['bias']:.4f} [{lo_}, {st['bias_ci'][1]:.4f}] | {net} | {st['ratio']:.2f} |")
        return "\n".join(out)
    t["B4"] = split_rows({"0.25"})
    t["B4full"] = split_rows({f for name, *_ in MODELS for f in data[name]["budgets"]})
    # B5: Q4_K's bias per halving of traffic, one step vs two
    rows = ["| Cell | Per halving, one step (to IQ3_S's traffic) | Per halving, two steps (to IQ2_S's traffic) | Ratio |",
            "|---|---:|---:|---:|"]
    for c in data["_summary"]["convexity"]:
        name, f = c["cell"].split("@")
        rows.append(f"| {label(name)}, {f} | {c['per_halving_one_step']:.4f} | {c['per_halving_two_steps']:.4f} | "
                    f"{c['ratio']:.2f}× |")
    t["B5"] = "\n".join(rows)
    return t


# ----------------------------------------------------------------------------------------------------------- figures

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
# categorical slots 1-3 (validated all-pairs, light mode; aqua below 3:1 -> direct labels and tables), by bit-width
ARM_COL = {"iq3_s": "#2a78d6", "q4_k": "#eb6834", "q6_k": "#1baf7a", "iq2_s": MUTED}
ARM_MARK = {"iq3_s": "o", "q4_k": "s", "q6_k": "D", "iq2_s": "v"}
MODEL_MARK = {"lfm2": "o", "granite": "s", "olmoe": "^", "trinity": "D", "qwen36": "v"}
FRACS = ["0.125", "0.25", "0.375", "0.5", "0.75"]


def plain_log(ax):
    """Log axes with plain tick labels (0.01, 0.1, 10) and no labelled minor ticks."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for a, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
        if scale == "log":
            a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            a.set_minor_formatter(NullFormatter())


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def short(name):
    m = next(x for x in MODELS if x[0] == name)
    return f"{m[2]}\n{m[3]} experts, {'shared expert' if m[5] else 'no shared expert'}" + \
        (" (pilot)" if m[7] != "out-of-sample" else "")


def fig_partner(plt, data):
    """B1: each higher-bit arm with the bias, against IQ2_S at IQ2_S's traffic, by budget."""
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.9), dpi=160, sharey=True, facecolor=SURFACE)
    lo_, hi_ = 0.3, 3.4
    for ax, (name, *_) in zip(axes, MODELS):
        style(ax)
        ax.set_yscale("log")
        bud = data[name]["budgets"]
        xs = [i for i, f in enumerate(FRACS) if f in bud]
        for off, q in zip((-0.18, 0, 0.18), ("iq3_s", "q4_k", "q6_k")):
            px, py, pl, ph = [], [], [], []
            for i, f in enumerate(FRACS):
                if f not in bud or q not in bud[f]["vs_iq2_s"]:
                    continue
                v = bud[f]["vs_iq2_s"][q]
                if v is None:
                    ax.plot(i + off, hi_ * 0.9, marker=ARM_MARK[q], ms=5, mfc="none", mec=ARM_COL[q], mew=1.2, ls="none")
                    continue
                px.append(i + off), py.append(v["ratio"]), pl.append(v["ratio"] - v["ci"][0]), ph.append(v["ci"][1] - v["ratio"])
            if px:
                ax.errorbar(px, py, yerr=[pl, ph], color=ARM_COL[q], lw=1.2, marker=ARM_MARK[q], ms=5.5, capsize=0,
                            mec=SURFACE, mew=0.8, label=f"{NAME[q]} + bias")
        ax.axhline(1, color=INK, lw=1)
        ax.set_xticks(xs, [FRACS[i] for i in xs])
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(lo_, hi_)
        ax.set_title(short(name), fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("budget (× Q4_K expert bytes)", fontsize=8, color=INK)
    axes[0].set_ylabel("KLD ratio vs IQ2_S at IQ2_S's traffic\n(< 1: the higher-bit arm + bias wins)", fontsize=8.5, color=INK)
    for ax in axes:
        plain_log(ax)
    axes[0].set_yticks([0.3, 0.5, 0.7, 1, 1.5, 2, 3], ["0.3", "0.5", "0.7", "1", "1.5", "2", "3"])
    axes[0].text(4.45, 1.04, "IQ2_S", fontsize=7, color=MUTED, ha="right", va="bottom")
    handles, labels = axes[2].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], marker="o", ls="none", mfc="none", mec=MUTED, ms=5))
    labels.append("hollow marker at the top: out of reach")
    fig.legend(handles, labels, loc="upper right", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.995, 1.0))
    fig.text(0.01, 0.01, "wikitext-2 test, 64 windows (OLMoE 160), KLD against BF16. Bars: 95% paired window bootstrap. "
             "Missing budget: not run (pilots).", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(FIG / "b1_partner_at_2bit_traffic.png", facecolor=SURFACE)
    plt.close(fig)


def fig_split(plt, data):
    """B2: every one-step move, what the extra bits save against what the bias costs to pay for their bytes."""
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160, facecolor=SURFACE)
    style(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    floor = 5e-4
    for k, q in (("iq2_s>iq3_s", "iq3_s"), ("iq3_s>q4_k", "q4_k"), ("q4_k>q6_k", "q6_k")):
        for name, *_ in MODELS:
            for f, b in data[name]["budgets"].items():
                st = b["steps"].get(k)
                if not st or not st["reachable"]:
                    continue
                y = max(st["bias"], floor)
                ax.errorbar(st["gain"], y, yerr=None if st["bias"] < floor else
                            [[st["bias"] - max(st["bias_ci"][0], floor)], [st["bias_ci"][1] - st["bias"]]],
                            color=ARM_COL[q], marker=MODEL_MARK[name], ms=6, mec=SURFACE, mew=0.7, lw=1, capsize=0,
                            alpha=0.9)
    lim = (floor * 0.8, 0.5)
    ax.plot(lim, lim, color=INK, lw=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.text(0.0025, 0.0006, "the step pays\n(the bias costs less than the bits save)", fontsize=8, color=INK)
    ax.text(0.0006, 0.03, "the step loses", fontsize=8, color=INK)
    plain_log(ax)
    ax.set_xlabel("KLD the extra bits save (lower arm's minus higher arm's, original routing)", fontsize=8.5, color=INK)
    ax.set_ylabel("KLD the bias costs to reach the lower arm's traffic", fontsize=8.5, color=INK)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=ARM_COL[q], marker="o", ls="none", ms=6) for q in ("iq3_s", "q4_k", "q6_k")]
    l1 = ["IQ2_S → IQ3_S", "IQ3_S → Q4_K", "Q4_K → Q6_K"]
    h2 = [Line2D([], [], color=MUTED, marker=MODEL_MARK[n], ls="none", ms=6) for n, *_ in MODELS]
    l2 = [f"{m[2]} ({m[3]})" for m in MODELS]
    leg = ax.legend(h1, l1, loc="upper left", fontsize=7.5, frameon=False, title="step (colour)", title_fontsize=7.5)
    ax.add_artist(leg)
    ax.legend(h2, l2, loc="lower left", bbox_to_anchor=(1.01, 0), fontsize=7.5, frameon=False, title="model (shape)",
              title_fontsize=7.5)
    fig.text(0.01, 0.01, f"Every model and budget where the step is in reach. Bars: 95% paired window bootstrap. "
             f"Bias costs below {floor:g} drawn at {floor:g}.", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "b2_what_a_step_saves_and_costs.png", facecolor=SURFACE)
    plt.close(fig)


def fig_frontiers(plt, data, rows_by_model, frac=0.25):
    """B3: the raw frontiers at one budget: KLD against decode traffic, every arm, every policy."""
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.6), dpi=160, facecolor=SURFACE)
    for ax, (name, *_) in zip(axes, MODELS):
        style(ax)
        ax.set_xscale("log")
        ax.set_yscale("log")
        sel = [r for r in rows_by_model[name] if r["frac"] == frac]
        for q in ("iq2_s", "iq3_s", "q4_k", "q6_k"):
            pts = sorted([r for r in sel if r["quant"] == q], key=lambda r: r["mib_per_token"])
            if not pts:
                continue
            fr = analyze.front_of(pts)
            ax.plot([r["mib_per_token"] for r in pts], [r["kld"] for r in pts], ls="none", marker=ARM_MARK[q], ms=3.5,
                    color=ARM_COL[q], alpha=0.45)
            ax.plot([r["mib_per_token"] for r in fr], [r["kld"] for r in fr], color=ARM_COL[q], lw=1.6,
                    ls="--" if q == "iq2_s" else "-")
            o = next(r for r in pts if r["factor"] == "1")
            ax.annotate(NAME[q], (o["mib_per_token"], o["kld"]), xytext=(3, 2), textcoords="offset points",
                        fontsize=7, color=INK)
        t = next(r for r in sel if r["quant"] == "iq2_s" and r["factor"] == "1")["mib_per_token"]
        ax.axvline(t, color=MUTED, lw=0.9, ls=":")
        ax.set_title(short(name), fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("decode traffic (MiB/token)", fontsize=8, color=INK)
        from matplotlib.ticker import LogLocator
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        plain_log(ax)
    axes[0].set_ylabel("KLD vs BF16", fontsize=8.5, color=INK)
    fig.text(0.01, 0.01, f"Budget {frac:g}. Dots: every policy run (original routing at the right end of each arm). "
             "Lines: each arm's frontier (IQ2_S dashed). Dotted: IQ2_S's original-routing traffic.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / f"b3_frontiers_budget_{frac:g}.png", facecolor=SURFACE)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).parent))

    FIG.mkdir(parents=True, exist_ok=True)
    data, rows_by_model = {}, {}
    for name, tag, *_ in MODELS:
        data[name] = model_numbers(name, tag)
        rows_by_model[name] = load(tag)[0]
    data["_matched_check"] = check_matched(data)
    data["_models"] = [dict(zip(("name", "tag", "label", "n_expert", "top_k", "shared", "router", "sample"), m)) for m in MODELS]
    data["_bpw"] = BPW
    data["_bootstrap"] = {"resamples": B, "seed": SEED, "unit": "window (chunk), paired across runs of one model"}
    data["_summary"] = summary(data)
    (OUT / "ladder-data.json").write_text(json.dumps(data, indent=1, default=float))
    fig_partner(plt, data)
    fig_split(plt, data)
    fig_frontiers(plt, data, rows_by_model)
    blk = tables(data)
    (OUT / "ladder-tables.md").write_text("<!-- generated by scripts/ladder_appendix.py; do not edit by hand -->\n\n"
                                          + "\n\n".join(f"## {k}\n\n{v}" for k, v in blk.items()) + "\n")
    print(json.dumps({"matched": data["_matched_check"], "summary": data["_summary"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
