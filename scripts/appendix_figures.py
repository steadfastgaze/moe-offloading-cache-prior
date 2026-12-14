#!/usr/bin/env python3
"""Figures, tables and numbers for the paper appendix on cache dynamics.

Inputs (Amendment 1's 64 wikitext windows, budget 0.2202, exploratory analyses declared in Amendment 2):
- results/qwen38-wiki64-eviction: eviction policies x {Q2 at 223 slots, Q4_K at 112 slots} x {original, 2:2,
  x-inf/1}, each with turnover.{json,npz} from the replayed CPS1 trace;
- the per-token KLD dumps of those runs (work/kld/qwen38/), for the bias increment by decode position;
- results/qwen38-stress: Amendment 2's grid (per-window 64-token bins, turnover.{json,npz}) and its mechanical
  evaluation amendment2.json (section A.8).

Outputs: results/derived/figures/a1-a7 *.png, results/derived/appendix-data.json (every number the text quotes)
and results/derived/appendix-tables.md.
Usage: appendix_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

TAG = cps.ROOT / "results" / "qwen38-wiki64-eviction" / "runs"
OUT = cps.ROOT / "results" / "derived"
FIG = OUT / "figures"
SEED, B = 20261106, 2000
ARMS = [("q2mix", 223, "Q2 mix, 223 slots"), ("q4_k", 112, "Q4_K, 112 slots")]
ROUTING = [("1", 2, "original routing"), ("2", 2, "Cache-Prior ×2, protect 2"), ("inf", 1, "Cache-Prior ×inf, protect 1")]
EVICTION = [("lru", "LRU"), ("lfu-h32", "LFU, halve /32"), ("lfu", "LFU, halve /128"), ("lfu-h512", "LFU, halve /512"),
            ("lfu-h2048", "LFU, halve /2048"), ("lfu-h0", "LFU, no decay")]
# validated categorical slots 1-3 (light mode; all-pairs safe), text and surface tokens
COL = ["#2a78d6", "#eb6834", "#1baf7a"]
# eviction policies by memory length (LFU halving period, short to none): validated ordinal blue ramp; LRU dashed ink
RAMP = {"lfu-h32": "#86b6ef", "lfu": "#5598e7", "lfu-h512": "#2a78d6", "lfu-h2048": "#1c5cab", "lfu-h0": "#0d366b"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def rid(q, f, j, pol):
    return cps.run_id(q, 0.2202, f, j, pol)


def have(r):
    return (TAG / r / "turnover.json").exists() and (TAG / r / "kld.json").exists()


def per_token(r):
    meta = json.loads((TAG / r / "meta.json").read_text())
    return np.fromfile(meta["env"]["LLAMA_CPS_KLD_DUMP"] + ".kld.f32", dtype=np.float32).astype(np.float64).reshape(64, 511)


def boot_idx(n):
    return np.random.default_rng(SEED).integers(0, n, size=(B, n))


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def run_numbers(r):
    """Traffic, substitutions and KLD of one run, from its instrument stats and kld.json."""
    s = json.loads((TAG / r / "stats.json").read_text())["layers"]
    tok = s[0]["decode"]["tokens"]
    ch = np.array(json.loads((TAG / r / "kld.json").read_text())["chunks"])
    tj = json.loads((TAG / r / "turnover.json").read_text())
    return {"mib_per_token": sum(l["decode"]["bytes"] for l in s) / tok / 2**20,
            "changed_per_token_layer": sum(l["decode"]["changed"] for l in s) / (tok * len(s)),
            "loads_per_token_layer": sum(l["decode"]["misses"] for l in s) / (tok * len(s)),
            "kld": float(ch[:, 1].sum() / ch[:, 0].sum()), "window_kld": (ch[:, 1] / ch[:, 0]).tolist(),
            "retained_end": tj["retained_at"].get("510"), "replay_exact": tj["exact"]}


def tables(data) -> dict:
    """The appendix's tables, generated from appendix-data.json: name -> markdown."""
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    f4 = lambda x: f"{x:.4f}"  # noqa: E731
    br = lambda x, lo, f=f4: f"{f(x)} [{f(lo[0])}, {f(lo[1])}]"  # noqa: E731
    rname = {"1": "original", "2": "2:2", "inf": "×inf/1"}
    blk = {}
    out = ["**Table A1.** Cache turnover during the 511-token decode, decaying LFU (halve /128).", "",
           "| Arm | Routing | Resident share of the decode-start cache at 15 / 63 / 127 / 255 / 510 | At 510 [95% CI] "
           "| Loads per layer | Decode-start slots lost | Loads per lost slot | Substituted routes per token-layer "
           "| MiB/token |", "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for q, cap, title in ARMS:
        for f, j, _ in ROUTING:
            t = data["turnover_lfu128"][f"{q}:{f}:{j}"]
            e = data["eviction"][f"{q}:{f}:{j}:lfu"]
            r = t["retained"]
            out.append(f"| {title} | {rname[f]} | {' / '.join(f3(r[p]) for p in ('15', '63', '127', '255'))} "
                       f"| {br(r['510'], t['retained_ci_510'], f3)} | {t['loads_per_layer_over_decode']:.1f} "
                       f"| {t['slots_replaced_at_510']:.1f} | {t['reloads_per_replaced_slot']:.2f} "
                       f"| {e['changed_per_token_layer']:.3f} | {e['mib_per_token']:.2f} |")
    blk["A1"], out = out, []
    for q, cap, title in ARMS:
        if out:
            blk["A2a"], out = out, []
        out += [f"**Table A2{'ab'[ARMS.index((q, cap, title))]}.** Eviction policy, {title}. Increment: KLD minus "
                "original routing's under the same policy [95% paired CI]. Δ vs /128: the policy's KLD minus the "
                "study's policy's, same routing rule [95% paired CI].", "",
                "| Routing | Measure | " + " | ".join(e[1] + (" (study)" if e[0] == "lfu" else "") for e in EVICTION) + " |",
                "|---|---|" + "---:|" * len(EVICTION)]
        for f, j, _ in ROUTING:
            vs = [data["eviction"][f"{q}:{f}:{j}:{pol}"] for pol, _ in EVICTION]
            out.append(f"| {rname[f]} | MiB/token | " + " | ".join(f"{v['mib_per_token']:.2f}" for v in vs) + " |")
            out.append(f"| {rname[f]} | resident at 510 | " + " | ".join(f3(v["retained_end"]) for v in vs) + " |")
            if f != "1":
                out.append(f"| {rname[f]} | substituted routes per token-layer | "
                           + " | ".join(f"{v['changed_per_token_layer']:.3f}" for v in vs) + " |")
                out.append(f"| {rname[f]} | increment | " + " | ".join(br(v["dkld"], v["dkld_ci"]) for v in vs) + " |")
                out.append(f"| {rname[f]} | Δ vs /128 | " + " | ".join(
                    "—" if "vs_lfu128" not in v else br(v["vs_lfu128"]["kld_diff"], v["vs_lfu128"]["kld_diff_ci"])
                    for v in vs) + " |")
    blk["A2b"], out = out, []
    out += ["**Table A3.** The matched ratio under each eviction policy: Q4_K's frontier (original, 2:2, ×inf/1 "
            "under that policy) interpolated log-log at Q2's original-routing traffic under the same policy, divided by "
            "Q2's KLD [95% paired CI].", "", "| Policy | Q2 original: MiB/token | Q2 original: KLD | KLD ratio |",
            "|---|---:|---:|---|"]
    for pol, plab in EVICTION:
        t = data["thesis_ratio_by_policy"][pol]
        out.append(f"| {plab} | {t['q2_mib_per_token']:.2f} | {f4(t['q2_kld'])} | "
                   + ("unreachable" if t["ratio"] is None else br(t["ratio"], t["ratio_ci"], f3)) + " |")
    blk["A3"], out = out, []
    out += ["**Table A4.** The bias increment by decode position, decaying LFU (halve /128). Slope: per-window OLS "
            "over positions 128–510, per 1,000 tokens. Late − early: positions 256–510 minus 128–255. p: two-sided "
            f"percentile bootstrap; Holm over all {data['length_holm_family']} tests. Equivalence: the late − early CI "
            "against ±15% of the 128–255 increment (P6's margin).", "",
            "| Arm | Routing | Increment 0–63 | 128–255 | 256–510 | Slope per 1,000 tokens [CI] | p (Holm) "
            "| Late − early [CI] | As share of 128–255 | p (Holm) | ±15% |",
            "|---|---|---:|---:|---:|---|---:|---|---|---:|---|"]
    for q, cap, title in ARMS:
        for f, j, _ in ROUTING[1:]:
            L = data["length_lfu128"][f"{q}:{f}:{j}"]
            out.append(f"| {title} | {rname[f]} | {f4(L['increment_0_63'])} | {f4(L['increment_128_255'])} "
                       f"| {f4(L['increment_256_510'])} | {br(L['slope_per_1000_tokens'], L['slope_ci_per_1000'])} "
                       f"| {L['p_slope']:.3f} ({L['p_holm_slope']:.2f}) "
                       f"| {br(L['late_minus_early'], L['late_minus_early_ci'])} "
                       f"| {L['late_minus_early_relative_ci'][0]:+.0%} to {L['late_minus_early_relative_ci'][1]:+.0%} "
                       f"| {L['p_late_minus_early']:.3f} ({L['p_holm_late_minus_early']:.2f}) "
                       f"| {L['equivalence_15pct']} |")
    blk["A4"] = out
    blk["identical"] = ["Policies whose instrument counters (prefill and decode, all 48 layers) are identical: "
                        + "; ".join(data["identical_counters"]) + "."]
    return {k: "\n".join(v) for k, v in blk.items()}


def stress_tables(data) -> dict:
    """Section A.8's tables (Amendment 2), from appendix-data.json's "stress" entry."""
    S = data["stress"]
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    f4 = lambda x: f"{x:.4f}"  # noqa: E731
    br = lambda x, lo, f=f4: f"{f(x)} [{f(lo[0])}, {f(lo[1])}]"  # noqa: E731
    sg = lambda x, lo: f"{x:+.4f} [{lo[0]:+.4f}, {lo[1]:+.4f}]"  # noqa: E731
    blk = {}
    ev = S["amendment2"]
    out = ["**Table A5.** The stress test's six predictions, P1 to P6, evaluated mechanically by `scripts/stress_analyze.py` (written "
           "before the grid ran). Rows 1024–2046; windows resampled within panel. Ratio predictions hold if the 95% "
           "upper bound is below 1; equivalence predictions hold if the 95% CI of the difference lies within ±15% of "
           "the reference increment.", "", "| Prediction | Comparison | Estimate [95% CI] | Margin | Verdict |",
           "|---|---|---|---:|---|"]
    for c in ("L", "Sg", "Sx"):
        r = ev["P1"][c]
        out.append(f"| P1 | {c}: Q4_K + bias vs Q2 at Q2's traffic, KLD ratio | {br(r['ratio'], r['ci'], f3)} | < 1 "
                   f"| {r['verdict']} |")
    for p in ("heldout_wikitext_test", "heldout_c4", "heldout_code", "heldout_spine"):
        r = ev["P2"][p]
        out.append(f"| P2 | L, {p.replace('heldout_', '').replace('_test', '')} only: KLD ratio "
                   f"| {br(r['ratio'], r['ci'], f3)} | < 1 | {r['verdict']} |")
    for c in ("L", "Sg", "Sx"):
        r = ev["P3"][c]
        out.append(f"| P3 | {c}: Q4_K ×inf/1 minus Q2 2:2, MiB/token ({r['q4_inf_1_mib_per_token']:.2f} vs "
                   f"{r['q2_2_2_mib_per_token']:.2f}) | [{r['difference_ci'][0]:.2f}, {r['difference_ci'][1]:.2f}] "
                   f"| > 0 | {r['verdict']} |")
    lab = {"P4": "S-g minus L", "P5": "S-x minus S-g", "P6": "S-g, 1024–2046 minus 192–1023"}
    for name in ("P4", "P5", "P6"):
        for k, r in ev[name].items():
            out.append(f"| {name} | Q4_K {k.replace('inf:1', '×inf/1')} increment, {lab[name]} "
                       f"| {sg(r['difference'], r['ci'])} | ±{r['margin']:.4f} | {r['verdict']} |")
    blk["A5"], out = out, []
    out += ["**Table A6.** The bias increment over a 1,983-token decode (S-g: 64-token prompt, one cache across "
            "windows; not declared in advance except P6's late − early for Q4_K). Increment: KLD minus original "
            "routing's on the same rows, mean over windows. Relative: the increment divided by original routing's KLD "
            "in the same band. Slope: per-window OLS over 64-token bins from 192 to 2046, per 1,000 tokens. p: "
            f"two-sided stratified bootstrap, Holm over {S['length_holm_family']} tests (slope and late − early).", "",
            "| Arm | Routing | Increment 64–191 | 192–1023 | 1024–2046 | Late − early [CI] | p (Holm) "
            "| Slope per 1,000 tokens [CI] | p (Holm) | Relative 192–1023 | 1024–2046 | Relative late − early [CI] |",
            "|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---|"]
    for key, L in S["length_sg"].items():
        q, f, j = key.split(":")
        out.append(f"| {dict(q2mix='Q2 mix, 223 slots', q4_k='Q4_K, 112 slots')[q]} | {'2:2' if f == '2' else '×inf/1'} "
                   f"| {f4(L['inc_64_191'])} | {f4(L['inc_192_1023'])} | {f4(L['inc_1024_2046'])} "
                   f"| {sg(L['late_minus_early'], L['late_minus_early_ci'])} | {L['p_late_minus_early']:.3f} "
                   f"({L['p_holm_late_minus_early']:.2f}) | {sg(L['slope_per_1000'], L['slope_ci'])} "
                   f"| {L['p_slope']:.3f} ({L['p_holm_slope']:.2f}) | {L['rel_192_1023']:.3f} | {L['rel_1024_2046']:.3f} "
                   f"| {L['rel_late_minus_early']:+.3f} [{L['rel_ci'][0]:+.3f}, {L['rel_ci'][1]:+.3f}] |")
    blk["A6"], out = out, []
    out += ["**Table A7.** Prompt length after the warm-up: the increment in S-g minus the increment in L, by band of "
            "position [95% CI] (not declared in advance). In L, decode starts at 1024 after a 1024-token prompt; in "
            "S-g, after a 64-token prompt and 960 decoded tokens.", "",
            "| Arm | Routing | L increment 1024–2046 | 1024–1151 | 1152–1535 | 1536–2046 |", "|---|---|---:|---|---|---|"]
    for key, g in S["prompt_gap"].items():
        q, f, j = key.split(":")
        out.append(f"| {dict(q2mix='Q2 mix', q4_k='Q4_K')[q]} | {'2:2' if f == '2' else '×inf/1'} | {f4(g['l_increment'])} | "
                   + " | ".join(sg(b["diff"], b["ci"]) for b in g["bands"]) + " |")
    blk["A7"], out = out, []
    out += ["**Table A8.** Under original routing the cache forgets its start: windows whose per-position expert "
            "loads (mean over 48 layers) are identical between two conditions at every position from p to 2046, "
            "and the p from which they are.", "",
            "| Arm | Pair | Compared from | Windows identical from the first compared position | Median p | Latest p |",
            "|---|---|---:|---:|---:|---:|"]
    for key, c in S["coupling"].items():
        q, pair = key.split(":")
        out.append(f"| {dict(q2mix='Q2 mix, 223 slots', q4_k='Q4_K, 112 slots')[q]} | {pair.replace('Sg', 'S-g').replace('Sx', 'S-x')} "
                   f"| {c['from']} | {c['identical_from_start']} / {c['windows']} | {c['median_p']:.0f} | {c['max_p']} |")
    blk["A8"], out = out, []
    out += ["**Table A9.** The four tool-calling windows (4096 tokens, chat template; descriptive, no CI). Rows "
            "2048–4094. toolL: 2048-token prompt, cold cache; toolS: 64-token prompt, one cache across the four "
            "windows. Ratio: Q4_K's frontier at Q2's original-routing traffic, as in P1. Some of these rows repeat "
            "calibration text (§A.8.5).", "",
            "| Condition | Q2 original: MiB/token | KLD | Q2 2:2 | Q2 ×inf/1 | Q4_K original: MiB/token | KLD "
            "| Q4_K 2:2 | Q4_K ×inf/1 | Ratio |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c, t in S["tool"].items():
        out.append(f"| {c} | {t['q2mix:1:2']['mib']:.1f} | {f3(t['q2mix:1:2']['kld'])} | {f3(t['q2mix:2:2']['kld'])} "
                   f"| {f3(t['q2mix:inf:1']['kld'])} | {t['q4_k:1:2']['mib']:.1f} | {f3(t['q4_k:1:2']['kld'])} "
                   f"| {f3(t['q4_k:2:2']['kld'])} | {f3(t['q4_k:inf:1']['kld'])} "
                   f"| {('%.3f' % t['ratio']) if t['ratio'] is not None else t['ratio_note']} |")
    blk["A9"] = out
    return {k: "\n".join(v) for k, v in blk.items()}


def stress(plt, data):
    """Section A.8: Amendment 2's grid (results/qwen38-stress), figures A5-A7 and the numbers of Tables A5-A9."""
    from stress_analyze import Run as SRun, strat_idx, interp_loglog, Q4_POL
    res = cps.ROOT / "results" / "qwen38-stress"
    panels = json.loads((cps.WORK / "stress" / "panels.json").read_text())
    S = {"amendment2": json.loads((res / "amendment2.json").read_text())}
    CFG = [("q4_k", "2", 2), ("q4_k", "inf", 1), ("q2mix", "2", 2), ("q2mix", "inf", 1)]
    RCOL = {"2": COL[1], "inf": COL[2]}
    RLAB = {"2": "Cache-Prior ×2, protect 2", "inf": "Cache-Prior ×inf, protect 1"}
    ARM = {"q4_k": "Q4_K, 112 slots", "q2mix": "Q2 mix, 223 slots"}
    runs = {}

    def run(c, q, f, j):
        k = (c, q, f, j)
        if k not in runs:
            runs[k] = SRun(c, q, f, j)
        return runs[k]

    def band(c, q, f, j, lo, hi):
        """Per-window (increment, base KLD) on rows lo..hi-1."""
        a, o = run(c, q, f, j), run(c, q, "1", 2)
        an, ad = a.kld_rows(lo, hi)
        on, od = o.kld_rows(lo, hi)
        return an / ad - on / od, on / od

    def pval(b):
        return float(2 * min((b <= 0).mean(), (b >= 0).mean()))

    wins = run("Sg", "q4_k", "1", 2).windows
    idx = strat_idx([panels[w] for w in wins])
    edges = [64, 128] + list(range(256, 2048, 128)) + [2047]

    # Figure A5: increment by position; Figure A6: relative to original routing's KLD
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=160, facecolor=SURFACE)
    fig6, axes6 = plt.subplots(1, 3, figsize=(11, 3.4), dpi=160, facecolor=SURFACE)
    curves = {}
    for ax, ax6, q in zip(axes, axes6[1:], ("q4_k", "q2mix")):
        style(ax)
        style(ax6)
        for f, j in (("2", 2), ("inf", 1)):
            for c, ls, lw in (("Sg", "-", 2), ("Sx", ":", 1.4), ("L", "--", 1.6)):
                es = [e for e in edges if e >= run(c, q, "1", 2).first] if c == "L" else edges
                mids, m, lo_, hi_, rel, rlo, rhi = [], [], [], [], [], [], []
                for a, b in zip(es[:-1], es[1:]):
                    d, base = band(c, q, f, j, a, b)
                    bs = d[idx].mean(1)
                    rb = bs / base[idx].mean(1)
                    mids.append((a + b) / 2)
                    m.append(d.mean())
                    lo_.append(np.quantile(bs, 0.025))
                    hi_.append(np.quantile(bs, 0.975))
                    rel.append(d.mean() / base.mean())
                    rlo.append(np.quantile(rb, 0.025))
                    rhi.append(np.quantile(rb, 0.975))
                curves[f"{c}:{q}:{f}:{j}"] = {"mid": mids, "increment": m, "ci": [lo_, hi_], "relative": rel}
                if c != "Sx":
                    ax.fill_between(mids, lo_, hi_, color=RCOL[f], alpha=0.14, lw=0)
                ax.plot(mids, m, color=RCOL[f], ls=ls, lw=lw, marker="o" if c == "Sg" else None, ms=3)
                if c == "Sg":
                    ax6.fill_between(mids, rlo, rhi, color=RCOL[f], alpha=0.18, lw=0)
                    ax6.plot(mids, rel, color=RCOL[f], lw=2, marker="o", ms=3, label=RLAB[f])
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(1024, color=GRID, lw=1.2, zorder=0)
        ax.set_title(ARM[q], fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("position in the window (tokens)", fontsize=8.5, color=INK)
        ax6.set_title(f"{ARM[q].split(',')[0]}: increment ÷ original routing's KLD", fontsize=9, color=INK, loc="left")
        ax6.set_xlabel("position in the window (tokens)", fontsize=8.5, color=INK)
        ax6.axhline(0, color=MUTED, lw=0.8)
    axes[0].set_ylabel("KLD increment over original routing\n(same rows, 128-token bins)", fontsize=8.5, color=INK)
    from matplotlib.lines import Line2D
    handles = ([Line2D([], [], color=RCOL[f], lw=2, label=RLAB[f]) for f in ("2", "inf")]
               + [Line2D([], [], color=INK, ls=ls, lw=lw, label=lab) for ls, lw, lab in
                  (("-", 2, "S-g: 64-token prompt, one cache, panels grouped"),
                   (":", 1.4, "S-x: as S-g, panels interleaved"), ("--", 1.6, "L: 1024-token prompt, cold cache"))])
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7.5, frameon=False)
    fig.text(0.01, 0.01, "Qwen3.8, 85 held-out windows (wikitext, c4, code, spine), budget 0.2202, decaying LFU "
             "(halve /128). Bands: 95% bootstrap, windows resampled within panel (S-g and L).", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.savefig(FIG / "a5_increment_long_decode.png", facecolor=SURFACE)
    plt.close(fig)
    # Figure A6, panel 1: original routing's KLD by position, indexed to its 1024-2046 level (both arms)
    ax = axes6[0]
    style(ax)
    base_curves = {}
    for q, col, lab in (("q4_k", INK, "Q4_K"), ("q2mix", MUTED, "Q2 mix")):
        o = run("Sg", q, "1", 2)
        ref = o.kld_rows(1024, 2047)
        ref = (ref[0] / ref[1]).mean()
        mids, v = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            n, d = o.kld_rows(a, b)
            mids.append((a + b) / 2)
            v.append((n / d).mean() / ref)
        base_curves[q] = {"mid": mids, "indexed": v, "level_1024_2046": float(ref)}
        ax.plot(mids, v, color=col, lw=2, marker="o", ms=3, label=lab)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.set_title("original routing's KLD, ÷ its 1024–2046 level", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("position in the window (tokens)", fontsize=8.5, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig6.legend(handles=[Line2D([], [], color=RCOL[f], lw=2, marker="o", ms=3, label=RLAB[f]) for f in ("2", "inf")],
                loc="upper center", ncol=2, fontsize=7.5, frameon=False)
    fig6.text(0.01, 0.01, "S-g. Bands: 95% bootstrap, windows resampled within panel.", fontsize=7, color=MUTED)
    fig6.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig6.savefig(FIG / "a6_relative_increment.png", facecolor=SURFACE)
    plt.close(fig6)
    S["curves"], S["base_curves"] = curves, base_curves

    # Table A6: length over the 1,983-token decode in S-g
    length = {}
    for q, f, j in CFG:
        e, eb = band("Sg", q, f, j, 192, 1024)
        l_, lb = band("Sg", q, f, j, 1024, 2047)
        w0, _ = band("Sg", q, f, j, 64, 192)
        le = l_ - e
        leb = le[idx].mean(1)
        rel_e, rel_l = e.mean() / eb.mean(), l_.mean() / lb.mean()
        relb = l_[idx].mean(1) / lb[idx].mean(1) - e[idx].mean(1) / eb[idx].mean(1)
        bins_ = [(a, a + 64) for a in range(192, 2047, 64)]
        x = np.array([(a + min(b, 2047)) / 2 for a, b in bins_])
        X = x - x.mean()
        D = np.stack([band("Sg", q, f, j, a, min(b, 2047))[0] for a, b in bins_], axis=1)  # windows x bins
        slopes = (D * X).sum(1) / (X ** 2).sum() * 1000
        sb = slopes[idx].mean(1)
        length[f"{q}:{f}:{j}"] = {
            "inc_64_191": float(w0.mean()), "inc_192_1023": float(e.mean()), "inc_1024_2046": float(l_.mean()),
            "late_minus_early": float(le.mean()), "late_minus_early_ci": ci(leb),
            "late_minus_early_relative_ci": [x_ / e.mean() for x_ in ci(leb)], "p_late_minus_early": pval(leb),
            "slope_per_1000": float(slopes.mean()), "slope_ci": ci(sb), "p_slope": pval(sb),
            "rel_192_1023": float(rel_e), "rel_1024_2046": float(rel_l), "rel_late_minus_early": float(rel_l - rel_e),
            "rel_ci": ci(relb), "base_192_1023": float(eb.mean()), "base_1024_2046": float(lb.mean())}
    tests = sorted(((k, t_) for k in length for t_ in ("p_slope", "p_late_minus_early")), key=lambda kt: length[kt[0]][kt[1]])
    run_ = 0.0
    for i, (k, t_) in enumerate(tests):
        run_ = max(run_, min(1.0, length[k][t_] * (len(tests) - i)))
        length[k][t_.replace("p_", "p_holm_")] = float(run_)
    S["length_sg"], S["length_holm_family"] = length, len(tests)

    # Table A7: S-g minus L by band
    gap = {}
    for q, f, j in CFG:
        bands_ = []
        for a, b in ((1024, 1152), (1152, 1536), (1536, 2047)):
            d = band("Sg", q, f, j, a, b)[0] - band("L", q, f, j, a, b)[0]
            bands_.append({"band": [a, b - 1], "diff": float(d.mean()), "ci": ci(d[idx].mean(1))})
        gap[f"{q}:{f}:{j}"] = {"l_increment": float(band("L", q, f, j, 1024, 2047)[0].mean()), "bands": bands_}
    S["prompt_gap"] = gap

    # Table A8: coupling of the cache under original routing (identical per-position loads from p on)
    coup, coup_ps = {}, {}
    for q in ("q4_k", "q2mix"):
        for a, b in (("L", "Sg"), ("Sg", "Sx"), ("L", "Sx")):
            ra, rb = run(a, q, "1", 2), run(b, q, "1", 2)
            p0 = max(ra.first, rb.first)
            la = ra.loads[:, p0 - ra.first:2047 - ra.first]
            lb = rb.loads[:, p0 - rb.first:2047 - rb.first]
            diff = la != lb
            ps = [p0 if not r.any() else p0 + int(np.flatnonzero(r)[-1]) + 1 for r in diff]
            coup_ps[(q, a, b)] = np.array(ps)
            coup[f"{q}:{a} vs {b}"] = {"from": p0, "windows": len(ps), "identical_from_start": int(sum(p == p0 for p in ps)),
                                       "median_p": float(np.median(ps)), "max_p": int(max(ps))}
        for f, j in (("2", 2), ("inf", 1)):
            ra, rb = run("L", q, f, j), run("Sg", q, f, j)
            diff = ra.loads[:, :1023] != rb.loads[:, 1024 - rb.first:2047 - rb.first]
            coup[f"{q}:{f}:{j}:L vs Sg (biased)"] = {"windows_identical_at_end": int((~diff[:, -64:]).all(1).sum()),
                                                      "share_positions_identical": float((~diff).mean())}
    S["coupling"] = {k: v for k, v in coup.items() if "biased" not in k}
    S["coupling_biased"] = {k: v for k, v in coup.items() if "biased" in k}

    # Figure A7: turnover over the long decode (L), and caches merging across conditions under original routing
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), dpi=160, facecolor=SURFACE)
    turn = {}
    for col_, q in enumerate(("q2mix", "q4_k")):
        ax = axes[0, col_]
        style(ax)
        for c_, (f, j, lab) in zip(COL, ROUTING):
            r = run("L", q, f, j)
            ret = r.retained[:, :1023]
            m = ret.mean(0)
            bs = ret[idx].mean(1)
            t = np.arange(1023)
            ax.fill_between(t, np.quantile(bs, 0.025, axis=0), np.quantile(bs, 0.975, axis=0), color=c_, alpha=0.18, lw=0)
            ax.plot(t, m, color=c_, lw=2, label=lab)
            turn[f"L:{q}:{f}:{j}"] = {str(p): float(m[p]) for p in (127, 255, 510, 1022)}
        ax.set_ylim(0, 1.02)
        ax.set_title(ARM[q] + ": L", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("decode position (tokens after the 1024-token prompt)", fontsize=8.5, color=INK)
        for c, ls in (("Sg", "-"), ("Sx", ":"), ("L", "--")):
            r = run(c, q, "1", 2)
            es = [e for e in edges if e >= r.first]
            turn[f"loads:{c}:{q}"] = {"mid": [(a + b) / 2 for a, b in zip(es[:-1], es[1:])],
                                      "loads_per_token_layer": [float(r.loads[:, a - r.first:b - r.first].mean())
                                                                for a, b in zip(es[:-1], es[1:])]}
        ax = axes[1, col_]
        style(ax)
        grid_ = np.arange(64, 2048)
        for (a, b), ls, lab in ((("Sg", "Sx"), "-", "S-g vs S-x"),
                                (("L", "Sg"), "--", "L vs S-g")):
            ps = coup_ps[(q, a, b)]
            g = grid_[grid_ >= max(run(a, q, "1", 2).first, run(b, q, "1", 2).first)]
            ax.plot(g, [(ps <= x_).mean() for x_ in g], color=COL[0], ls=ls, lw=2, label=lab)
        if q == "q4_k":
            n_ = int((coup_ps[(q, "L", "Sg")] == 1024).sum())
            ax.annotate(f"L vs S-g: identical in {n_} of {len(coup_ps[(q, 'L', 'Sg')])} windows from 1024 on\n(the dashed line lies under the solid one)",
                        (500, 0.62), fontsize=7, color=INK, ha="left")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, 2100)
        ax.set_title(ARM[q] + ": caches merging, original routing", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("position in the window (tokens)", fontsize=8.5, color=INK)
    axes[0, 0].set_ylabel("share of the decode-start cache\nstill resident", fontsize=8.5, color=INK)
    axes[1, 0].set_ylabel("share of windows with identical\nloads at every later position", fontsize=8.5, color=INK)
    axes[0, 1].legend(fontsize=7.5, frameon=False, loc="upper right")
    axes[1, 0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.text(0.01, 0.01, "Decaying LFU (halve /128). Top row bands: 95% bootstrap, windows resampled within panel.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "a7_turnover_long_decode.png", facecolor=SURFACE)
    plt.close(fig)
    S["turnover"] = turn

    # Table A9: tool windows (descriptive)
    tool = {}
    for c in ("toolL", "toolS"):
        t = {}
        for q, f, j in [("q2mix", "1", 2), ("q2mix", "2", 2), ("q2mix", "inf", 1)] + [("q4_k", f_, j_) for f_, j_ in Q4_POL]:
            r = run(c, q, f, j)
            kn, kd = r.kld_rows(2048, 4095)
            bn, bd = r.bytes_rows(2048, 4095)
            t[f"{q}:{f}:{j}"] = {"kld": float(kn.sum() / kd.sum()), "mib": float(bn.sum() / bd.sum() / 2**20)}
        pts = sorted(((v["mib"], v["kld"]) for k, v in t.items() if k.startswith("q4_k")))
        front, best = [], np.inf
        for x, y in pts:
            if y < best:
                front.append((x, y))
                best = y
        x2 = t["q2mix:1:2"]["mib"]
        kp = interp_loglog([p[0] for p in front], [p[1] for p in front], x2)
        t["ratio"] = None if kp is None else float(kp / t["q2mix:1:2"]["kld"])
        t["ratio_note"] = None if kp is not None else ("unreachable" if x2 < front[0][0] else "above Q4_K's traffic")
        t["q4_frontier"] = front
        tool[c] = t
    S["tool"] = tool
    data["stress"] = S


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    idx = boot_idx(64)
    data = {"windows": 64, "decode_positions": 511, "budget": 0.2202, "bootstrap": {"resamples": B, "seed": SEED}}

    # ---------------------------------------------------------------- 1. turnover under the study's LFU (halve /128)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=160, sharey=True, facecolor=SURFACE)
    turn = {}
    for ax, (q, cap, title) in zip(axes, ARMS):
        style(ax)
        for c, (f, j, lab) in zip(COL, ROUTING):
            r = rid(q, f, j, "lfu")
            if not have(r):
                continue
            z = np.load(TAG / r / "turnover.npz")
            ret = z["retained"][:, :511]  # windows x decode position
            m = ret.mean(0)
            bs = ret[idx].mean(1)
            lo, hi = np.quantile(bs, 0.025, axis=0), np.quantile(bs, 0.975, axis=0)
            t = np.arange(511)
            ax.fill_between(t, lo, hi, color=c, alpha=0.18, lw=0)
            ax.plot(t, m, color=c, lw=2, label=lab)
            loads = z["loads"][:, :511]
            cum = loads.sum(1).mean()  # experts loaded per layer over the decode
            replaced = (1 - m[-1]) * cap
            turn[f"{q}:{f}:{j}"] = {"retained": {str(p): float(m[p]) for p in (15, 63, 127, 255, 510)},
                                     "retained_ci_510": [float(lo[-1]), float(hi[-1])],
                                     "loads_per_layer_over_decode": float(cum),
                                     "slots_replaced_at_510": float(replaced),
                                     "reloads_per_replaced_slot": float(cum / replaced) if replaced > 0 else None}
            ax.annotate(lab.replace("Cache-Prior ", ""), (510, m[-1]), xytext=(-4, 4),
                        textcoords="offset points", ha="right", fontsize=7.5, color=INK)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("decode position (tokens after the 512-token prompt)", fontsize=8.5, color=INK)
    axes[0].set_ylabel("share of the decode-start cache\nstill resident", fontsize=8.5, color=INK)
    axes[0].set_ylim(0, 1.02)
    axes[1].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.text(0.01, 0.01, "Qwen3.8, 64 wikitext windows, decaying LFU (halved every 128 touches per layer). "
             "Bands: 95% window bootstrap.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "a1_cache_retention.png", facecolor=SURFACE)
    plt.close(fig)
    data["turnover_lfu128"] = turn

    # ---------------------------------------------------------------- 2. eviction policy sweep
    sweep = {}
    for q, cap, _ in ARMS:
        for f, j, _ in ROUTING:
            for pol, plab in EVICTION:
                r = rid(q, f, j, pol)
                if have(r):
                    sweep[f"{q}:{f}:{j}:{pol}"] = run_numbers(r)
    # bias increment against original routing under the same eviction policy (paired window bootstrap)
    for key, v in sweep.items():
        q, f, j, pol = key.split(":")
        o = sweep.get(f"{q}:1:2:{pol}")
        if o and f != "1":
            d = np.array(v["window_kld"]) - np.array(o["window_kld"])  # equal rows (511) per window
            v["dkld"] = v["kld"] - o["kld"]
            v["dkld_ci"] = ci(d[idx].mean(1))
            v["traffic_reduction"] = o["mib_per_token"] / v["mib_per_token"] if v["mib_per_token"] > 0 else None
    # each policy against the study's LFU (halve /128), same routing rule: paired KLD difference, traffic ratio
    for key, v in sweep.items():
        q, f, j, pol = key.split(":")
        ref = sweep.get(f"{q}:{f}:{j}:lfu")
        if ref and pol != "lfu":
            d = np.array(v["window_kld"]) - np.array(ref["window_kld"])
            v["vs_lfu128"] = {"kld_diff": float(d.mean()), "kld_diff_ci": ci(d[idx].mean(1)),
                              "traffic_ratio": v["mib_per_token"] / ref["mib_per_token"],
                              "changed_ratio": (v["changed_per_token_layer"] / ref["changed_per_token_layer"]
                                                if ref["changed_per_token_layer"] > 0 else None)}
    data["eviction"] = {k: {kk: vv for kk, vv in v.items() if kk != "window_kld"} for k, v in sweep.items()}
    # the thesis ratio under each eviction policy (not declared in advance): Q4_K's frontier through its original, 2:2
    # and x-inf/1 points under that policy, log-log interpolated at Q2's original-routing traffic under the same policy
    # (analyze.py's method on a 3-point frontier; the same paired window resamples)
    from analyze import front_of, interp
    thesis = {}
    for pol, _ in EVICTION:
        q2 = sweep[f"q2mix:1:2:{pol}"]
        fr = front_of([{"id": f"q4_k:{f}:{j}:{pol}", **{k: sweep[f"q4_k:{f}:{j}:{pol}"][k] for k in ("mib_per_token", "kld")}}
                       for f, j, _ in ROUTING])
        kb = interp(fr, q2["mib_per_token"], "mib_per_token", "kld",
                    [np.array(sweep[p["id"]]["window_kld"])[idx].mean(1) for p in fr])
        kp = interp(fr, q2["mib_per_token"], "mib_per_token", "kld", [p["kld"] for p in fr])
        thesis[pol] = {"q2_mib_per_token": q2["mib_per_token"], "q2_kld": q2["kld"], "frontier": [p["id"] for p in fr],
                       "ratio": None if kp is None else float(kp / q2["kld"]),
                       "ratio_ci": None if kb is None else ci(kb / np.array(q2["window_kld"])[idx].mean(1))}
    data["thesis_ratio_by_policy"] = thesis
    # policies whose instrument counters coincide exactly (same eviction decisions on every window)
    same = []
    for q, _, _ in ARMS:
        for f, j, _ in ROUTING:
            st = {pol: json.loads((TAG / rid(q, f, j, pol) / "stats.json").read_text())["layers"] for pol, _ in EVICTION}
            for a in range(len(EVICTION)):
                for b in range(a + 1, len(EVICTION)):
                    pa, pb = EVICTION[a][0], EVICTION[b][0]
                    if all(x["decode"] == y["decode"] and x["prefill"] == y["prefill"] for x, y in zip(st[pa], st[pb])):
                        same.append(f"{q}:{f}:{j}: {pa} == {pb}")
    data["identical_counters"] = same

    # ---------------------------------------------------------------- 2. retention by eviction policy
    fig, axes = plt.subplots(len(ARMS), len(ROUTING), figsize=(11, 5.8), dpi=160, sharex=True, sharey=True,
                             facecolor=SURFACE)
    t = np.arange(511)
    for ai, (q, cap, title) in enumerate(ARMS):
        for ri, (f, j, lab) in enumerate(ROUTING):
            ax = axes[ai, ri]
            style(ax)
            for pol, plab in EVICTION[1:]:
                ax.plot(t, np.load(TAG / rid(q, f, j, pol) / "turnover.npz")["retained"][:, :511].mean(0),
                        color=RAMP[pol], lw=2, label=plab)
            ax.plot(t, np.load(TAG / rid(q, f, j, "lru") / "turnover.npz")["retained"][:, :511].mean(0),
                    color=INK, lw=1.2, ls=(0, (3, 2)), label="LRU")
            if ai == 0:
                ax.set_title(lab, fontsize=9, color=INK, loc="left")
            if ri == 0:
                ax.set_ylabel(f"{title}\nshare of decode-start cache resident", fontsize=8, color=INK)
            if ai == len(ARMS) - 1:
                ax.set_xlabel("decode position", fontsize=8.5, color=INK)
    axes[0, 0].set_ylim(0, 1.02)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.01, "Same windows; only the eviction policy changes. Lighter blue = shorter LFU memory. "
             "LRU (dashed) coincides with LFU halve /32 in every panel.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG / "a2_retention_by_policy.png", facecolor=SURFACE)
    plt.close(fig)

    # ---------------------------------------------------------------- 3. eviction policy summary
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    metrics = [("mib_per_token", "decode traffic, MiB/token (log)", True),
               ("changed_per_token_layer", "substituted routes per token-layer", False),
               ("retained_end", "decode-start cache resident at 510", False),
               ("dkld", "KLD increment over original routing", False)]
    fig, axes = plt.subplots(len(ARMS), len(metrics), figsize=(12, 5.8), dpi=160, facecolor=SURFACE)
    x = np.arange(len(EVICTION))
    for ai, (q, cap, title) in enumerate(ARMS):
        for mi, (m, mlab, logy) in enumerate(metrics):
            ax = axes[ai, mi]
            style(ax)
            ax.axvspan(1.6, 2.4, color=GRID, alpha=0.6, lw=0)  # the study's policy
            for c, (f, j, lab) in zip(COL, ROUTING):
                if m == "dkld" and f == "1":
                    continue
                ys = [sweep.get(f"{q}:{f}:{j}:{pol}", {}).get(m, np.nan) for pol, _ in EVICTION]
                ax.plot(x, ys, color=c, lw=1.5, marker="o", ms=5, mec=SURFACE, mew=1, label=lab)
                if m == "dkld":
                    for xi, (pol, _) in enumerate(EVICTION):
                        v = sweep.get(f"{q}:{f}:{j}:{pol}")
                        if v and "dkld_ci" in v:
                            ax.plot([xi, xi], v["dkld_ci"], color=c, lw=1)
            if logy:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(x, [e[1].replace("LFU, ", "") for e in EVICTION], rotation=35, ha="right", fontsize=7)
            if ai == 0:
                ax.set_title(mlab, fontsize=8.5, color=INK, loc="left")
            if mi == 0:
                ax.set_ylabel(title, fontsize=8.5, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.01, "Same windows and routing rule; only the eviction policy changes (grey band: the study's "
             "policy). KLD increments: 95% paired window bootstrap.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG / "a3_eviction_policy.png", facecolor=SURFACE)
    plt.close(fig)

    # ---------------------------------------------------------------- 4. bias increment by decode position
    bins = [(lo, lo + 32) for lo in range(0, 511, 32)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=160, facecolor=SURFACE)
    length = {}
    for ax, (q, cap, title) in zip(axes, ARMS):
        style(ax)
        o = rid(q, "1", 2, "lfu")
        if not (TAG / o / "meta.json").exists():
            continue
        base = per_token(o)
        for c, (f, j, lab) in zip(COL[1:], ROUTING[1:]):
            r = rid(q, f, j, "lfu")
            if not (TAG / r / "meta.json").exists():
                continue
            d = per_token(r) - base  # windows x position
            mids, m, lo_, hi_ = [], [], [], []
            for a, b in bins:
                w = d[:, a:min(b, 511)].mean(1)
                bs = w[idx].mean(1)
                mids.append((a + min(b, 511)) / 2)
                m.append(w.mean())
                lo_.append(np.quantile(bs, 0.025))
                hi_.append(np.quantile(bs, 0.975))
            ax.fill_between(mids, lo_, hi_, color=c, alpha=0.18, lw=0)
            ax.plot(mids, m, color=c, lw=2, marker="o", ms=3.5, label=lab)
            # length statistics after the warm-up (positions >= 128): per-window OLS slope, late minus early
            pos = np.arange(128, 511)
            X = pos - pos.mean()
            slopes = (d[:, 128:511] * X).sum(1) / (X ** 2).sum()  # KLD per token
            level = d[:, 128:511].mean()
            sb = slopes[idx].mean(1)
            early = d[:, 128:256].mean()
            late_early = d[:, 256:511].mean(1) - d[:, 128:256].mean(1)
            le_b = late_early[idx].mean(1)
            le_ci = ci(le_b)
            margin = 0.15 * abs(early)  # P6's equivalence margin, applied here to 128-255 vs 256-510
            verdict = ("equivalent" if -margin < le_ci[0] and le_ci[1] < margin else
                       "different" if le_ci[0] > margin or le_ci[1] < -margin else "inconclusive")
            length[f"{q}:{f}:{j}"] = {
                "increment_128_510": float(level), "increment_0_63": float(d[:, :64].mean()),
                "increment_128_255": float(early), "increment_256_510": float(d[:, 256:511].mean()),
                "slope_per_1000_tokens": float(slopes.mean() * 1000), "slope_ci_per_1000": [x_ * 1000 for x_ in ci(sb)],
                "slope_ci_relative_per_1000": [x_ * 1000 / level for x_ in ci(sb)],
                "p_slope": float(2 * min((sb <= 0).mean(), (sb >= 0).mean())),
                "late_minus_early": float(late_early.mean()), "late_minus_early_ci": le_ci,
                "late_minus_early_relative_ci": [x_ / early for x_ in le_ci],
                "p_late_minus_early": float(2 * min((le_b <= 0).mean(), (le_b >= 0).mean())),
                "equivalence_margin": float(margin), "equivalence_15pct": verdict}
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("decode position (tokens after the 512-token prompt)", fontsize=8.5, color=INK)
    axes[0].set_ylabel("KLD increment over original routing\n(same rows, 32-token bins)", fontsize=8.5, color=INK)
    axes[1].legend(fontsize=7.5, frameon=False)
    fig.text(0.01, 0.01, "Bands: 95% window bootstrap. Decaying LFU (halve /128).", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "a4_increment_by_position.png", facecolor=SURFACE)
    plt.close(fig)
    # Holm adjustment over every length test (slope and late minus early, each configuration)
    tests = sorted(((k, t_) for k in length for t_ in ("p_slope", "p_late_minus_early")),
                   key=lambda kt: length[kt[0]][kt[1]])
    run = 0.0
    for i, (k, t_) in enumerate(tests):
        run = max(run, min(1.0, length[k][t_] * (len(tests) - i)))
        length[k][t_.replace("p_", "p_holm_")] = float(run)
    data["length_lfu128"] = length
    data["length_holm_family"] = len(tests)

    # ---------------------------------------------------------------- 5. Amendment 2 (results/qwen38-stress)
    stress(plt, data)
    (OUT / "appendix-data.json").write_text(json.dumps(data, indent=1, default=float))
    blk = {**tables(data), **stress_tables(data)}
    (OUT / "appendix-tables.md").write_text("<!-- generated by scripts/appendix_figures.py; do not edit by hand -->\n\n"
                                            + "\n\n".join(blk.values()) + "\n")
    print(json.dumps({"turnover": list(turn), "eviction_runs": len(sweep), "identical": same, "length": list(length)},
                     indent=1))


if __name__ == "__main__":
    main()
