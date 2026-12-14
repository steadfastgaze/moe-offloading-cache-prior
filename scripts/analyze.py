#!/usr/bin/env python3
"""Aggregate KLD runs: per-run summary, paired chunk bootstrap, frontier plots.

Usage: analyze.py results/<tag> [--boot 2000] [--also results/<other tag> ...]
Reads runs/*/{meta,kld,stats}.json, writes summary.csv, summary.json and frontier_m<frac>.png.
--also: runs of other result folders are read too and nothing is written there (same windows, same resamples).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# fixed categorical order (validated palette, light mode), assigned by expert bit-width rank
QUANT_ORDER = ["q8_0", "q6_k", "q4_k", "iq3_s", "iq2_s", "q2mix", "iq2_xs", "iq2_xxs", "q2_k", "q3_k"]
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Qwen3.8's 2-bit mix takes IQ2_XS's slot (no model has both): its own slot is a second green beside Q4_K's
COLOR = {"q2mix": "#6250d6"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a66", "#e6e5e1", "#fcfcfb"


def load_run(d: Path) -> dict | None:
    try:
        meta = json.loads((d / "meta.json").read_text())
        kld = json.loads((d / "kld.json").read_text())
    except FileNotFoundError:
        return None
    ch = np.array(kld["chunks"], dtype=np.float64)  # count, sum_kld, sum_nll, sum_nll_base, n_same_top
    r = {"id": d.name, "meta": meta, "chunks": ch}
    tok = Path(meta["env"].get("LLAMA_CPS_KLD_DUMP", "") + ".kld.f32")
    if tok.is_file():
        t = np.fromfile(tok, dtype=np.float32)
        r["kld_p99"], r["kld_p999"] = float(np.quantile(t, 0.99)), float(np.quantile(t, 0.999))
    st = d / "stats.json"
    if st.exists():
        s = json.loads(st.read_text())
        layers = s["layers"]
        dec_tokens = layers[0]["decode"]["tokens"]
        if not s.get("token_counts_consistent") or any(l["decode"]["tokens"] != dec_tokens for l in layers):
            raise SystemExit(f"{d.name}: layers routed different numbers of tokens; counters are not comparable")
        r["decode_tokens"] = dec_tokens
        r["bytes_per_token"] = sum(l["decode"]["bytes"] for l in layers) / dec_tokens
        acc = sum(l["decode"]["accesses"] for l in layers)
        r["miss_rate"] = sum(l["decode"]["misses"] for l in layers) / acc
        r["changed_per_token_layer"] = sum(l["decode"]["changed"] for l in layers) / (dec_tokens * len(layers))
        r["displaced_per_token_layer"] = sum(l["decode"]["displaced"] for l in layers) / (dec_tokens * len(layers))
        r["biased_frac"] = sum(l["decode"]["biased"] for l in layers) / (dec_tokens * len(layers))
        r["resident_bytes"] = sum(l["capacity"] * l["bytes_per_expert"] for l in layers)
        r["capacity"] = layers[0]["capacity"]
        r["n_expert"] = layers[0]["n_expert"]
    return r


def ratio_stats(ch: np.ndarray, idx: np.ndarray) -> dict:
    """Ratio estimators over resampled chunk indices idx [B, n]."""
    cnt = ch[:, 0][idx].sum(axis=1)
    return {
        "kld": ch[:, 1][idx].sum(axis=1) / cnt,
        "dnll": (ch[:, 2][idx].sum(axis=1) - ch[:, 3][idx].sum(axis=1)) / cnt,
        "same_top": ch[:, 4][idx].sum(axis=1) / cnt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag_dir")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--also", nargs="*", default=[])
    a = ap.parse_args()
    base = Path(a.tag_dir)
    runs = [r for b in [base] + [Path(x) for x in a.also] if (b / "runs").is_dir()
            for d in sorted((b / "runs").iterdir()) if d.is_dir() and (r := load_run(d))]
    if not runs:
        raise SystemExit("no runs")
    assert len({r["id"] for r in runs}) == len(runs), "the same run id in two folders"
    n_chunks = len(runs[0]["chunks"])
    for r in runs:
        assert len(r["chunks"]) == n_chunks, f"{r['id']}: chunk count differs"
    rng = np.random.default_rng(20261106)
    idx = rng.integers(0, n_chunks, size=(a.boot, n_chunks))
    full = np.arange(n_chunks)[None, :]

    rows = []
    for r in runs:
        point = {k: float(v[0]) for k, v in ratio_stats(r["chunks"], full).items()}
        boot = ratio_stats(r["chunks"], idx)
        m = r["meta"]
        row = {
            "id": r["id"], "model": m["model"], "quant": m["quant"], "frac": m.get("frac"), "factor": m["factor"], "protect": m["protect"],
            "policy": m["policy"], "capacity": r.get("capacity"),
            "kld": point["kld"], "kld_lo": float(np.quantile(boot["kld"], 0.025)), "kld_hi": float(np.quantile(boot["kld"], 0.975)),
            "kld_p99": r.get("kld_p99", float("nan")), "kld_p999": r.get("kld_p999", float("nan")),
            "dnll": point["dnll"], "ppl_ratio": float(np.exp(point["dnll"])), "same_top": point["same_top"],
            "mib_per_token": r.get("bytes_per_token", float("nan")) / 2**20,
            "miss_rate": r.get("miss_rate", float("nan")),
            "changed_per_token_layer": r.get("changed_per_token_layer", float("nan")),
            "displaced_per_token_layer": r.get("displaced_per_token_layer", float("nan")),
            "biased_frac": r.get("biased_frac", float("nan")),
            "resident_mib": r.get("resident_bytes", float("nan")) / 2**20,
            "seconds": m.get("seconds"),
        }
        rows.append(row)
        r["boot_kld"] = boot["kld"]

    # paired differences against the original-routing run of the same quant and budget
    by_key = {(r["meta"]["quant"], r["meta"].get("frac"), r["meta"]["factor"], r["meta"]["protect"]): r for r in runs}
    for row, r in zip(rows, runs):
        ref = by_key.get((row["quant"], row["frac"], "1", 2))
        if ref is not None and ref is not r:
            d = r["boot_kld"] - ref["boot_kld"]
            row["dkld_vs_original"] = row["kld"] - [x for x in rows if x["id"] == ref["id"]][0]["kld"]
            row["dkld_lo"], row["dkld_hi"] = float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))

    rows.sort(key=lambda x: (x["frac"] or 0, QUANT_ORDER.index(x["quant"]) if x["quant"] in QUANT_ORDER else 99, x["mib_per_token"]))
    keys = list(rows[0].keys()) + ["dkld_vs_original", "dkld_lo", "dkld_hi"]
    keys = list(dict.fromkeys(keys))
    with open(base / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    (base / "summary.json").write_text(json.dumps({"n_chunks": n_chunks, "boot": a.boot, "rows": rows}, indent=1))
    plot(base, rows)
    pareto(base, rows)
    matched(base, rows, {r["id"]: r["boot_kld"] for r in runs})
    print(f"{len(rows)} runs, {n_chunks} chunks -> {base / 'summary.csv'}")


BPW_ORDER = ["q8_0", "q6_k", "q5_k", "q4_k", "iq4_xs", "q3_k", "iq3_s", "iq3_xxs", "q2_k", "iq2_s", "q2mix", "iq2_xs", "iq2_xxs"]


def front_of(points):
    """Lower-left frontier (traffic ascending, KLD descending) of one quant's points."""
    pts = sorted(points, key=lambda r: r["mib_per_token"])
    out = []
    for r in pts:
        if not out or r["kld"] < out[-1]["kld"]:
            out.append(r)
    return out


def interp(front, x, xkey, ykey, kld_vals):
    """Log-log interpolation of y at x along the frontier; kld_vals: per-point arrays of bootstrap KLDs (or scalars)."""
    xs = np.array([f[xkey] for f in front], dtype=float)
    if x < xs.min() or x > xs.max():
        return None
    i = int(np.searchsorted(xs, x))
    if i < len(xs) and xs[i] == x:
        return kld_vals[i]
    i = max(1, min(i, len(xs) - 1))
    x0, x1 = np.log(xs[i - 1]), np.log(xs[i])
    w = (np.log(x) - x0) / (x1 - x0)
    return np.exp((1 - w) * np.log(kld_vals[i - 1]) + w * np.log(kld_vals[i]))


def matched(base: Path, rows: list[dict], boots: dict):
    """For each budget and each (higher-bpw H, lower-bpw L) pair, compare H's frontier (any policy) with L's original
    routing point: KLD ratio at L's traffic, and traffic ratio at L's KLD. Ratios < 1 favour H."""
    lines = ["# Matched comparisons per budget", "",
             "H = higher-bit experts on their best Cache-Prior frontier, L = lower-bit experts with original routing,",
             "same resident bytes. Log-log interpolation along H's frontier; 95% CIs from the paired chunk bootstrap.",
             "KLD ratio < 1: at L's traffic, H + bias diverges less. Traffic ratio < 1: H + bias reaches L's KLD with less traffic.",
             "'unreachable' means L's traffic is below anything H reaches even with hard preference.", "",
             "| Budget | H | L | L original: MiB/token, KLD | KLD ratio at L's traffic [CI] | Traffic ratio at L's KLD |",
             "|---|---|---|---|---|---|"]
    for frac in sorted({r["frac"] for r in rows if r["frac"] is not None}):
        sel = [r for r in rows if r["frac"] == frac]
        quants = sorted({r["quant"] for r in sel}, key=lambda q: BPW_ORDER.index(q))
        for hi, H in enumerate(quants):
            for L in quants[hi + 1:]:
                lo = [r for r in sel if r["quant"] == L and r["factor"] == "1"]
                if not lo:
                    continue
                lo = lo[0]
                fh = front_of([r for r in sel if r["quant"] == H])
                kb = interp(fh, lo["mib_per_token"], "mib_per_token", "kld", [boots[f["id"]] for f in fh])
                if kb is None:
                    kr = "unreachable"
                else:
                    ratio = kb / boots[lo["id"]]
                    kp = interp(fh, lo["mib_per_token"], "mib_per_token", "kld", [f["kld"] for f in fh]) / lo["kld"]
                    kr = f"{kp:.2f} [{np.quantile(ratio, 0.025):.2f}, {np.quantile(ratio, 0.975):.2f}]"
                # traffic H needs to reach L's KLD (frontier is monotone: KLD falls as traffic rises)
                fk = sorted(fh, key=lambda r: r["kld"])
                ks = np.array([f["kld"] for f in fk])
                if lo["kld"] < ks.min():
                    tr = "never (H's best KLD is higher)"
                elif lo["kld"] > ks.max():
                    tr = f"< {fk[-1]['mib_per_token'] / lo['mib_per_token']:.2f}"
                else:
                    t = interp(fk, lo["kld"], "kld", "mib_per_token", [f["mib_per_token"] for f in fk])
                    tr = f"{t / lo['mib_per_token']:.2f}"
                lines.append(f"| {frac:g} | {H.upper()} | {L.upper()} | {lo['mib_per_token']:.1f}, {lo['kld']:.4f} | {kr} | {tr} |")
    (base / "matched.md").write_text("\n".join(lines) + "\n")


def pareto(base: Path, rows: list[dict]):
    """Per budget: configurations not dominated in (decode traffic, mean KLD), as a markdown table."""
    lines = ["# Pareto sets per budget", "",
             "A configuration is listed if no other configuration at the same budget has both lower KLD and",
             "lower or equal traffic. Pilot result; CIs are 95% chunk-bootstrap intervals.", ""]
    for frac in sorted({r["frac"] for r in rows if r["frac"] is not None}):
        sel = [r for r in rows if r["frac"] == frac]
        front = [r for r in sel if not any(o["kld"] < r["kld"] and o["mib_per_token"] <= r["mib_per_token"] for o in sel if o is not r)]
        front.sort(key=lambda r: r["mib_per_token"])
        lines += [f"## Budget {frac:g} × all Q4_K expert bytes", "",
                  "| Quant | Slots | Policy | MiB/token | Miss rate | Mean KLD [95% CI] | Same top-1 | PPL ratio |",
                  "|---|---:|---|---:|---:|---|---:|---:|"]
        for r in front:
            pol = "original" if r["factor"] == "1" else f"×{r['factor']}, protect {r['protect']}"
            lines.append(f"| {r['quant'].upper()} | {r['capacity']} | {pol} | {r['mib_per_token']:.1f} | {r['miss_rate']:.3f} | "
                         f"{r['kld']:.4f} [{r['kld_lo']:.4f}, {r['kld_hi']:.4f}] | {r['same_top']:.4f} | {r['ppl_ratio']:.4f} |")
        lines.append("")
    (base / "pareto.md").write_text("\n".join(lines))


def plot(base: Path, rows: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    markers = {("1", 2): "o", ("1.5", 2): "v", ("2", 2): "s", ("4", 2): "D", ("2", 1): "^", ("4", 1): "P", ("inf", 1): "X"}
    for frac in sorted({r["frac"] for r in rows if r["frac"] is not None}):
        sel = [r for r in rows if r["frac"] == frac]
        fig, ax = plt.subplots(figsize=(8.5, 5.6), dpi=150, facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        quants = [q for q in QUANT_ORDER if any(r["quant"] == q for r in sel)]
        for qi, q in enumerate(quants):
            color = COLOR.get(q, PALETTE[QUANT_ORDER.index(q) % len(PALETTE)])
            pts = sorted([r for r in sel if r["quant"] == q], key=lambda r: r["mib_per_token"])
            xs = [r["mib_per_token"] for r in pts]
            ys = [r["kld"] for r in pts]
            ax.plot(xs, ys, color=color, lw=2, alpha=0.9, zorder=2)
            for r in pts:
                mk = markers.get((r["factor"], r["protect"]), "o")
                ax.errorbar(r["mib_per_token"], r["kld"], yerr=[[r["kld"] - r["kld_lo"]], [r["kld_hi"] - r["kld"]]],
                            fmt=mk, ms=8 if r["factor"] == "1" else 6.5, color=color, mec=SURFACE, mew=1.5,
                            ecolor=color, elinewidth=1, capsize=0, zorder=3)
            orig = [r for r in pts if r["factor"] == "1"]
            lab = orig[0] if orig else pts[-1]
            ax.annotate(f"{q.upper()}  ({lab['capacity']} slots)", (lab["mib_per_token"], lab["kld"]), xytext=(6, 4),
                        textcoords="offset points", fontsize=8.5, color=INK)
            # exact routing with clairvoyant (Belady) eviction: the best that caching alone can do at these slots
            off = base / "offline" / f"traffic_{q}.json"
            if orig and off.exists():
                o = orig[0]
                bel = [x for x in json.loads(off.read_text())["results"]
                       if x["policy"] == "belady" and x["capacity"] == o["capacity"]]
                if bel:
                    ax.plot([bel[0]["mib_per_token"], o["mib_per_token"]], [o["kld"], o["kld"]], ls=":", lw=1.2,
                            color=color, zorder=1)
                    ax.plot(bel[0]["mib_per_token"], o["kld"], marker="o", ms=8, mfc=SURFACE, mec=color, mew=2, ls="",
                            zorder=3)
        ax.set_yscale("log")
        ax.set_xlabel("SSD traffic per decoded token (MiB, decaying-LFU virtual cache)", color=INK)
        ax.set_ylabel("Mean KLD vs BF16 (log scale)", color=INK)
        name = {"olmoe": "OLMoE-1B-7B-0125", "qwen36": "Qwen3.6-35B-A3B"}.get(sel[0]["model"], sel[0]["model"])
        ax.set_title(f"Pilot · {name} · expert budget = {frac:g} × all Q4_K experts", color=INK, fontsize=11, loc="left")
        ax.grid(True, color=GRID, lw=0.8, which="both")
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=MUTED)
        handles = [plt.Line2D([], [], marker=m, ls="", color=MUTED, ms=7,
                              label=("original routing" if f == "1" else f"Cache-Prior ×{f}, protect {j}"))
                   for (f, j), m in markers.items() if any((r["factor"], r["protect"]) == (f, j) for r in sel)]
        if (base / "offline").exists():
            handles.append(plt.Line2D([], [], marker="o", ls="", ms=7, mfc=SURFACE, mec=MUTED, mew=2,
                                      label="original routing, Belady eviction (oracle)"))
        ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper right", title="policy (marker)", title_fontsize=8)
        fig.text(0.01, 0.01, "Error bars: 95% chunk bootstrap. Colour = expert quantisation (direct labels). Pilot result.",
                 fontsize=7.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(base / f"frontier_m{frac:g}.png", facecolor=SURFACE)
        plt.close(fig)


if __name__ == "__main__":
    main()
