#!/usr/bin/env python3
"""Tables of the on-policy KLD pilot.

Reads results/qwen38-onpolicy/<task>/<run>/questions.json and writes results/qwen38-onpolicy/pilot.{json,md}.
Per task, never pooled. A mean is a sum of KLD over a sum of decode rows; every interval is a 95% percentile
bootstrap over questions (2,000 resamples, seed 20261110, the same resampled questions for every configuration).
The pilot states no order of the configurations.

Usage: onpolicy_analyze.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
import onpolicy_windows as ow  # noqa: E402

RES = cps.ROOT / "results" / "qwen38-onpolicy"
ROOTS = [RES]  # directories whose questions are pooled; onpolicy_confirm.py puts the adopted parts here
SEED = 20261110
B = 2000
BUCKETS = ["1-64", "65-128", "129-256", "257-512", "513+"]
WIKI = {"q4k_112_4x1": 0.135, "q2_223_orig": 0.301, "q2_223_2x2": 0.307, "q4k_512_orig": 0.038}  # Amendment 1
INTEREST = ("q4k_112_4x1", "q2_223_orig")


def load(task: str, name: str) -> dict | None:
    q = []
    for root in ROOTS:
        p = root / task / name / "questions.json"
        if not p.exists():
            return None
        q += json.loads(p.read_text())["questions"]
    return {"id": [x["id"] for x in q], "eog": np.array([x["stop"] == "eog" for x in q]),
            "rows": np.array([x["decode_rows"] for x in q], dtype=float),
            "kld": np.array([x["kld_sum"] for x in q]), "same": np.array([x["same_top"] for x in q], dtype=float),
            "rest": np.array([x["teacher_rest_sum"] for x in q]),
            "prefill": np.array([x["prefill_row_kld"] for x in q]),
            "b_rows": np.array([x["bucket_rows"] for x in q], dtype=float),
            "b_kld": np.array([x["bucket_kld_sum"] for x in q])}


def ratio(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
    """Point estimate and bootstrap replicates of sum(num) / sum(den) over questions."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(num.sum() / den.sum()), num[idx].sum(axis=1) / den[idx].sum(axis=1)


def ci(point: float, reps: np.ndarray) -> dict:
    reps = reps[np.isfinite(reps)]
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"value": point, "lo": float(lo), "hi": float(hi), "se": float(reps.std(ddof=1))}


def table(runs: dict[str, dict], keep: np.ndarray, idx: np.ndarray) -> dict:
    """Per configuration and per pair, over the questions in keep; idx resamples positions within keep."""
    out = {"questions": int(keep.sum()), "configs": {}, "pairs": {}}
    reps = {}
    for c, r in runs.items():
        k, n = r["kld"][keep], r["rows"][keep]
        point, reps[c] = ratio(k, n, idx)
        out["configs"][c] = {"decode_rows": int(n.sum()), "kld": ci(point, reps[c]),
                             "same_top": ci(*ratio(r["same"][keep], n, idx)),
                             "teacher_rest": float(r["rest"][keep].sum() / n.sum()),
                             "prefill_row_kld": float(r["prefill"][keep].mean()),
                             "by_position": {
                                 b: {"rows": int(r["b_rows"][keep][:, i].sum()),
                                     "questions": int((r["b_rows"][keep][:, i] > 0).sum()),
                                     "kld": ci(*ratio(r["b_kld"][keep][:, i], r["b_rows"][keep][:, i], idx))
                                     if r["b_rows"][keep][:, i].sum() > 0 else None}
                                 for i, b in enumerate(BUCKETS)}}
    for a, b in itertools.combinations(runs, 2):
        out["pairs"][f"{a} - {b}"] = ci(out["configs"][a]["kld"]["value"] - out["configs"][b]["kld"]["value"],
                                        reps[a] - reps[b])
    return out


def analyse(task: str) -> dict | None:
    own = {c: load(task, c) for c in ow.CONFIGS}
    own = {c: r for c, r in own.items() if r is not None}
    if not own:
        return None
    ids = next(iter(own.values()))["id"]
    assert all(r["id"] == ids for r in own.values())
    n = len(ids)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))
    res = {"questions": n, "configs_scored": list(own), "all": table(own, np.ones(n, dtype=bool), idx)}
    if len(own) == len(ow.CONFIGS):
        eog = np.all([r["eog"] for r in own.values()], axis=0)
        m = int(eog.sum())
        res["capped_questions"] = [i for i, e in zip(ids, eog) if not e]
        res["uncapped"] = table(own, eog, np.random.default_rng(SEED).integers(0, m, size=(B, m)))
    other = {c: load(task, f"{c}__on__{ow.CEILING}") for c in ow.CONFIGS if c != ow.CEILING}
    other = {c: r for c, r in other.items() if r is not None and c in own}
    if other and ow.CEILING in own:
        assert all(r["id"] == ids for r in other.values())
        res["ceiling_text"] = {}
        for c, r in other.items():
            p_own, r_own = ratio(own[c]["kld"], own[c]["rows"], idx)
            p_oth, r_oth = ratio(r["kld"], r["rows"], idx)
            res["ceiling_text"][c] = {"decode_rows": int(r["rows"].sum()), "kld_on_ceiling_text": ci(p_oth, r_oth),
                                      "kld_on_own_text": ci(p_own, r_own),
                                      "own_minus_ceiling_text": ci(p_own - p_oth, r_own - r_oth)}
    return res


def f(x: dict | None, d: int = 4) -> str:
    return "n/a" if x is None else f"{x['value']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]"


def sign(x: dict) -> str:
    return f"{x['value']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"


def sections(tasks: dict) -> list[str]:
    """The tables of every task, as lines of markdown."""
    L = []
    for task, r in tasks.items():
        t = r["all"]
        L += [f"## {task} ({r['questions']} questions)", "",
              "KLD per generated token against BF16, each configuration on its own answer. The wikitext column is",
              "Amendment 1's value on reference text, for scale only (different text).", "",
              "| Configuration | Decode rows | KLD on own answer | Same top token | Teacher remainder | Wikitext (Amendment 1) |",
              "|---|---:|---:|---:|---:|---:|"]
        for c, x in t["configs"].items():
            L.append(f"| `{c}` | {x['decode_rows']:,} | {f(x['kld'])} | {f(x['same_top'])} | {x['teacher_rest']:.5f} | "
                     f"{WIKI[c]:.3f} |")
        L += ["", "Differences between configurations (same resampled questions):", "",
              "| Pair | Difference in KLD |", "|---|---:|"]
        key = f"{INTEREST[0]} - {INTEREST[1]}"
        for k, x in sorted(t["pairs"].items(), key=lambda kv: kv[0] != key):
            L.append(f"| `{k}`{' (the pair of interest)' if k == key else ''} | {sign(x)} |")
        L += ["", "By position in the answer (decode rows; a question counts where its answer reaches):", "",
              "| Configuration | " + " | ".join(BUCKETS) + " |", "|---|" + "---:|" * len(BUCKETS)]
        for c, x in t["configs"].items():
            L.append(f"| `{c}` | " + " | ".join(f(x["by_position"][b]["kld"]) for b in BUCKETS) + " |")
        L.append("| Questions reaching it | " + " | ".join(
            "–".join(str(v) for v in sorted({min(x["by_position"][b]["questions"] for x in t["configs"].values()),
                                             max(x["by_position"][b]["questions"] for x in t["configs"].values())}))
            for b in BUCKETS) + " |")
        if "uncapped" in r:
            u = r["uncapped"]
            L += ["", f"Without the {r['questions'] - u['questions']} questions where a configuration hit the token cap "
                      f"({u['questions']} questions):", "",
                  "| Configuration | Decode rows | KLD on own answer |", "|---|---:|---:|"]
            L += [f"| `{c}` | {x['decode_rows']:,} | {f(x['kld'])} |" for c, x in u["configs"].items()]
            if key in u["pairs"]:
                L += ["", f"`{key}`: {sign(u['pairs'][key])}."]
        if "ceiling_text" in r:
            L += ["", "Own answer against the all-resident configuration's answer (same questions, same configuration,",
                  "different text):", "",
                  "| Configuration | KLD on own answer | KLD on the ceiling's answer | Own minus ceiling's |",
                  "|---|---:|---:|---:|"]
            L += [f"| `{c}` | {f(x['kld_on_own_text'])} | {f(x['kld_on_ceiling_text'])} | {sign(x['own_minus_ceiling_text'])} |"
                  for c, x in r["ceiling_text"].items()]
        L.append("")
    return L


def markdown(out: dict) -> str:
    L = ["# Pilot: KLD against BF16 on the generated answers", "",
         "**Pilot, not evidence.** Development subset; no order of",
         "the configurations is stated from it. Gates: `gates.json`. Every interval is a 95% bootstrap over questions.", ""]
    return "\n".join(L + sections(out["tasks"]))


def main():
    out = {"status": "pilot", "seed": SEED, "resamples": B,
           "buckets": BUCKETS, "tasks": {}}
    for task in ow.PILOT:
        r = analyse(task)
        if r is not None:
            out["tasks"][task] = r
    gates = RES / "gates.json"
    if gates.exists():
        g = json.loads(gates.read_text())
        out["gates"] = {k: {c: v["pass"] for c, v in g[k].items()} for k in g}
    (RES / "pilot.json").write_text(json.dumps(out, indent=1) + "\n")
    (RES / "pilot.md").write_text(markdown(out))
    print(markdown(out))


if __name__ == "__main__":
    main()
