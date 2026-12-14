#!/usr/bin/env python3
"""Verdicts and tables of the confirmatory on-policy KLD run.

Reads results/qwen38-onpolicy-confirm/part<k>/<task>/<run>/questions.json for the parts named, pools their
questions per task (the tasks are never pooled) and writes results/qwen38-onpolicy-confirm/amendment4.{json,md}.

It reads no KLD and exits with status 1 unless the run is complete: both gates passed, every unit of every part
named is scored with its checks passed, the questions are the draw's, and the gates and the units were produced by
the same replay binary and the same scoring script.

C1 (GSM8K) and C2 (HumanEval): KLD of q4k_112_4x1 on its own answers minus KLD of q2_223_orig on its own answers,
judged on a 97.5% interval. C3: the same difference on the all-resident configuration's answers, 95%. An interval
below zero: holds; containing zero: not resolved; above zero: fails. Everything else is the pilot's analysis
(onpolicy_analyze.py), with the pilot's bootstrap.

Usage: onpolicy_confirm.py PART [PART ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
import onpolicy_analyze as oa  # noqa: E402
import onpolicy_windows as ow  # noqa: E402

CONFIRM = cps.ROOT / "results" / "qwen38-onpolicy-confirm"
A, B = oa.INTEREST
BIAS = ("q2_223_2x2", "q2_223_orig")
PRIMARY_LEVEL = 97.5  # two primaries
REFERENCE_RATIO = "0.449 [0.423, 0.474]"  # Amendment 1, reference text
PREDICTION = {"gsm8k": "C1", "humaneval": "C2"}


def expected_ids(k: int) -> dict[str, list[str]]:
    part = ow.confirm_part(k)
    return {task: sorted(g["id"] for i, g in enumerate(ow.read_generations(task, ow.CEILING)) if i in set(idx))
            for task, idx in part.items()}


def incomplete(parts: list[int]) -> list[str]:
    """What is missing for the verdicts to be read; empty when the run is complete."""
    p = CONFIRM / "gates.json"
    if not p.exists():
        return [f"{p.relative_to(cps.ROOT)} is missing"]
    g = json.loads(p.read_text())
    bad = [f"gate {k} {c}: not passed" for k in ("g1_first8", "g2") for c in ow.CONFIGS
           if not g.get(k, {}).get(c, {}).get("pass")]
    made_by = {(v.get("binary_sha256"), v.get("scoring_script_sha256"))
               for k in ("g1_first8", "g2") for v in g.get(k, {}).values()}
    for k in parts:
        ids = expected_ids(k)
        for task in ow.PILOT:
            runs = [("g1_units", c) for c in ow.CONFIGS]
            runs += [("checks_other_text", f"{c}__on__{ow.CEILING}") for c in ow.CONFIGS if c != ow.CEILING]
            for key, name in runs:
                unit = f"part{k}/{task}/{name}"
                d = CONFIRM / unit
                if not g.get(key, {}).get(unit, {}).get("pass"):
                    bad.append(f"{unit}: checks not passed")
                elif not (d / "questions.json").exists() or not (d / "meta.json").exists():
                    bad.append(f"{unit}: not scored")
                else:
                    meta = json.loads((d / "meta.json").read_text())
                    made_by.add((meta.get("binary_sha256"), meta.get("scoring_script_sha256")))
                    if sorted(q["id"] for q in json.loads((d / "questions.json").read_text())["questions"]) != ids[task]:
                        bad.append(f"{unit}: the questions are not part {k} of the draw")
    if len(made_by) != 1 or None in next(iter(made_by)):
        bad.append("the gates and the units were not produced by one replay binary and one scoring script")
    return bad


def interval(point: float, reps: np.ndarray, level: float) -> dict:
    reps = reps[np.isfinite(reps)]
    lo, hi = np.percentile(reps, [(100 - level) / 2, 100 - (100 - level) / 2])
    return {"value": point, "lo": float(lo), "hi": float(hi), "se": float(reps.std(ddof=1)), "level": level}


def verdict(x: dict) -> str:
    return "holds" if x["hi"] < 0 else "fails (reversed)" if x["lo"] > 0 else "not resolved"


def predictions(task: str) -> dict:
    own = {c: oa.load(task, c) for c in ow.CONFIGS}
    same = {c: oa.load(task, f"{c}__on__{ow.CEILING}") for c in (A, B)}
    ids = own[A]["id"]
    assert all(r["id"] == ids for r in [*own.values(), *same.values()])
    n = len(ids)
    idx = np.random.default_rng(oa.SEED).integers(0, n, size=(oa.B, n))  # the resamples of onpolicy_analyze.analyse
    pa, ra = oa.ratio(own[A]["kld"], own[A]["rows"], idx)
    pb, rb = oa.ratio(own[B]["kld"], own[B]["rows"], idx)
    sa, rsa = oa.ratio(same[A]["kld"], same[A]["rows"], idx)
    sb, rsb = oa.ratio(same[B]["kld"], same[B]["rows"], idx)
    primary = interval(pa - pb, ra - rb, PRIMARY_LEVEL)
    same_text = interval(sa - sb, rsa - rsb, 95.0)
    px, rx = oa.ratio(own[BIAS[0]]["kld"], own[BIAS[0]]["rows"], idx)
    py, ry = oa.ratio(own[BIAS[1]]["kld"], own[BIAS[1]]["rows"], idx)
    return {"questions": n,
            "primary": {**primary, "verdict": verdict(primary)},
            "primary_95": oa.ci(pa - pb, ra - rb),
            "ratio": oa.ci(pa / pb, ra / rb),
            "questions_negative": int((own[A]["kld"] / own[A]["rows"] < own[B]["kld"] / own[B]["rows"]).sum()),
            "same_text": {**same_text, "verdict": verdict(same_text)},
            "same_text_ratio": oa.ci(sa / sb, rsa / rsb),
            "bias_cost": oa.ci(px - py, rx - ry)}


def markdown(out: dict) -> str:
    parts = ", ".join(str(k) for k in out["parts"])
    L = ["# Amendment 4: KLD against BF16 on the generated answers", "",
         f"**Confirmatory.** Parts scored: {parts}. Gates:",
         "`gates.json`. The intervals are bootstraps over questions; the tasks are not pooled.", "",
         "## Predictions", "",
         f"`{A}` minus `{B}`, KLD per generated token against BF16. Below zero: the prediction holds. An interval",
         "that contains zero is not resolved: the difference lies in the interval and no direction is stated.", "",
         "| Prediction | Task | Text | Questions | Difference in KLD | Interval | Verdict |", "|---|---|---|---:|---:|---:|---|"]
    for task, r in out["tasks"].items():
        p = r["predictions"]
        L.append(f"| {PREDICTION[task]} (primary) | {task} | own answers | {p['questions']} | {oa.sign(p['primary'])} | "
                 f"{p['primary']['level']:g}% | {p['primary']['verdict']} |")
    for task, r in out["tasks"].items():
        p = r["predictions"]
        L.append(f"| C3 | {task} | the all-resident configuration's answers | {p['questions']} | "
                 f"{oa.sign(p['same_text'])} | {p['same_text']['level']:g}% | {p['same_text']['verdict']} |")
    L += ["", "## Reported without a prediction", "",
          f"The ratio of the two KLDs (`{A}` over `{B}`). On reference text it is {REFERENCE_RATIO} (Amendment 1,",
          f"different text, for scale). `{BIAS[0]}` minus `{BIAS[1]}` is the cost of the reference bias on own answers.",
          "95% intervals.", "",
          "| Task | Ratio on own answers | Ratio on the all-resident configuration's answers | Questions with a negative "
          f"difference | `{BIAS[0]}` minus `{BIAS[1]}` |", "|---|---:|---:|---:|---:|"]
    for task, r in out["tasks"].items():
        p = r["predictions"]
        L.append(f"| {task} | {oa.f(p['ratio'], 3)} | {oa.f(p['same_text_ratio'], 3)} | "
                 f"{p['questions_negative']} of {p['questions']} | {oa.sign(p['bias_cost'])} |")
    L += ["", "The tables below are the pilot's, on the pooled questions of the parts (95% intervals).", ""]
    return "\n".join(L + oa.sections({task: r["tables"] for task, r in out["tasks"].items()}))


def main():
    parts = sorted({int(a) for a in sys.argv[1:]})
    if not parts:
        sys.exit(__doc__)
    bad = incomplete(parts)
    if bad:
        sys.exit("not complete, nothing read:\n" + "\n".join(f"- {b}" for b in bad))
    oa.ROOTS = [CONFIRM / f"part{k}" for k in parts]
    g = json.loads((CONFIRM / "gates.json").read_text())
    out = {"status": "confirmatory", "parts": parts,
           "seed": oa.SEED, "resamples": oa.B, "primary_level": PRIMARY_LEVEL, "buckets": oa.BUCKETS,
           "tasks": {task: {"predictions": predictions(task), "tables": oa.analyse(task)} for task in ow.PILOT},
           "gates": {k: {c: v["pass"] for c, v in g[k].items()} for k in g}}
    (CONFIRM / "amendment4.json").write_text(json.dumps(out, indent=1) + "\n")
    (CONFIRM / "amendment4.md").write_text(markdown(out))
    print(markdown(out))


if __name__ == "__main__":
    main()
