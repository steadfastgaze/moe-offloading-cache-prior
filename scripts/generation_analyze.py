#!/usr/bin/env python3
"""Mechanical evaluation of Amendment 3 (free-running evaluation on Qwen3.8), written before any scored run.

Inputs: <root>/<task>/<config>/{generations.jsonl, counters.jsonl} (generation_grid.py), the task data
(generation_prompts.SOURCES), and Amendment 1's teacher-forced KLD for the same four configurations
(results/qwen38-wiki64/summary.json).

Scoring (fixed by Amendment 3; a generation that hit the token cap is wrong whatever it contains):
- GSM8K: the generated tokens are decoded (special tokens skipped). The prediction is the first number after the last
  case-insensitive "the answer is"; if there is none, the last number in the text. Numbers may carry a sign,
  thousands separators and decimals. Correct iff the prediction equals the reference (after "#### ") as a number.
- HumanEval: the code is the first ```python block that defines the entry point, else the first ```python block,
  else the first ``` block, else the whole text. If the code defines the entry point, the program is the prompt's
  top-level import lines followed by the code; otherwise the prompt followed by the code (a body continuation). Then the
  official test and check(entry_point). Passed iff the program exits 0 within 10 s in the sandbox (sandbox_run.py).

Statistics: per task, a question bootstrap (2,000 resamples, seed 20261106, the same resamples for every pair) of the
paired accuracy difference, percentile 95% CI; an exact two-sided McNemar test on the discordant questions.
P7 (primary): GSM8K, q4k_112_4x1 minus q2_223_orig: holds if the CI lies above 0, fails if below, else inconclusive.

Outputs: <root>/amendment3.{json,md}.
Usage: generation_analyze.py [--root DIR] [--self-test]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
import generation_prompts as gp  # noqa: E402
import sandbox_run  # noqa: E402

SEED, B = 20261106, 2000
CONFIGS = ["q4k_112_4x1", "q2_223_orig", "q2_223_2x2", "q4k_512_orig"]
LABEL = {"q4k_112_4x1": "Q4_K, 112 slots, 4:1", "q2_223_orig": "Q2 mix, 223 slots, original",
         "q2_223_2x2": "Q2 mix, 223 slots, 2:2", "q4k_512_orig": "Q4_K, all resident, original"}
# Amendment 1 (64 wikitext windows at budget 0.2202; full capacity for the all-resident row): teacher-forced KLD
KLD_RUN = {"q4k_112_4x1": "q4_k__m0.2202__a4_j1__lfu", "q2_223_orig": "q2mix__m0.2202__a1_j2__lfu",
           "q2_223_2x2": "q2mix__m0.2202__a2_j2__lfu", "q4k_512_orig": "q4_k__m1__a1_j2__lfu"}
PRIMARY = ("q4k_112_4x1", "q2_223_orig")
NUM = r"-?\d[\d,]*(?:\.\d+)?"


# ------------------------------------------------------------------------------------------------------- scoring

def to_num(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def gsm8k_pred(text: str) -> str | None:
    hits = list(re.finditer(r"the answer is", text, flags=re.I))
    if hits:
        m = re.search(NUM, text[hits[-1].end():])
        if m:
            return m.group(0)
    nums = re.findall(NUM, text)
    return nums[-1] if nums else None


def gsm8k_correct(text: str, reference: str) -> bool:
    ref = to_num(reference.split("####")[-1].strip())
    pred = gsm8k_pred(text)
    p = to_num(pred) if pred is not None else None
    return p is not None and ref is not None and abs(p - ref) < 1e-6


def extract_code(text: str, entry: str) -> str:
    py = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.S)
    for block in py:
        if re.search(rf"def\s+{re.escape(entry)}\s*\(", block):
            return block
    if py:
        return py[0]
    anyb = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S)
    return anyb[0] if anyb else text


def humaneval_program(text: str, prob: dict) -> str:
    code = extract_code(text, prob["entry_point"])
    if re.search(rf"def\s+{re.escape(prob['entry_point'])}\s*\(", code):
        imports = "\n".join(line for line in prob["prompt"].splitlines() if re.match(r"(import|from)\s+\w", line))
        body = imports + "\n\n" + code
    else:
        body = prob["prompt"] + code
    return body + "\n\n" + prob["test"] + f"\n\ncheck({prob['entry_point']})\n"


# --------------------------------------------------------------------------------------------------------- data

def load_tasks():
    g = [json.loads(line) for line in gp.SOURCES["gsm8k"]["file"].read_text().splitlines() if line.strip()]
    h = [json.loads(line) for line in gzip.decompress(gp.SOURCES["humaneval"]["file"].read_bytes()).decode().splitlines()
         if line.strip()]
    return ({f"gsm8k_{i:04d}": r for i, r in enumerate(g)},
            {f"humaneval_{int(r['task_id'].split('/')[1]):03d}": r for r in h})


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


# ----------------------------------------------------------------------------------------------------- statistics

def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    k = min(n10, n01)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": n10, "b_only": n01, "p_exact": p}


def kendall_tau(x: list[float], y: list[float]) -> float:
    c = d = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
            c, d = c + (s > 0), d + (s < 0)
    return (c - d) / (len(x) * (len(x) - 1) / 2)


def analyse(root: Path, tok) -> dict:
    gsm, he = load_tasks()
    kld_rows = {r["id"]: r for r in json.loads((cps.ROOT / "results/qwen38-wiki64/summary.json").read_text())["rows"]}
    kld = {c: {"kld": kld_rows[r]["kld"], "ci": [kld_rows[r]["kld_lo"], kld_rows[r]["kld_hi"]],
               "mib_per_token": kld_rows[r]["mib_per_token"]} for c, r in KLD_RUN.items()}
    out = {"kld_amendment1": kld, "bootstrap": {"resamples": B, "seed": SEED, "unit": "question"}, "tasks": {}}
    for task, data in (("gsm8k", gsm), ("humaneval", he)):
        res = {"configs": {}, "pairs": {}}
        scores = {}
        ids = sorted(data)
        for c in CONFIGS:
            gens = {g["id"]: g for g in read_jsonl(root / task / c / "generations.jsonl")}
            if set(gens) != set(ids):
                res["configs"][c] = {"complete": False, "questions": len(gens)}
                continue
            counters = {r["id"]: r for r in read_jsonl(root / task / c / "counters.jsonl")}
            s = np.zeros(len(ids), dtype=np.int8)
            per = []
            for i, q in enumerate(ids):
                g = gens[q]
                text = tok.decode(g["tokens"], skip_special_tokens=True)
                if g["stop"] == "cap":
                    ok, why = False, "cap"
                elif task == "gsm8k":
                    ok, why = gsm8k_correct(text, data[q]["answer"]), ""
                else:
                    st, why = sandbox_run.run(humaneval_program(text, data[q]), timeout=10.0)
                    ok = st == "passed"
                    why = st if st != "passed" else ""
                s[i] = ok
                per.append({"id": q, "correct": bool(ok), "note": why, "n_gen": g["n_gen"]})
            scores[c] = s
            dt = sum(counters[q]["decode_tokens"][0] for q in ids) if counters else 0
            db = sum(counters[q]["decode_bytes"] for q in ids) if counters else 0
            dm = sum(counters[q]["decode_misses"] for q in ids) if counters else 0
            res["configs"][c] = {
                "complete": True, "questions": len(ids), "accuracy": float(s.mean()),
                "cap_share": float(np.mean([gens[q]["stop"] == "cap" for q in ids])),
                "mean_gen_tokens": float(np.mean([gens[q]["n_gen"] for q in ids])),
                "decode_mib_per_token": db / dt / 2**20 if dt else None,
                "decode_misses_per_token": dm / dt if dt else None,
                "phase_ok": all(counters[q]["phase_ok"] and counters[q]["consistent"] for q in ids) if counters else None,
                "sandbox_notes": {k: sum(p["note"] == k for p in per) for k in ("timeout", "error")} if task == "humaneval" else None}
            (root / task / c / "scores.jsonl").write_text("".join(json.dumps(p) + "\n" for p in per))
        idx = np.random.default_rng(SEED).integers(0, len(ids), size=(B, len(ids)))
        done = [c for c in CONFIGS if c in scores]
        for i, a in enumerate(done):
            for b in done[i + 1:]:
                d = scores[a].astype(float) - scores[b].astype(float)
                boot = d[idx].mean(1)
                lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
                res["pairs"][f"{a} - {b}"] = {"diff": float(d.mean()), "ci": [lo, hi], **mcnemar(scores[a], scores[b]),
                                             "kld_order_agrees": None if d.mean() == 0 else
                                             bool(np.sign(d.mean()) == np.sign(kld[b]["kld"] - kld[a]["kld"]))}
        if len(done) == len(CONFIGS):
            acc = [res["configs"][c]["accuracy"] for c in CONFIGS]
            res["order"] = {"by_accuracy": sorted(CONFIGS, key=lambda c: -res["configs"][c]["accuracy"]),
                            "by_kld": sorted(CONFIGS, key=lambda c: kld[c]["kld"]),
                            "kendall_tau_accuracy_vs_minus_kld": kendall_tau(acc, [-kld[c]["kld"] for c in CONFIGS])}
        out["tasks"][task] = res
    p = out["tasks"]["gsm8k"]["pairs"].get(f"{PRIMARY[0]} - {PRIMARY[1]}")
    out["P7"] = None if p is None else {
        **p, "verdict": "holds" if p["ci"][0] > 0 else "fails" if p["ci"][1] < 0 else "inconclusive"}
    return out


# ---------------------------------------------------------------------------------------------------- report

def pct(x):
    return f"{100 * x:.1f}%"


def pts(x):
    return f"{100 * x:+.1f}"


def markdown(r: dict) -> str:
    L = ["# Amendment 3: free-running evaluation on Qwen3.8", "",
         "Generated by `scripts/generation_analyze.py` (written before the runs). Greedy, thinking off, batch 1,",
         "a cold virtual cache per question, budget 0.2202. Paired question bootstrap (2,000 resamples, seed 20261106);",
         "exact McNemar on discordant questions. Differences in percentage points.", ""]
    p = r["P7"]
    if p:
        L += [f"## P7 (primary): {p['verdict']}", "",
              f"GSM8K accuracy, {LABEL[PRIMARY[0]]} minus {LABEL[PRIMARY[1]]}: {pts(p['diff'])} points "
              f"[{pts(p['ci'][0])}, {pts(p['ci'][1])}]; McNemar {p['a_only']} vs {p['b_only']} discordant, "
              f"p = {p['p_exact']:.3g}.", ""]
    for task, res in r["tasks"].items():
        L += [f"## {task}", "", "| Configuration | Accuracy | Hit the cap | Mean tokens | Decode MiB/token | "
              "Teacher-forced KLD (Amendment 1) |", "|---|---:|---:|---:|---:|---:|"]
        for c in CONFIGS:
            x = res["configs"].get(c, {})
            k = r["kld_amendment1"][c]
            if not x.get("complete"):
                L.append(f"| {LABEL[c]} | incomplete ({x.get('questions', 0)}) | | | | {k['kld']:.3f} |")
                continue
            mib = f"{x['decode_mib_per_token']:.1f}" if x["decode_mib_per_token"] is not None else "–"
            L.append(f"| {LABEL[c]} | {pct(x['accuracy'])} | {pct(x['cap_share'])} | {x['mean_gen_tokens']:.0f} | "
                     f"{mib} | {k['kld']:.3f} [{k['ci'][0]:.3f}, {k['ci'][1]:.3f}] |")
        L += ["", "| Pair (A − B) | Difference [95% CI] | A only / B only | McNemar p | Agrees with the KLD order |",
              "|---|---|---|---:|---|"]
        for name, q in res["pairs"].items():
            a, b = name.split(" - ")
            agree = {True: "yes", False: "no", None: "tie"}[q["kld_order_agrees"]]
            L.append(f"| {LABEL[a]} − {LABEL[b]} | {pts(q['diff'])} [{pts(q['ci'][0])}, {pts(q['ci'][1])}] | "
                     f"{q['a_only']} / {q['b_only']} | {q['p_exact']:.3g} | {agree} |")
        if "order" in res:
            o = res["order"]
            L += ["", f"Order by accuracy (best first): {' > '.join(LABEL[c] for c in o['by_accuracy'])}.",
                  f"Order by teacher-forced KLD (lowest first): {' > '.join(LABEL[c] for c in o['by_kld'])}.",
                  f"Kendall's tau between accuracy and −KLD: {o['kendall_tau_accuracy_vs_minus_kld']:.2f}."]
        L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------- self-test

def self_test() -> dict:
    """The scorers on known answers, before any run: GSM8K references written as answers are all correct; HumanEval
    canonical solutions pass in the sandbox both as a raw program and through the code-block extraction."""
    gsm, he = load_tasks()
    g_ok = sum(gsm8k_correct(f"Step... **The answer is {r['answer'].split('####')[-1].strip()}.**", r["answer"])
               for r in gsm.values())
    cases = {"plain": ("The answer is 72.", "#### 72", True), "comma": ("so the answer is 1,234", "#### 1234", True),
             "boxed": ("The answer is $\\boxed{18}$", "#### 18", True), "last_number": ("Total: 5 + 7 = 12", "#### 12", True),
             "wrong": ("The answer is 71.", "#### 72", False), "last_mention": ("the answer is 3. Wait, the answer is 4.", "#### 4", True),
             "negative": ("The answer is -5", "#### -5", True), "decimal": ("The answer is 2.50", "#### 2.5", True)}
    g_cases = {k: gsm8k_correct(t, a) == want for k, (t, a, want) in cases.items()}
    raw = ext = 0
    fails = []
    for q, prob in he.items():
        prog = prob["prompt"] + prob["canonical_solution"] + "\n\n" + prob["test"] + f"\n\ncheck({prob['entry_point']})\n"
        s1, _ = sandbox_run.run(prog, timeout=10.0)
        reply = "Here is the function:\n\n```python\n" + prob["prompt"] + prob["canonical_solution"] + "```\n"
        s2, d2 = sandbox_run.run(humaneval_program(reply, prob), timeout=10.0)
        raw, ext = raw + (s1 == "passed"), ext + (s2 == "passed")
        if s2 != "passed":
            fails.append((q, s2, d2))
    wrong = sandbox_run.run(humaneval_program("```python\ndef has_close_elements(numbers, threshold):\n    return False\n```",
                                              he["humaneval_000"]), timeout=10.0)[0]
    return {"gsm8k_references_correct": f"{g_ok}/{len(gsm)}", "gsm8k_cases": g_cases,
            "humaneval_canonical_raw_pass": f"{raw}/{len(he)}", "humaneval_canonical_via_extraction_pass": f"{ext}/{len(he)}",
            "humaneval_extraction_failures": fails[:5], "humaneval_wrong_solution_fails": wrong == "failed",
            "sandbox": sandbox_run.self_test()["all_ok"],
            "all_ok": g_ok == len(gsm) and all(g_cases.values()) and raw == len(he) and ext == len(he) and wrong == "failed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(cps.ROOT / "results" / "qwen38-generation"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        res = self_test()
        (cps.ROOT / "results" / "tests" / "generation-scorer.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
        sys.exit(0 if res["all_ok"] else 1)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(gp.SNAPSHOT))
    root = Path(a.root)
    r = analyse(root, tok)
    (root / "amendment3.json").write_text(json.dumps(r, indent=1, default=float) + "\n")
    (root / "amendment3.md").write_text(markdown(r) + "\n")
    print(markdown(r))


if __name__ == "__main__":
    main()
