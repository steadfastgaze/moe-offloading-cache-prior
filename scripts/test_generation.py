#!/usr/bin/env python3
"""Instrument tests in generation (Amendment 3, required before any scored run), on the first 8 GSM8K prompts.

1. factor 1 = off: per arm, the instrument at factor 1 (Q2 mix at 223 slots, Q4_K at 112) generates the same tokens
   as the instrument off. Reported alongside: factor 1 at 512 slots equals factor 1 at the arm's capacity
   (outputs do not depend on the cache under original routing).
2. full capacity: per arm, 512 slots with every expert resident from the start (LLAMA_CPS_SEED=full): zero misses.
3. phase: in every instrument run, every MoE layer counts the prompt as prefill and the generated steps as decode,
   and the instrument's layer counts agree (token_counts_consistent).
4. replay: CPS1 traces of Q2 2:2 at 223 and Q4_K 4:1 at 112 replayed by cache_turnover.py: zero miss mismatches.
5. determinism: Q4_K 4:1 at 112 run twice gives identical tokens and counters.
Also reported (not a test): the bias acts, i.e. fewer decode misses than factor 1 at the same capacity.

Outputs: results/tests/generation-instrument.json; run files under work/generation/tests/ (not committed).
Usage: test_generation.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
import generation_grid as gg  # noqa: E402

N = 8
TEST = cps.WORK / "generation" / "tests"
OUT = cps.ROOT / "results" / "tests" / "generation-instrument.json"
F1 = {"LLAMA_CPS_FACTOR": "1", "LLAMA_CPS_PROTECT": "2"}


def go(name, config, env_over=None, instrument=True):
    d = TEST / name
    if d.exists():
        shutil.rmtree(d)  # created by this script
    meta = gg.run("gsm8k", config, d, d / "stats", env_over=env_over, limit=N, instrument=instrument)
    gens = gg.read_jsonl(d / "generations.jsonl")
    assert len(gens) == N, (name, len(gens))
    rows = gg.read_jsonl(d / "counters.jsonl") if instrument else []
    return {"name": name, "config": config, "env": meta["env"], "gens": gens, "rows": rows, "dir": d}


def same_tokens(a, b):
    out = []
    for ga, gb in zip(a["gens"], b["gens"]):
        ta, tb = ga["tokens"], gb["tokens"]
        div = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
        if div is None and len(ta) != len(tb):
            div = min(len(ta), len(tb))
        out.append({"id": ga["id"], "equal": ta == tb and ga["stop"] == gb["stop"], "first_divergence": div,
                    "len": [len(ta), len(tb)]})
    return {"equal": all(o["equal"] for o in out), "prompts_equal": sum(o["equal"] for o in out), "per_prompt": out}


def tot(r, key):
    return sum(x[key] for x in r["rows"])


def replay(r):
    """cache_turnover.py on the run's trace; it needs a run dir with meta.json (env, ctx, first)."""
    rd = r["dir"] / "replay"
    rd.mkdir(exist_ok=True)
    (rd / "meta.json").write_text(json.dumps({"env": r["env"], "ctx": 4096, "first": 1}))
    p = subprocess.run([sys.executable, str(Path(__file__).parent / "cache_turnover.py"), r["env"]["LLAMA_CPS_TRACE"],
                        str(rd)], capture_output=True, text=True)
    res = json.loads((rd / "turnover.json").read_text())
    return {"records": res["records"], "miss_mismatches": res["miss_mismatches"], "exact": res["exact"],
            "returncode": p.returncode}


def main():
    TEST.mkdir(parents=True, exist_ok=True)
    tr = {c: str(TEST / f"{c}.cps1") for c in ("q2_223_2x2", "q4k_112_4x1")}
    runs = {
        "q2_off": go("q2_off", "q2_223_orig", instrument=False),
        "q2_f1_223": go("q2_f1_223", "q2_223_orig"),
        "q2_f1_512_full": go("q2_f1_512_full", "q2_223_orig", {**F1, "LLAMA_CPS_CAPACITY": "512", "LLAMA_CPS_SEED": "full"}),
        "q4_off": go("q4_off", "q4k_112_4x1", instrument=False),
        "q4_f1_112": go("q4_f1_112", "q4k_112_4x1", F1),
        "q4_f1_512_full": go("q4_f1_512_full", "q4k_112_4x1", {**F1, "LLAMA_CPS_CAPACITY": "512", "LLAMA_CPS_SEED": "full"}),
        "q2_2x2_traced": go("q2_2x2_traced", "q2_223_2x2", {"LLAMA_CPS_TRACE": tr["q2_223_2x2"]}),
        "q4_4x1_traced": go("q4_4x1_traced", "q4k_112_4x1", {"LLAMA_CPS_TRACE": tr["q4k_112_4x1"]}),
        "q4_4x1_again": go("q4_4x1_again", "q4k_112_4x1"),
    }
    t = {}
    t["1_factor1_equals_off"] = {
        "q2": same_tokens(runs["q2_f1_223"], runs["q2_off"]), "q4_k": same_tokens(runs["q4_f1_112"], runs["q4_off"])}
    t["1_factor1_equals_off"]["pass"] = all(v["equal"] for v in t["1_factor1_equals_off"].values())
    t["1b_cache_size_invariance_at_factor1"] = {
        "q2_512_vs_223": same_tokens(runs["q2_f1_512_full"], runs["q2_f1_223"]),
        "q4_k_512_vs_112": same_tokens(runs["q4_f1_512_full"], runs["q4_f1_112"])}
    t["1b_cache_size_invariance_at_factor1"]["pass"] = all(
        v["equal"] for v in t["1b_cache_size_invariance_at_factor1"].values())
    t["2_full_capacity_zero_misses"] = {
        k: {"prefill_misses": tot(runs[k], "prefill_misses"), "decode_misses": tot(runs[k], "decode_misses")}
        for k in ("q2_f1_512_full", "q4_f1_512_full")}
    t["2_full_capacity_zero_misses"]["pass"] = all(
        v["prefill_misses"] == 0 and v["decode_misses"] == 0
        for k, v in t["2_full_capacity_zero_misses"].items() if k != "pass")
    inst = [k for k, r in runs.items() if r["rows"]]
    t["3_phase"] = {k: {"questions": len(runs[k]["rows"]),
                        "consistent": all(x["consistent"] for x in runs[k]["rows"]),
                        "phase_ok": all(x["phase_ok"] for x in runs[k]["rows"])} for k in inst}
    t["3_phase"]["pass"] = all(v["consistent"] and v["phase_ok"] for k, v in t["3_phase"].items() if k != "pass")
    t["4_replay"] = {"q2_223_2x2": replay(runs["q2_2x2_traced"]), "q4k_112_4x1": replay(runs["q4_4x1_traced"])}
    t["4_replay"]["pass"] = all(v["exact"] for k, v in t["4_replay"].items() if k != "pass")
    det = same_tokens(runs["q4_4x1_again"], runs["q4_4x1_traced"])
    det["counters_equal"] = [{k: v for k, v in x.items() if k != "id"} for x in runs["q4_4x1_again"]["rows"]] == \
                            [{k: v for k, v in x.items() if k != "id"} for x in runs["q4_4x1_traced"]["rows"]]
    det["pass"] = det["equal"] and det["counters_equal"]
    t["5_determinism"] = det
    t["info_bias_acts"] = {
        "q2_223_decode_misses_f1_vs_2x2": [tot(runs["q2_f1_223"], "decode_misses"), tot(runs["q2_2x2_traced"], "decode_misses")],
        "q4_112_decode_misses_f1_vs_4x1": [tot(runs["q4_f1_112"], "decode_misses"), tot(runs["q4_4x1_traced"], "decode_misses")],
        "q2_2x2_biased": tot(runs["q2_2x2_traced"], "decode_biased"), "q4_4x1_biased": tot(runs["q4_4x1_traced"], "decode_biased")}
    required = ["1_factor1_equals_off", "2_full_capacity_zero_misses", "3_phase", "4_replay", "5_determinism"]
    res = {"prompts": N, "task": "gsm8k", "binary": str(gg.BIN), "binary_sha256": gg.sha256(gg.BIN),
           "llama_cpp_head": gg.git_head(gg.LLAMA), "tests": t,
           "required_pass": {k: t[k]["pass"] for k in required}, "all_required_pass": all(t[k]["pass"] for k in required)}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"required_pass": res["required_pass"], "1b": t["1b_cache_size_invariance_at_factor1"]["pass"],
                      "bias": t["info_bias_acts"]}, indent=1))


if __name__ == "__main__":
    main()
