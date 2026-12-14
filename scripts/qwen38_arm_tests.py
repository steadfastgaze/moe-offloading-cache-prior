#!/usr/bin/env python3
"""Gate G0 and the arm's tests of the fairer 2-bit test on Qwen3.8.

g0      two runs of the main test (results/qwen38-wiki64) repeated with the measuring binary as it is now: the
        per-window sums (kld.json) and the instrument's counters (stats.json) must equal the committed ones exactly.
arm     the arm's integrity check (qwen38_check_arm.py).
t3      full capacity, resident cache seeded, factor 2: zero misses and zero changed routes.
replay  exact replay of batched traces by the independent sequential selector (run_replay.py) at the arm's slots for
        the reference budget: original routing, 2:2 and hard preference.

Each writes results/tests/qwen38-<...>.json and exits with status 1 if it fails.
Usage: qwen38_arm_tests.py g0 | arm | t3 | replay  [--type iq2_s]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
from run_tests import counters  # noqa: E402

M = "qwen38"
REF = 0.2202
MAIN = cps.ROOT / "results" / "qwen38-wiki64"
G0_TAG = "qwen38-wiki64-g0"
G0_RUNS = [("q4_k", "4", 1), ("q2mix", "1", 2)]  # the pair measured at the reference budget
TEACHER, WINDOWS = "work/teacher/run-w64/head.npz", "work/teacher/windows-w64.json"
TESTS = cps.ROOT / "results" / "tests"


def g0():
    from qwen38_grid import binary_hashes, run_one
    from teacher_kld import Teacher
    t = Teacher(cps.ROOT / TEACHER, cps.ROOT / WINDOWS)
    res = {"test": "the measuring binary gives the main test's numbers", "reference": str(MAIN.relative_to(cps.ROOT)),
           "binary_sha256": binary_hashes(), "runs": {}}
    for q, factor, protect in G0_RUNS:
        rid = cps.run_id(q, REF, factor, protect, "lfu")
        out = cps.ROOT / "results" / G0_TAG / "runs" / rid
        if not (out / "meta.json").exists():
            run_one(q, REF, factor, protect, "lfu", 64, out, t, TEACHER)
        r = {}
        for name in ("kld.json", "stats.json"):
            new, old = json.loads((out / name).read_text()), json.loads((MAIN / "runs" / rid / name).read_text())
            r[name] = new == old
        new, old = (np.array(json.loads((d / "kld.json").read_text())["chunks"]) for d in (out, MAIN / "runs" / rid))
        r["windows"] = int(len(new))
        r["max_abs_difference_of_window_sums"] = float(np.abs(new - old).max()) if new.shape == old.shape else None
        r["equal"] = r["kld.json"] and r["stats.json"]
        res["runs"][rid] = r
        print(rid, "equal" if r["equal"] else f"DIFFERENT {r}", flush=True)
    res["pass"] = all(r["equal"] for r in res["runs"].values())
    (TESTS / "qwen38-g0.json").write_text(json.dumps(res, indent=1))
    return res["pass"]


def arm(q: str):
    out = TESTS / f"qwen38-{q}-arm.json"
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "qwen38_check_arm.py"), "--arm",
                        str(cps.mdir(M) / f"exps-{q}.gguf"), "--type", q, "--out", str(out)])
    return r.returncode == 0 and json.loads(out.read_text())["pass"]


def t3(q: str):
    d = cps.kld_run(M, "wiki", 1024, q, capacity=512, factor="2", protect=2, seed="full",
                    base=cps.mdir(M) / "base-wiki-c1024-n2.kld",
                    out_dir=cps.WORK / "tests" / f"qwen38-{q}" / "t3_full_seeded_factor2")
    c = counters(d)
    res = {"test": "full capacity, seeded resident, factor 2", "counters": c,
           "zero_misses": c["prefill_misses"] == 0 and c["decode_misses"] == 0,
           "zero_changed": c["decode_changed"] == 0 and c["decode_biased"] == 0}
    (TESTS / f"qwen38-{q}-t3.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("zero_misses", "zero_changed")}), flush=True)
    return res["zero_misses"] and res["zero_changed"] and c["decode_tokens"] > 0


def replay(q: str):
    cap = cps.slots(M, q, REF)
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "run_replay.py"), M, q, "--chunks-suffix=-n2",
                        "--configs", f"1:2:{cap}:lfu", f"2:2:{cap}:lfu", f"inf:1:{cap}:lfu"])
    if r.returncode != 0:
        return False
    res = json.loads((TESTS / f"qwen38-{q}-replay.json").read_text())["results"]
    return len(res) == 3 and all(v["exact"] and v["instrument_token_counts_consistent"] and v["records"] > 0
                                 for v in res.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["g0", "arm", "t3", "replay"])
    ap.add_argument("--type", default="iq2_s")
    a = ap.parse_args()
    ok = g0() if a.what == "g0" else {"arm": arm, "t3": t3, "replay": replay}[a.what](a.type)
    print(f"{a.what}: {'pass' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
