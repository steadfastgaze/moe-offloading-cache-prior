#!/usr/bin/env python3
"""Parity of the instrument's selector for sigmoid routers with a load-balancing bias against the independent
Python selector of scripts/replay_check.py, on random cases with deliberate ties.

Usage: bias_parity.py <test_bias_parity binary> --out results/tests/sigmoid-bias-parity.json [--cases 20000]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from replay_check import select  # noqa: E402

SEED = 20261107


def make_case(rng):
    n_expert, k = [(32, 4), (128, 8), (64, 6)][rng.integers(3)]
    protect = int(rng.integers(0, 3))
    factor = float([1.0, 1.5, 2.0, 4.0, math.inf][rng.integers(5)])
    allow = int(rng.random() < 0.9)
    aff = (1.0 / (1.0 + np.exp(-rng.normal(0.0, 2.0, n_expert)))).astype(np.float32)
    lbias = (rng.normal(0.0, [0.01, 0.1, 1.0][rng.integers(3)], n_expert)).astype(np.float32)
    if rng.random() < 0.3:  # ties in affinity, bias and score
        idx = rng.choice(n_expert, size=n_expert // 4, replace=False)
        aff[idx] = aff[idx[0]]
        lbias[idx] = lbias[idx[0]]
    p = (aff + lbias).astype(np.float32)
    resident = (rng.random(n_expert) < rng.uniform(0.1, 0.9)).astype(np.uint8)
    return n_expert, k, protect, allow, factor, p, aff, lbias, resident


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", type=int, default=20000)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    cases = [make_case(rng) for _ in range(a.cases)]
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "cases.bin", Path(d) / "out.bin"
        with open(src, "wb") as f:
            f.write(b"CPBP" + np.uint32(len(cases)).tobytes())
            for n, k, j, allow, factor, p, aff, lb, res in cases:
                f.write(np.array([n, k, j, allow], dtype="<i4").tobytes() + np.float32(factor).tobytes())
                f.write(p.tobytes() + aff.tobytes() + lb.tobytes() + res.tobytes())
        subprocess.run([a.binary, str(src), str(dst)], check=True)
        raw = dst.read_bytes()
    pos, n_ok, mism, biased_cases, changed_cases, first = 0, 0, 0, 0, 0, None
    for i, (n, k, j, allow, factor, p, aff, lb, res) in enumerate(cases):
        biased, changed = np.frombuffer(raw, "<i4", 2, pos)
        got = np.frombuffer(raw, "<i4", k, pos + 8).tolist()
        pos += 8 + 4 * k
        exp, exp_biased = select(p, res.astype(bool), k, factor, j, bool(allow), aff, lb)
        exp_changed = len(set(exp) - set(sorted(range(n), key=lambda x: (-p[x], -x))[:k]))
        ok = got == exp and bool(biased) == exp_biased and int(changed) == exp_changed
        n_ok += ok
        biased_cases += exp_biased
        changed_cases += exp_changed > 0
        if not ok:
            mism += 1
            first = first or {"case": i, "expected": exp, "got": got, "factor": factor, "protect": j}
    out = {"test": "sigmoid-router selector (key = f*aff + bias) vs independent Python selector", "seed": SEED,
           "cases": len(cases), "identical": n_ok, "mismatches": mism, "first_mismatch": first,
           "biased_cases": biased_cases, "cases_with_changed_routes": changed_cases}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    sys.exit(0 if mism == 0 else 1)


if __name__ == "__main__":
    main()
