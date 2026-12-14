#!/usr/bin/env python3
"""The additive-bias check on Granite: gates B0-B3 and the grid, with
the binary built from the instrument's additive rule (LLAMA_CPS_LAMBDA).

b0    the new binary with the rule off repeats two committed runs of the frozen grid: kld.json and stats.json must be
      equal. If they are not, `reference` reruns the comparison runs with the new binary (the plan's fallback).
b1    lambda = 0 is original routing: same per-window sums and counters as factor 1, on 8 windows.
b2    exact replay of additive runs by the independent selector (replay_check.py), on 2 windows.
b3    full capacity, resident cache seeded, lambda 0.3: zero misses and zero changed routes.
grid  the 42 additive runs.

Each gate writes results/tests/granite-additive-<gate>.json and exits with status 1 if it fails.
Usage: additive_check.py b0 | reference | b1 | b2 | b3 | grid
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
from run_tests import counters  # noqa: E402

M, H, L = "granite", "q4_k", "iq2_s"
BIN = cps.LLAMA / "build-cps-add" / "bin"
FROZEN = cps.ROOT / "results" / "oos-granite-wiki"
RES = cps.ROOT / "results" / "granite-additive"
TESTS = cps.ROOT / "results" / "tests"
FRACS = [0.125, 0.25, 0.375]
LAMBDAS = ["0.025", "0.05", "0.1", "0.2", "0.3", "0.5", "1"]
PROTECTS = [2, 1]
B0_RUNS = [(H, 0.25, "2", 2), (L, 0.25, "1", 2)]
_HASHES: dict = {}


def hashes() -> dict:
    if not _HASHES:
        for f in sorted(BIN.iterdir()):
            if f.is_file() and not f.is_symlink() and (f.name == "llama-perplexity" or f.suffix == ".dylib"):
                _HASHES[f.name] = cps.sha256(f)
    return _HASHES


def add_id(q: str, frac: float, lam: str, protect: int) -> str:
    return f"{q}__m{frac:g}__add{lam}_j{protect}__lfu"


def run(q: str, out: Path, *, frac=None, capacity=None, factor="1", lam=None, protect=2, seed="cold", base=None,
        trace=False) -> Path:
    """One run with the new binary. Its per-token dump goes to its own folder, so no earlier run's file is replaced."""
    dump = cps.WORK / "kld" / "granite-additive" / f"{out.name}.json"
    dump.parent.mkdir(parents=True, exist_ok=True)
    env = {"LLAMA_CPS_KLD_DUMP": str(dump)}
    if lam is not None:
        env["LLAMA_CPS_LAMBDA"] = lam
    if trace:
        env["LLAMA_CPS_TRACE_PROBS"] = "1"
    d = cps.kld_run(M, "wiki", 1024, q, frac=frac, capacity=capacity, factor=factor, protect=protect, seed=seed,
                    base=base, out_dir=out, binary=BIN, trace=trace, extra_env=env)
    meta = json.loads((d / "meta.json").read_text())
    meta["binary_sha256"] = hashes()
    if lam is not None:
        meta.update({"rule": "additive", "lambda": lam, "factor": f"add{lam}"})
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return d


def same(a: Path, b: Path, drop_config: bool = False) -> dict:
    """kld.json and stats.json of two runs: equal as parsed JSON? drop_config: compare the layers' counters only."""
    r = {}
    ka, kb = (json.loads((d / "kld.json").read_text()) for d in (a, b))
    sa, sb = (json.loads((d / "stats.json").read_text()) for d in (a, b))
    if drop_config:
        sa, sb = ([{k: v for k, v in layer.items() if k != "logit_range_mean"} for layer in s["layers"]] for s in (sa, sb))
    ca, cb = np.array(ka["chunks"]), np.array(kb["chunks"])
    r["kld.json"], r["stats.json"] = ka == kb, sa == sb
    r["windows"] = int(len(ca))
    r["max_abs_difference_of_window_sums"] = float(np.abs(ca - cb).max()) if ca.shape == cb.shape else None
    r["mean_kld"] = [float(c[:, 1].sum() / c[:, 0].sum()) for c in (ca, cb)]
    r["equal"] = r["kld.json"] and r["stats.json"]
    return r


def b0() -> bool:
    res = {"test": "the new binary with the rule off gives the frozen grid's numbers",
           "reference": str(FROZEN.relative_to(cps.ROOT)), "binary_sha256": hashes(),
           "llama_commit": cps.git_head(cps.LLAMA), "runs": {}}
    for q, frac, factor, protect in B0_RUNS:
        rid = cps.run_id(q, frac, factor, protect, "lfu")
        out = RES / "b0" / "runs" / rid
        if not (out / "meta.json").exists():
            run(q, out, frac=frac, factor=factor, protect=protect)
        res["runs"][rid] = same(out, FROZEN / "runs" / rid)
        print(rid, "equal" if res["runs"][rid]["equal"] else f"DIFFERENT {res['runs'][rid]}", flush=True)
    res["pass"] = all(r["equal"] for r in res["runs"].values())
    (TESTS / "granite-additive-b0.json").write_text(json.dumps(res, indent=1))
    return res["pass"]


def reference() -> bool:
    """The plan's fallback when B0 fails: the comparison runs with the new binary, under their usual ids."""
    for q, pols in ((L, [("1", 2)]), (H, cps.POLICIES)):
        for frac in FRACS:
            for factor, protect in pols:
                rid = cps.run_id(q, frac, factor, protect, "lfu")
                out = RES / "runs" / rid
                if (out / "meta.json").exists():
                    continue
                t0 = time.time()
                run(q, out, frac=frac, factor=factor, protect=protect)
                print(f"{rid}: {time.time() - t0:.0f}s", flush=True)
    return True


def b1() -> bool:
    base = cps.mdir(M) / "base-wiki-c1024-n8.kld"
    d = cps.WORK / "tests" / "granite-additive"
    a = run(H, d / "b1_factor1", capacity=16, factor="1", base=base)
    b = run(H, d / "b1_lambda0", capacity=16, lam="0", base=base)
    r = same(a, b, drop_config=True)
    cb = counters(b)
    res = {"test": "lambda 0 is original routing (8 windows, 16 slots)", "comparison": r,
           "decode_biased": cb["decode_biased"], "decode_changed": cb["decode_changed"],
           "pass": r["equal"] and cb["decode_biased"] == 0 and cb["decode_changed"] == 0 and cb["decode_tokens"] > 0}
    (TESTS / "granite-additive-b1.json").write_text(json.dumps(res, indent=1))
    return res["pass"]


def b2() -> bool:
    base = cps.mdir(M) / "base-wiki-c1024-n2.kld"
    res = {"test": "exact replay of additive runs by the independent selector (2 windows, 16 slots)",
           "binary_sha256": hashes(), "llama_commit": cps.git_head(cps.LLAMA), "results": {}}
    ok = True
    for lam, protect in (("0.1", 2), ("0.3", 1), ("1", 1)):
        name = f"replay_granite_add{lam}_j{protect}_c16"
        d = run(H, cps.WORK / "tests" / "granite-additive" / name, capacity=16, lam=lam, protect=protect, base=base,
                trace=True)
        trace = cps.WORK / "traces" / f"{name}.bin"
        r = subprocess.run([sys.executable, str(Path(__file__).parent / "replay_check.py"), str(trace), "--lambda", lam,
                            "--protect", str(protect), "--capacity", "16", "--policy", "lfu", "--n-prefill", "512"],
                           capture_output=True, text=True, check=True)
        rr = json.loads(r.stdout)
        stats = json.loads((d / "stats.json").read_text())
        rr["instrument_token_counts_consistent"] = stats.get("token_counts_consistent")
        inst = {str(layer["layer"]): layer["logit_range_mean"] for layer in stats["layers"]}
        rr["range_mean_equal"] = inst == rr["logit_range_mean_by_layer"]
        rr["range_mean_min_max"] = [min(inst.values()), max(inst.values())]
        del rr["logit_range_mean_by_layer"]
        good = (rr["exact"] and rr["range_mean_equal"] and rr["instrument_token_counts_consistent"]
                and rr["biased_records"] > 0 and rr["changed_records"] > 0)
        ok = ok and good
        res["results"][f"lambda{lam}_j{protect}_c16"] = rr
        print(name, "exact" if good else f"MISMATCH {rr}", rr["records"], flush=True)
        trace.unlink()
    res["pass"] = ok
    (TESTS / "granite-additive-b2.json").write_text(json.dumps(res, indent=1))
    return ok


def b3() -> bool:
    d = run(H, cps.WORK / "tests" / "granite-additive" / "b3_full_seeded_lambda0.3", capacity=64, lam="0.3", seed="full",
            base=cps.mdir(M) / "base-wiki-c1024-n2.kld")
    c = counters(d)
    res = {"test": "full capacity, seeded resident, lambda 0.3", "counters": c,
           "zero_misses": c["prefill_misses"] == 0 and c["decode_misses"] == 0,
           "zero_changed": c["decode_changed"] == 0 and c["decode_biased"] == 0}
    res["pass"] = res["zero_misses"] and res["zero_changed"] and c["decode_tokens"] > 0
    (TESTS / "granite-additive-b3.json").write_text(json.dumps(res, indent=1))
    return res["pass"]


def grid() -> bool:
    for frac in FRACS:
        for protect in PROTECTS:
            for lam in LAMBDAS:
                out = RES / "runs" / add_id(H, frac, lam, protect)
                if (out / "meta.json").exists():
                    continue
                t0 = time.time()
                run(H, out, frac=frac, lam=lam, protect=protect)
                print(f"{out.name}: {time.time() - t0:.0f}s", flush=True)
    return len([d for d in (RES / "runs").iterdir() if "__add" in d.name]) == len(FRACS) * len(PROTECTS) * len(LAMBDAS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["b0", "reference", "b1", "b2", "b3", "grid"])
    a = ap.parse_args()
    TESTS.mkdir(parents=True, exist_ok=True)
    ok = {"b0": b0, "reference": reference, "b1": b1, "b2": b2, "b3": b3, "grid": grid}[a.what]()
    print(f"{a.what}: {'pass' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
