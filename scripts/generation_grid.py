#!/usr/bin/env python3
"""Free-running evaluation on Qwen3.8 (Amendment 3): run llama-cps-generate per task and configuration.

Configurations (fixed by Amendment 3), all through the instrument path, batch 1, a cold virtual cache per question,
decaying LFU halved every 128 touches:
- q4k_112_4x1:  Q4_K,   112 slots, Cache-Prior x4, protect 1   (primary)
- q2_223_orig:  Q2 mix, 223 slots, original routing            (primary)
- q2_223_2x2:   Q2 mix, 223 slots, Cache-Prior x2, protect 2   (secondary: the reference configuration)
- q4k_512_orig: Q4_K,   512 slots (all resident), original     (secondary: the ceiling)

Per run: results/qwen38-generation/<task>/<config>/{generations.jsonl, counters.jsonl, meta.json, driver.log}.
The driver appends one line per question and skips questions already written, so a run resumes where it stopped.
Per-question instrument stats are written to work/ and compacted into counters.jsonl when the run ends.

Usage: generation_grid.py <task> <config> [...]      (task: gsm8k | humaneval)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

LLAMA = Path.home() / "gitrepos" / "llama.cpp"
BIN = LLAMA / "build-cps-gen" / "bin" / "llama-cps-generate"
MODELS = {"q2mix": cps.WORK / "models" / "qwen38" / "exps-q2mix.gguf",
          "q4_k": cps.WORK / "models" / "qwen38" / "exps-q4_k.gguf"}
PROMPTS = cps.WORK / "generation" / "prompts"
RES = cps.ROOT / "results" / "qwen38-generation"
STATS = cps.WORK / "generation" / "stats"
MAX_GEN = {"gsm8k": 1024, "humaneval": 768}
STOP = "248046,248044"  # <|im_end|>, <|endoftext|>
CONFIGS = {
    "q4k_112_4x1": ("q4_k", {"LLAMA_CPS_FACTOR": "4", "LLAMA_CPS_PROTECT": "1", "LLAMA_CPS_CAPACITY": "112"}),
    "q2_223_orig": ("q2mix", {"LLAMA_CPS_FACTOR": "1", "LLAMA_CPS_PROTECT": "2", "LLAMA_CPS_CAPACITY": "223"}),
    "q2_223_2x2": ("q2mix", {"LLAMA_CPS_FACTOR": "2", "LLAMA_CPS_PROTECT": "2", "LLAMA_CPS_CAPACITY": "223"}),
    "q4k_512_orig": ("q4_k", {"LLAMA_CPS_FACTOR": "1", "LLAMA_CPS_PROTECT": "2", "LLAMA_CPS_CAPACITY": "512"}),
}
COMMON = {"LLAMA_CPS": "1", "LLAMA_CPS_POLICY": "lfu", "LLAMA_CPS_LFU_HALVE": "128", "LLAMA_CPS_SEED": "cold"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip().endswith("}")]


def compact(stats_dir: Path, gens: list[dict]) -> list[dict]:
    """Per-question counters summed over MoE layers, with the per-question phase checks."""
    rows = []
    for g in gens:
        f = stats_dir / f"{g['id']}.json"
        s = json.loads(f.read_text())
        L = s["layers"]
        pre = {lay["prefill"]["tokens"] for lay in L}
        dec = {lay["decode"]["tokens"] for lay in L}
        want_dec = g["n_gen"] if g["stop"] == "eog" else g["n_gen"] - 1
        row = {"id": g["id"], "consistent": bool(s["token_counts_consistent"]),
               "prefill_tokens": sorted(pre), "decode_tokens": sorted(dec),
               "phase_ok": pre == {g["n_prompt"]} and dec == {want_dec}}
        for ph in ("prefill", "decode"):
            for k in ("accesses", "misses", "bytes", "changed", "biased"):
                row[f"{ph}_{k}"] = sum(lay[ph][k] for lay in L)
        row["layers"] = len(L)
        rows.append(row)
    return rows


def run(task: str, config: str, out: Path, stats_dir: Path, env_over: dict | None = None, limit: int | None = None,
        instrument: bool = True, extra: list[str] | None = None) -> dict:
    """Run (or resume) one configuration on one task; returns meta. env_over replaces or adds instrument variables."""
    model, cfg_env = CONFIGS[config]
    out.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)
    env = {**COMMON, **cfg_env, **(env_over or {})} if instrument else {}
    prompts = PROMPTS / f"{task}.tsv"
    cmd = [str(BIN), "-m", str(MODELS[model]), "-p", str(prompts), "-o", str(out / "generations.jsonl"),
           "--max-gen", str(MAX_GEN[task]), "--stop", STOP, "-c", "4096", "-ngl", "99"]
    if instrument:
        cmd += ["--stats-dir", str(stats_dir)]
    if limit:
        cmd += ["--limit", str(limit)]
    cmd += extra or []
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_CPS")}
    t0 = time.time()
    with open(out / "driver.log", "a") as log:
        log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} env {json.dumps(env)}\n# cmd {' '.join(cmd)}\n")
        log.flush()
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env={**base_env, **env}).returncode
    dt = time.time() - t0
    if rc != 0:
        raise SystemExit(f"{task}/{config}: llama-cps-generate failed ({rc}), see {out / 'driver.log'}")
    gens = read_jsonl(out / "generations.jsonl")
    if instrument:
        # questions compacted in an earlier session keep their rows; their stats files are gone
        have = {r["id"]: r for r in read_jsonl(out / "counters.jsonl")}
        new = {r["id"]: r for r in compact(stats_dir, [g for g in gens if g["id"] not in have])}
        rows = [have.get(g["id"]) or new[g["id"]] for g in gens]
        (out / "counters.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta_p = out / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"sessions": []}
    meta.update({"task": task, "config": config, "model": str(MODELS[model].relative_to(cps.ROOT)),
                 "model_bytes": MODELS[model].stat().st_size, "env": env, "cmd": cmd, "instrument": instrument,
                 "binary": str(BIN), "binary_sha256": sha256(BIN), "llama_cpp_head": git_head(LLAMA),
                 "study_head": git_head(cps.ROOT), "prompt_file_sha256": sha256(prompts), "max_gen": MAX_GEN[task],
                 "questions": len(gens)})
    meta["sessions"].append({"end": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(dt, 1)})
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main():
    task, configs = sys.argv[1], sys.argv[2:]
    for c in configs:
        out = RES / task / c
        m = run(task, c, out, STATS / task / c)
        n_rows = len(read_jsonl(out / "counters.jsonl"))
        bad = [r["id"] for r in read_jsonl(out / "counters.jsonl") if not (r["consistent"] and r["phase_ok"])]
        if bad:
            raise SystemExit(f"{task}/{c}: phase check failed on {len(bad)} questions, e.g. {bad[:3]}")
        # stats files are compacted into counters.jsonl; remove them (created by this run)
        for f in (STATS / task / c).glob("*.json"):
            f.unlink()
        print(f"{task}/{c}: {m['questions']} questions, {n_rows} counter rows, {m['sessions'][-1]['seconds']} s",
              flush=True)


if __name__ == "__main__":
    main()
