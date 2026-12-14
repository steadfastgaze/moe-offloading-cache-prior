#!/usr/bin/env python3
"""Driver for the cache-prior vs quantisation study.

Every step records the exact command, binary and inputs next to its outputs.
Large payloads (models, reference logits, per-token KLD) live under work/;
small results (per-chunk sums, counters, summaries) under results/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
LLAMA = Path.home() / "gitrepos" / "llama.cpp"
BIN_CPS = LLAMA / "build-cps" / "bin"
BIN_STOCK = LLAMA / "build-stock" / "bin"
WIKI = WORK / "data" / "wikitext-2-raw"

# bytes per block and weights per block of the ggml types used for routed experts
TYPE_BLOCK = {
    "bf16": (2, 1), "q8_0": (34, 32), "q6_k": (210, 256), "q5_k": (176, 256), "q4_k": (144, 256),
    "iq4_xs": (136, 256), "q3_k": (110, 256), "iq3_s": (110, 256), "iq3_xxs": (98, 256),
    "q2_k": (84, 256), "iq2_s": (82, 256), "iq2_xs": (74, 256), "iq2_xxs": (66, 256),
    # Qwen3.8's shipped 2-bit mix (IQ2_XXS gate/up, Q2_K down padded to 768): bytes per expert over padded params
    "q2mix": (1490310, 5242880),
}

MODELS = {
    "olmoe": {
        "hf": "allenai/OLMoE-1B-7B-0125-Instruct",
        "revision": "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
        "n_expert": 64, "k": 8,
        "params_per_expert": 3 * 2048 * 1024,
    },
    "qwen36": {
        "hf": "Qwen/Qwen3.6-35B-A3B",
        "revision": "995ad96eacd98c81ed38be0c5b274b04031597b0",
        "n_expert": 256, "k": 8,
        "params_per_expert": 3 * 2048 * 512,
        # blk.40 is the multi-token-prediction layer: not run in inference, so the imatrix has no data for it;
        # only the 40 inference layers' routed experts are quantised to the arm type
        "expert_regex": r"^blk\.([0-9]|[1-3][0-9])\.ffn_.*_exps",
    },
    "granite": {
        "hf": "ibm-granite/granite-4.0-h-tiny", "arch": "granitehybrid",
        "revision": "791e0d3d28c86e106c9b6e0b4cecdee0375b6124",
        "n_expert": 64, "k": 6,
        "params_per_expert": 3 * 1536 * 512,
    },
    # same-weights comparison with MoEspresso (H5): a Q2 GGUF written for another engine (IQ2_XXS gate/up,
    # Q2_K down zero-padded 640 -> 768), loaded with the shims in llama.cpp 4cc467138 and 4acf944eb
    "qwen38": {
        "hf": "Qwen/Qwen3.8-Flash-Next", "arch": "qwen4exp",
        "revision": "de4b8e4d43b917e7706784d8bb445c9af86a3540",
        "n_expert": 512, "k": 10,
        # the down projection is stored zero-padded 640 -> 768 in every arm, so budgets count the padded bytes
        "params_per_expert": 2 * 2560 * 640 + 2560 * 768,
    },
    # sigmoid routers with a load-balancing bias: the instrument ranks resident experts by f * sigmoid + bias
    "trinity": {
        "hf": "arcee-ai/Trinity-Nano-Preview", "arch": "afmoe",
        "revision": "b576b32b8bba7f5218312c9509e494537f8d282d",
        "n_expert": 128, "k": 8,
        "params_per_expert": 3 * 1024 * 256,
    },
    "lfm2": {
        "hf": "LiquidAI/LFM2-8B-A1B", "arch": "lfm2moe",
        "revision": "7ed1404fdf502a5446c1b67d4fe1533158d6f2ad",
        "n_expert": 32, "k": 4,
        "params_per_expert": 3 * 2048 * 1792,
    },
}


def run(cmd: list[str], log: Path, env: dict | None = None) -> float:
    log.parent.mkdir(parents=True, exist_ok=True)
    full_env = dict(os.environ)
    full_env.update(env or {})
    t0 = time.time()
    with open(log, "w") as f:
        f.write("# env " + json.dumps(env or {}) + "\n# cmd " + " ".join(cmd) + "\n")
        f.flush()
        res = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=full_env)
    dt = time.time() - t0
    if res.returncode != 0:
        raise SystemExit(f"command failed ({res.returncode}), see {log}")
    return dt


def git_head(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def mdir(model: str) -> Path:
    return WORK / "models" / model


def expert_bytes(model: str, qtype: str) -> float:
    b, n = TYPE_BLOCK[qtype]
    return MODELS[model]["params_per_expert"] * b / n


def slots(model: str, qtype: str, frac: float, ref_type: str = "q4_k") -> int | None:
    """Expert slots per layer that fit the budget; None if fewer than the experts used per token."""
    m = MODELS[model]
    budget = frac * m["n_expert"] * expert_bytes(model, ref_type)
    n = min(m["n_expert"], int(math.floor(budget / expert_bytes(model, qtype) + 1e-9)))
    return n if n >= m["k"] else None


# ---------------------------------------------------------------- preparation

def cmd_convert(a):
    from huggingface_hub import snapshot_download
    m = MODELS[a.model]
    src = snapshot_download(m["hf"], revision=m["revision"])
    out = mdir(a.model) / "bf16.gguf"
    run([sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), src, "--outtype", "bf16", "--outfile", str(out)],
        mdir(a.model) / "convert.log")
    print(out)


def cmd_imatrix(a):
    d = mdir(a.model)
    run([str(BIN_STOCK / "llama-imatrix"), "-m", str(d / "bf16.gguf"), "-f", str(WIKI / "wiki.train.raw"),
         "-o", str(d / "imatrix.gguf"), "-c", "512", "--chunks", str(a.chunks), "-ngl", "99"],
        d / "imatrix.log")


def cmd_quantize(a):
    d = mdir(a.model)
    for q in a.types:
        out = d / f"exps-{q}.gguf"
        if out.exists() and not a.force:
            print("exists", out)
            continue
        cmd = [str(BIN_STOCK / "llama-quantize"), "--imatrix", str(d / "imatrix.gguf"),
               "--output-tensor-type", "q8_0", "--token-embedding-type", "q8_0"]
        if q != "q8_0":
            cmd += ["--tensor-type", f"{MODELS[a.model].get('expert_regex', '_exps')}={q}"]
        cmd += [str(d / "bf16.gguf"), str(out), "q8_0"]
        log = d / f"quantize-{q}.log"
        run(cmd, log)
        text = log.read_text(errors="replace")
        if "required fallback quantization" in text:
            raise SystemExit(f"{q}: llama-quantize used fallback types, see {log}")
        print("ok", out)


def cmd_base(a):
    d = mdir(a.model)
    out = d / f"base-{a.corpus}-c{a.ctx}{a.suffix}.kld"
    corpus = {"wiki": WIKI / "wiki.test.raw"}[a.corpus]
    run([str(BIN_STOCK / "llama-perplexity"), "-m", str(d / "bf16.gguf"), "-f", str(corpus), "-c", str(a.ctx),
         "-b", str(a.ctx), "--chunks", str(a.chunks), "--kl-divergence-base", str(out), "-ngl", "99", "--no-warmup"],
        d / f"base-{a.corpus}-c{a.ctx}{a.suffix}.log")
    print(out)


# ---------------------------------------------------------------- measurement

def run_id(q, frac, factor, protect, policy, extra=""):
    f = "inf" if factor == "inf" else f"{float(factor):g}"
    return f"{q}__m{frac:g}__a{f}_j{protect}__{policy}{extra}"


def kld_run(model, corpus, ctx, q, *, frac=None, capacity=None, factor="1", protect=2, policy="lfu",
            out_dir: Path, binary=BIN_CPS, cps=True, ubatch=None, trace=False, seed="cold", extra_env=None,
            base: Path | None = None, extra_args: list[str] | None = None):
    d = mdir(model)
    base = base or d / f"base-{corpus}-c{ctx}.kld"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {}
    if cps:
        cap = capacity if capacity is not None else slots(model, q, frac)
        env.update({"LLAMA_CPS": "1", "LLAMA_CPS_FACTOR": str(factor), "LLAMA_CPS_PROTECT": str(protect),
                    "LLAMA_CPS_CAPACITY": str(cap), "LLAMA_CPS_POLICY": policy, "LLAMA_CPS_SEED": seed,
                    "LLAMA_CPS_STATS": str(out_dir / "stats.json")})
        if trace:
            env["LLAMA_CPS_TRACE"] = str(WORK / "traces" / (out_dir.name + ".bin"))
            (WORK / "traces").mkdir(parents=True, exist_ok=True)
    env["LLAMA_CPS_KLD_DUMP"] = str(WORK / "kld" / model / (out_dir.name + ".json"))
    (WORK / "kld" / model).mkdir(parents=True, exist_ok=True)
    env.update(extra_env or {})
    cmd = [str(binary / "llama-perplexity"), "-m", str(d / f"exps-{q}.gguf"),
           "--kl-divergence-base", str(base), "--kl-divergence",
           "-c", str(ctx), "-b", str(ctx), "-ub", str(ubatch or ctx), "-ngl", "99", "--no-warmup"] + (extra_args or [])
    dt = run(cmd, out_dir / "perplexity.log", env)
    meta = {"model": model, "corpus": corpus, "ctx": ctx, "quant": q, "frac": frac, "factor": str(factor),
            "protect": protect, "policy": policy, "seed": seed, "env": env, "cmd": cmd, "seconds": round(dt, 1),
            "llama_commit": git_head(LLAMA), "binary": str(binary)}
    if cps:
        meta["capacity"] = int(env["LLAMA_CPS_CAPACITY"])
    kd = Path(env["LLAMA_CPS_KLD_DUMP"])
    if kd.exists():
        (out_dir / "kld.json").write_bytes(kd.read_bytes())
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return out_dir


POLICIES = [("1", 2), ("1.5", 2), ("2", 2), ("4", 2), ("2", 1), ("4", 1), ("inf", 1)]


def cmd_grid(a):
    res = ROOT / "results" / a.tag / "runs"
    for q in a.types:
        for frac in a.fracs:
            if slots(a.model, q, frac) is None:
                print(f"{q} at budget {frac:g}: infeasible (fewer slots than experts per token), skipped", flush=True)
                continue
            pols = [(f, int(j)) for f, j in (x.split(":") for x in a.policies)] if a.policies else POLICIES
            for factor, protect in pols:
                rid = run_id(q, frac, factor, protect, a.policy)
                out = res / rid
                if (out / "meta.json").exists():
                    continue
                t0 = time.time()
                kld_run(a.model, a.corpus, a.ctx, q, frac=frac, factor=factor, protect=protect, policy=a.policy,
                        out_dir=out)
                print(f"{rid}: {time.time() - t0:.0f}s", flush=True)


def cmd_topk(a):
    """Cache-unaware baseline: original routing with top-k reduced by --override-kv, traffic counted at each budget."""
    m = MODELS[a.model]
    res = ROOT / "results" / a.tag / "runs"
    for q in a.types:
        for frac in a.fracs:
            for drop in a.drops:
                k = m["k"] - drop
                cap = slots(a.model, q, frac)
                if cap is None or cap < k:
                    print(f"{q} at budget {frac:g}: infeasible, skipped", flush=True)
                    continue
                out = res / run_id(q, frac, "1", 2, a.policy, f"__topk{k}")
                if (out / "meta.json").exists():
                    continue
                t0 = time.time()
                kld_run(a.model, a.corpus, a.ctx, q, capacity=cap, factor="1", protect=2, policy=a.policy, out_dir=out,
                        extra_args=["--override-kv", f"{m['arch']}.expert_used_count=int:{k}"])
                meta = json.loads((out / "meta.json").read_text())
                meta.update({"frac": frac, "topk": k})
                (out / "meta.json").write_text(json.dumps(meta, indent=1))
                print(f"{out.name}: {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("convert"); s.add_argument("model"); s.set_defaults(fn=cmd_convert)
    s = sub.add_parser("imatrix"); s.add_argument("model"); s.add_argument("--chunks", type=int, default=200); s.set_defaults(fn=cmd_imatrix)
    s = sub.add_parser("quantize"); s.add_argument("model"); s.add_argument("types", nargs="+"); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_quantize)
    s = sub.add_parser("base"); s.add_argument("model"); s.add_argument("--corpus", default="wiki"); s.add_argument("--ctx", type=int, default=1024); s.add_argument("--chunks", type=int, default=160); s.add_argument("--suffix", default=""); s.set_defaults(fn=cmd_base)
    s = sub.add_parser("grid"); s.add_argument("model"); s.add_argument("--tag", required=True); s.add_argument("--types", nargs="+", required=True)
    s.add_argument("--fracs", nargs="+", type=float, default=[0.25, 0.5]); s.add_argument("--policy", default="lfu")
    s.add_argument("--policies", nargs="*", help="factor:protect pairs, e.g. 1:2 2:2 inf:1 (default: all)")
    s.add_argument("--corpus", default="wiki"); s.add_argument("--ctx", type=int, default=1024); s.set_defaults(fn=cmd_grid)
    s = sub.add_parser("topk"); s.add_argument("model"); s.add_argument("--tag", required=True); s.add_argument("--types", nargs="+", required=True)
    s.add_argument("--fracs", nargs="+", type=float, required=True); s.add_argument("--drops", nargs="+", type=int, default=[1, 2])
    s.add_argument("--policy", default="lfu"); s.add_argument("--corpus", default="wiki"); s.add_argument("--ctx", type=int, default=1024)
    s.set_defaults(fn=cmd_topk)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
