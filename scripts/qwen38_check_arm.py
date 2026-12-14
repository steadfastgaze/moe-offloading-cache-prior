#!/usr/bin/env python3
"""Integrity check of a Qwen3.8 arm built by qwen38_build_arm.py.

1. The file parses; every routed-expert tensor has the requested type and the base file's shape.
2. Every kept tensor is byte-identical to the base at the same offset (first and last MiB of each, the whole tensor
   when it is smaller), including the n-gram table.
3. Every appended expert tensor hashes to what the build recorded when it quantised it.
4. llama-perplexity loads the file and runs two chunks.

Usage: qwen38_check_arm.py --arm work/models/qwen38/exps-q4_k.gguf --type q4_k --out results/tests/qwen38-q4_k-arm.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "gitrepos" / "llama.cpp" / "gguf-py"))
sys.path.insert(0, str(Path(__file__).parent))
import gguf  # noqa: E402
import cps  # noqa: E402
from qwen38_build_arm import BASE, expert_tensor_names  # noqa: E402


def sample(path: Path, off: int, n: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--type", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arm, t = Path(a.arm), gguf.GGMLQuantizationType[a.type.upper()]
    base, new = gguf.GGUFReader(str(BASE), "r"), gguf.GGUFReader(str(arm), "r")
    experts = expert_tensor_names()
    bt = {x.name: x for x in base.tensors}
    res = {"arm": str(arm), "type": a.type, "tensors": len(new.tensors), "expert_tensors": 0, "kept_tensors": 0,
           "type_mismatch": [], "shape_mismatch": [], "kept_bytes_differ": [], "offset_moved": [], "hash_mismatch": []}
    prog = json.loads(arm.with_suffix(".progress.json").read_text())
    want = {k: v for layer in prog.values() for k, v in layer.items()}
    MiB = 1 << 20
    for x in new.tensors:
        b = bt[x.name]
        if list(x.shape) != list(b.shape):
            res["shape_mismatch"].append(x.name)
        if x.name in experts:
            res["expert_tensors"] += 1
            if x.tensor_type != t:
                res["type_mismatch"].append(x.name)
            h = hashlib.sha256(np.asarray(x.data).tobytes()).hexdigest()
            if want.get(x.name) != h:
                res["hash_mismatch"].append(x.name)
        else:
            res["kept_tensors"] += 1
            if x.tensor_type != b.tensor_type:
                res["type_mismatch"].append(x.name)
            if int(x.data_offset) != int(b.data_offset):
                res["offset_moved"].append(x.name)
            n = int(x.n_bytes)
            spans = [(0, n)] if n <= 2 * MiB else [(0, MiB), (n - MiB, MiB)]
            for off, ln in spans:
                if sample(arm, int(x.data_offset) + off, ln) != sample(BASE, int(b.data_offset) + off, ln):
                    res["kept_bytes_differ"].append(x.name)
                    break
    log = cps.WORK / "logs" / f"check-{arm.stem}.log"
    r = subprocess.run([str(cps.BIN_CPS / "llama-perplexity"), "-m", str(arm), "-f", str(cps.WIKI / "wiki.test.raw"),
                        "-c", "1024", "-b", "1024", "--chunks", "2", "-ngl", "99", "--no-warmup"],
                       capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    import re
    m = re.search(r"Final estimate: PPL = ([\d.]+)", r.stdout + r.stderr)
    res["perplexity_2_chunks"] = float(m.group(1)) if m else None
    res["loads_and_runs"] = r.returncode == 0 and m is not None
    res["pass"] = (res["loads_and_runs"] and res["expert_tensors"] == 144 and not res["type_mismatch"]
                   and not res["shape_mismatch"] and not res["kept_bytes_differ"] and not res["offset_moved"]
                   and not res["hash_mismatch"] and len(want) == 144)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
