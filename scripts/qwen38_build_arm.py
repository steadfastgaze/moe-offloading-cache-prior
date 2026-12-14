#!/usr/bin/env python3
"""Build a Qwen3.8-Flash-Next GGUF whose routed experts are re-quantised to a mainline ggml type, without ever
holding the 335 GB BF16 model as a GGUF.

The base is antirez's Q2 GGUF (the file both MoEspresso and the study's llama.cpp load). The new file is an APFS
clone of it: every non-expert tensor (dense layers, token embeddings, the 95 GiB n-gram table, the MTP layer) stays
in place and shares its blocks with the base, and the 48 layers of routed experts are re-quantised from the released
BF16 safetensors and appended at the end. The header lists the kept tensors in file order, then the new ones, so the
only irregularity is the aligned gaps where the old experts were (accepted by the study's llama.cpp and by MoEspresso,
which already reads such a gap in the base file).

Per layer: a temporary BF16 GGUF with just that layer's three expert tensors (gate/up split from the fused HF tensor;
down zero-padded 640 -> 768 so that 256-block types apply, as in the base file) and the base file's metadata;
llama-quantize with the teacher-derived imatrix (qwen38_imatrix.py); the result appended to the output.

Usage: qwen38_build_arm.py --type q4_k --out work/models/qwen38/exps-q4_k.gguf [--layers 0 1 ...] [--only-layers]
Resumable: a layer whose bytes are already recorded in <out>.progress.json is skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "gitrepos" / "llama.cpp" / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as T  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "work" / "models" / "qwen38" / "exps-q2mix.gguf"
IMATRIX = ROOT / "work" / "models" / "qwen38" / "imatrix-teacher.gguf"
SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/snapshots/"
            "de4b8e4d43b917e7706784d8bb445c9af86a3540")
QUANTIZE = Path.home() / "gitrepos" / "llama.cpp" / "build-cps" / "bin" / "llama-quantize"  # study branch: loads the base metadata
N_LAYER, N_EXPERT, N_EMBD, N_FF, N_FF_PAD = 48, 512, 2560, 640, 768
ALIGN = 32
EXPERT_NAMES = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def expert_tensor_names():
    return {f"blk.{il}.{n}.weight" for il in range(N_LAYER) for n in EXPERT_NAMES}


# ------------------------------------------------------------------ safetensors (BF16 bytes, no framework needed)

def st_tensor(name: str) -> np.ndarray:
    index = json.loads((SNAPSHOT / "model.safetensors.index.json").read_text())["weight_map"]
    shard = SNAPSHOT / index[name]
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    info = header[name]
    assert info["dtype"] == "BF16", info
    a, b = info["data_offsets"]
    mm = np.memmap(shard, dtype=np.uint16, mode="r", offset=8 + n + a, shape=((b - a) // 2,))
    return mm.reshape(info["shape"])


def layer_bf16_gguf(il: int, out: Path, reader: gguf.GGUFReader):
    """BF16 GGUF with the base file's metadata and one layer's routed experts (ggml shapes as in the base file)."""
    w = gguf.GGUFWriter(out, "qwen4exp")
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=sub)
    gu = st_tensor(f"model.language_model.layers.{il}.mlp.experts.gate_up_proj")  # [E, 2*ff, n_embd]
    dn = st_tensor(f"model.language_model.layers.{il}.mlp.experts.down_proj")     # [E, n_embd, ff]
    assert gu.shape == (N_EXPERT, 2 * N_FF, N_EMBD) and dn.shape == (N_EXPERT, N_EMBD, N_FF)
    gate = np.ascontiguousarray(gu[:, :N_FF, :])
    up = np.ascontiguousarray(gu[:, N_FF:, :])
    down = np.zeros((N_EXPERT, N_EMBD, N_FF_PAD), dtype=np.uint16)
    down[:, :, :N_FF] = dn
    for name, arr in (("ffn_gate_exps", gate), ("ffn_up_exps", up), ("ffn_down_exps", down)):
        w.add_tensor(f"blk.{il}.{name}.weight", arr, raw_dtype=T.BF16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def quantize_layer(il: int, qtype: str, tmp: Path, reader: gguf.GGUFReader) -> Path:
    bf = tmp / f"layer-{il:02d}.bf16.gguf"
    q = tmp / f"layer-{il:02d}.{qtype}.gguf"
    if not q.exists():
        layer_bf16_gguf(il, bf, reader)
        log = tmp / f"layer-{il:02d}.{qtype}.log"
        with open(log, "w") as f:
            r = subprocess.run([str(QUANTIZE), "--imatrix", str(IMATRIX), "--tensor-type", f"_exps={qtype}",
                                str(bf), str(q), "q8_0"], stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0 or "required fallback quantization" in log.read_text(errors="replace"):
            raise SystemExit(f"layer {il}: quantisation failed or used fallback types, see {log}")
        bf.unlink()
    return q


# ------------------------------------------------------------------ assembly

def plan(reader: gguf.GGUFReader, qtype: str):
    """Kept tensors in file order at their base offsets, then the new expert tensors appended after the file end."""
    t = gguf.GGMLQuantizationType[qtype.upper()]
    bs, ts = gguf.GGML_QUANT_SIZES[t]
    experts = expert_tensor_names()
    kept = sorted((x for x in reader.tensors if x.name not in experts), key=lambda x: x.data_offset)
    D = int(reader.data_offset)  # numpy uint32 in the reader: arithmetic must be in Python ints
    infos = [(x.name, [int(d) for d in x.shape], x.tensor_type, int(x.data_offset) - D) for x in kept]
    pos = int(kept[-1].data_offset) + int(kept[-1].n_bytes) - D
    assert pos % ALIGN == 0
    new = {}
    for il in range(N_LAYER):
        for name, shape in (("ffn_gate_exps", [N_EMBD, N_FF, N_EXPERT]), ("ffn_up_exps", [N_EMBD, N_FF, N_EXPERT]),
                            ("ffn_down_exps", [N_FF_PAD, N_EMBD, N_EXPERT])):
            n_bytes = int(np.prod(shape)) // bs * ts
            infos.append((f"blk.{il}.{name}.weight", shape, t, pos))
            new[f"blk.{il}.{name}.weight"] = (pos, n_bytes)
            pos += n_bytes
            pos = (pos + ALIGN - 1) // ALIGN * ALIGN
    return infos, new, pos


def write_header(out: Path, reader: gguf.GGUFReader, infos):
    """Rewrite the base header in place: identical metadata bytes, same tensors (same names and dims), new types and
    offsets. Every field is fixed-width except the names, which are unchanged, so the header keeps its size."""
    D = int(reader.data_offset)
    info_start = min(int(x.field.offset) for x in reader.tensors)
    with open(BASE, "rb") as f:
        head = bytearray(f.read(D))
    buf = bytearray(head[:info_start])
    for name, shape, t, off in infos:
        nb = name.encode()
        buf += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(shape))
        buf += b"".join(struct.pack("<Q", d) for d in shape)
        buf += struct.pack("<I", int(t)) + struct.pack("<Q", off)
    assert len(buf) <= D, (len(buf), D)
    buf += bytes(D - len(buf))
    with open(out, "r+b") as f:
        f.seek(0)
        f.write(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", nargs="*", type=int)
    ap.add_argument("--only-layers", action="store_true", help="quantise the layers and stop (no assembly)")
    a = ap.parse_args()
    out = Path(a.out)
    tmp = out.parent / f"tmp-{a.type}"
    tmp.mkdir(parents=True, exist_ok=True)
    reader = gguf.GGUFReader(str(BASE), "r")
    layers = a.layers if a.layers else list(range(N_LAYER))
    if a.only_layers:
        for il in layers:
            t0 = time.time()
            q = quantize_layer(il, a.type, tmp, reader)
            print(f"layer {il}: {q.stat().st_size / 2**30:.2f} GiB in {time.time() - t0:.0f}s", flush=True)
        return
    infos, new, end = plan(reader, a.type)
    D = int(reader.data_offset)
    prog = out.with_suffix(".progress.json")
    done = json.loads(prog.read_text()) if prog.exists() else {}
    if not out.exists():
        subprocess.run(["cp", "-c", str(BASE), str(out)], check=True)
        os.chmod(out, 0o644)  # the base is read-only in the HF cache; the clone is ours
        write_header(out, reader, infos)
        print(f"cloned base and wrote header; final size {(D + end) / 2**30:.1f} GiB", flush=True)
    for il in layers:
        if str(il) in done:
            continue
        t0 = time.time()
        q = quantize_layer(il, a.type, tmp, reader)
        qr = gguf.GGUFReader(str(q), "r")
        rec = {}
        with open(out, "r+b") as f:
            for x in qr.tensors:
                pos, n_bytes = new[x.name]
                assert x.n_bytes == n_bytes, (x.name, x.n_bytes, n_bytes)
                data = np.asarray(x.data).tobytes()
                f.seek(D + pos)
                f.write(data)
                rec[x.name] = hashlib.sha256(data).hexdigest()
        del qr
        q.unlink()
        done[str(il)] = rec
        prog.write_text(json.dumps(done, indent=1))
        print(f"layer {il}: appended in {time.time() - t0:.0f}s", flush=True)
    if all(str(il) in done for il in range(N_LAYER)):
        with open(out, "r+b") as f:
            f.truncate(D + end)
        print("complete", flush=True)


if __name__ == "__main__":
    main()
