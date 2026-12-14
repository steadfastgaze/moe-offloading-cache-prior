#!/usr/bin/env python3
"""llama.cpp importance matrix for Qwen3.8-Flash-Next's routed experts, from the author's released-BF16 teacher
calibration capture (qwen38-multicorpus-v1). Only its train partition carries calibration statistics: the spine windows
(calibration_datav5 and technical) and the tool-calling train histories, 434,176 tokens. Its held-out windows
(wikitext-2 test, c4, code, spine, tool test) carry none, so the evaluation text contributes nothing.

Per expert the teacher stored the per-channel sum of squared inputs and the activation count, which is exactly what
llama-imatrix accumulates for MUL_MAT_ID. Experts the calibration never routed to get the layer's mean (the author's
same-layer-mean fallback). The down projection is padded 640 -> 768 for 256-block quant types; the padded channels
take the expert's mean over its real channels (the weights there are zero, so the value only has to be finite).

Usage: qwen38_imatrix.py <teacher_work/layers> --out work/models/qwen38/imatrix-teacher.gguf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "gitrepos" / "llama.cpp" / "gguf-py"))
import gguf  # noqa: E402

N_LAYER, N_EXPERT, N_EMBD, N_FF, N_FF_PAD = 48, 512, 2560, 640, 768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layers_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-size", type=int, default=512)
    a = ap.parse_args()
    w = gguf.GGUFWriter(a.out, "qwen4exp")
    w.add_type("imatrix")
    w.add_string("imatrix.datasets.note", "released-BF16 teacher calibration capture qwen38-multicorpus-v1 (author's); "
                 "sums over route-active tokens per expert")
    total_tokens, zero_total = 0, 0
    for il in range(N_LAYER):
        z = np.load(Path(a.layers_dir) / f"layer-{il:02d}.npz")
        gu, dn = z["gate_up_in_sum2"].astype(np.float64), z["down_in_sum2"].astype(np.float64)
        gc, dc = z["gate_up_count"].astype(np.float64), z["down_count"].astype(np.float64)
        assert gu.shape == (N_EXPERT, N_EMBD) and dn.shape == (N_EXPERT, N_FF) and (gc == dc).all()
        if il == 0:
            total_tokens = int(gc.sum() / 10)  # top-10 routing: every token touches 10 experts
        zero = gc == 0
        zero_total += int(zero.sum())
        if zero.any():
            # same-layer mean of the normalised statistics, with count 1
            gu[zero] = (gu[~zero] / gc[~zero, None]).mean(axis=0)
            dn[zero] = (dn[~zero] / dc[~zero, None]).mean(axis=0)
            gc[zero] = dc[zero] = 1.0
        dn_pad = np.concatenate([dn, np.repeat(dn.mean(axis=1, keepdims=True), N_FF_PAD - N_FF, axis=1)], axis=1)
        assert np.isfinite(gu).all() and np.isfinite(dn_pad).all() and (gu > 0).all() and (dn_pad > 0).all()
        for name, sums, counts in (("ffn_gate_exps", gu, gc), ("ffn_up_exps", gu, gc), ("ffn_down_exps", dn_pad, dc)):
            w.add_tensor(f"blk.{il}.{name}.weight.in_sum2", sums.astype(np.float32))
            w.add_tensor(f"blk.{il}.{name}.weight.counts", counts.astype(np.float32).reshape(N_EXPERT, 1))
    w.add_uint32("imatrix.chunk_count", max(1, total_tokens // a.chunk_size))
    w.add_uint32("imatrix.chunk_size", a.chunk_size)
    w.add_array("imatrix.datasets", ["qwen38-multicorpus-v1 (teacher calibration capture)"])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: {N_LAYER} layers, {total_tokens} calibration tokens, {zero_total} zero-count expert cells filled")


if __name__ == "__main__":
    main()
