#!/usr/bin/env python3
"""Compare two LLAMA_CPS traces of the same token streams (e.g. batched vs ubatch=1).

Reports how many (stream, layer, token) selections are identical, and for each (stream, layer) the first
divergence with the ranking gap of both runs at that point, so numerical near-ties can be told apart from
logic errors. Usage: compare_traces.py A.bin B.bin [--tie 1e-3]
"""

import argparse
import json
import sys

import numpy as np


def read_trace(path):
    with open(path, "rb") as f:
        magic, k = np.frombuffer(f.read(8), dtype="<u4")
        assert magic == 0x31535043, "not a CPS trace"
        k = int(k)
        rec = np.dtype([("layer", "<i4"), ("stream", "<i4"), ("ordinal", "<i4"), ("phase", "u1"), ("biased", "u1"),
                        ("n_miss", "u1"), ("pad", "u1"), ("gap", "<f4"), ("sel", "<i2", (k,)), ("orig", "<i2", (k,))])
        data = np.frombuffer(f.read(), dtype=rec)
    order = np.lexsort((data["ordinal"], data["layer"], data["stream"]))
    return data[order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tie", type=float, default=1e-3, help="ranking gap below which a divergence counts as a near-tie")
    args = ap.parse_args()
    A, B = read_trace(args.a), read_trace(args.b)
    if len(A) != len(B):
        sys.exit(f"record counts differ: {len(A)} vs {len(B)}")
    for f in ("layer", "stream", "ordinal", "phase"):
        if not np.array_equal(A[f], B[f]):
            sys.exit(f"field {f} differs: the traces do not cover the same tokens")
    same = np.all(A["sel"] == B["sel"], axis=1)
    keys = np.stack([A["stream"], A["layer"]], axis=1)
    groups = {}
    for i in np.flatnonzero(~same):
        key = (int(keys[i, 0]), int(keys[i, 1]))
        groups.setdefault(key, i)
    firsts = []
    for (stream, layer), i in sorted(groups.items()):
        firsts.append({"stream": stream, "layer": layer, "ordinal": int(A["ordinal"][i]), "phase": int(A["phase"][i]),
                       "gap_a": float(A["gap"][i]), "gap_b": float(B["gap"][i]),
                       "near_tie": bool(min(A["gap"][i], B["gap"][i]) < args.tie)})
    n_groups = len({(int(s), int(l)) for s, l in keys})
    out = {
        "records": int(len(A)),
        "identical": int(same.sum()),
        "identical_frac": float(same.mean()),
        "decode_identical_frac": float(same[A["phase"] == 1].mean()) if (A["phase"] == 1).any() else None,
        "stream_layers": n_groups,
        "stream_layers_diverged": len(firsts),
        "first_divergences_near_tie": sum(x["near_tie"] for x in firsts),
        "tie_threshold": args.tie,
        "selections_with_gap_below_threshold_frac": float(np.mean(np.minimum(A["gap"], B["gap"]) < args.tie)),
        "biased_frac_a": float(A["biased"].mean()),
        "first_divergences": firsts[:40],
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
