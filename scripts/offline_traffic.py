#!/usr/bin/env python3
"""Offline cache simulation over an unbiased routing trace.

Original routing does not depend on residency, so one trace gives decode traffic for any capacity and eviction
policy. Policies: lfu (MoEspresso decaying LFU, as in the instrument), lru, belady (evict the resident expert
whose next use is farthest away; the current token's experts are never evicted). Per-layer caches, cold at
every stream, prefill tokens update residency, only decode misses are counted.

Usage: offline_traffic.py trace.bin --capacities 8 16 32 --bytes-per-expert 3538944 [--policies lfu lru belady]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_traces import read_trace  # noqa: E402


def simulate(demands, phases, n_expert, cap, policy, halve=128):
    """demands: [T, k] ids of one (stream, layer) in token order; returns decode misses."""
    T = len(demands)
    resident = np.zeros(n_expert, dtype=bool)
    freq = np.zeros(n_expert, dtype=np.int64)
    last = np.zeros(n_expert, dtype=np.int64)
    count, clock, misses = 0, 0, 0
    if policy == "belady":
        # next use of each expert after token t
        nxt = np.full((T + 1, n_expert), T + 1, dtype=np.int64)
        for t in range(T - 1, -1, -1):
            nxt[t] = nxt[t + 1]
            nxt[t, demands[t]] = t
    for t in range(T):
        demand = np.sort(demands[t])
        in_demand = np.zeros(n_expert, dtype=bool)
        in_demand[demand] = True
        for i in demand:
            if not resident[i]:
                if phases[t]:
                    misses += 1
                if count >= cap:
                    cand = np.flatnonzero(resident & ~in_demand)
                    if policy == "lfu":
                        v = cand[np.lexsort((last[cand], freq[cand]))[0]]
                    elif policy == "lru":
                        v = cand[np.argmin(last[cand])]
                    else:
                        v = cand[np.argmax(nxt[t + 1, cand])]
                    resident[v] = False
                    count -= 1
                resident[i] = True
                count += 1
            clock += 1
            freq[i] += 1
            last[i] = clock
            if policy == "lfu" and clock % halve == 0:
                freq >>= 1
    return misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--capacities", nargs="+", type=int, required=True)
    ap.add_argument("--bytes-per-expert", type=float, required=True)
    ap.add_argument("--policies", nargs="+", default=["lfu", "lru", "belady"])
    ap.add_argument("--n-expert", type=int, required=True)
    a = ap.parse_args()
    T = read_trace(a.trace)
    assert not T["biased"].any(), "offline traffic needs an unbiased trace"
    n_layers = len(np.unique(T["layer"]))
    groups = {}
    for key in np.unique(np.stack([T["stream"], T["layer"]], axis=1), axis=0):
        m = (T["stream"] == key[0]) & (T["layer"] == key[1])
        groups[tuple(key)] = (T["sel"][m].astype(np.int64), T["phase"][m].astype(bool))
    decode_tokens = sum(int(ph.sum()) for (s, l), (d, ph) in groups.items() if l == T["layer"].min())
    out = {"trace": a.trace, "decode_tokens": decode_tokens, "n_layers": n_layers, "results": []}
    for cap in a.capacities:
        for pol in a.policies:
            misses = sum(simulate(d, ph, a.n_expert, cap, pol) for d, ph in groups.values())
            out["results"].append({"capacity": cap, "policy": pol, "decode_misses": misses,
                                   "mib_per_token": misses * a.bytes_per_expert / decode_tokens / 2**20,
                                   "miss_rate": misses / (decode_tokens * n_layers * T["sel"].shape[1])})
            print(json.dumps(out["results"][-1]), flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
