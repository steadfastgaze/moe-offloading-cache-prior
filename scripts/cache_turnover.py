#!/usr/bin/env python3
"""Cache turnover by decode position, from a CPS1 trace (selections and misses per routed token).

The instrument's per-layer cache is replayed offline from the recorded selections with an independent
implementation of the eviction policy (same rule as replay_check.Cache). The replay is checked record for record:
its misses must equal the instrument's. Per window, layer and decode position t it then measures:

- retained: the fraction of the cache resident at the first decode token that is still resident after token t;
- loads: experts loaded (misses) at token t;
- changed: routes that differ from the original top-k at token t (the substitutions).

Writes <run_dir>/turnover.npz (per-window curves, averaged over layers) and turnover.json (summary and check).
Usage: cache_turnover.py <trace.cps1> <run_dir>   (deletes the trace after an exact replay)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def read_trace1(path: Path):
    with open(path, "rb") as f:
        magic, k = np.frombuffer(f.read(8), dtype="<u4")
        assert magic == 0x31535043, "need a CPS1 trace (LLAMA_CPS_TRACE without probabilities)"
        k = int(k)
        dt = np.dtype([("layer", "<i4"), ("stream", "<i4"), ("ordinal", "<i4"), ("phase", "u1"), ("biased", "u1"),
                       ("n_miss", "u1"), ("pad", "u1"), ("gap", "<f4"), ("sel", "<i2", (k,)), ("orig", "<i2", (k,))])
        return np.frombuffer(f.read(), dtype=dt), k


class Cache:
    """replay_check.Cache with arrays: LFU evicts the least frequent, then least recent; LRU the least recent."""

    def __init__(self, n_expert, capacity, policy, halve):
        self.n, self.cap, self.policy, self.halve = n_expert, capacity, policy, halve
        self.reset()

    def reset(self):
        self.resident = np.zeros(self.n, bool)
        self.freq = np.zeros(self.n, np.int64)
        self.last = np.zeros(self.n, np.int64)
        self.count = 0
        self.clock = 0

    def access(self, sel):
        demand = sorted(int(x) for x in sel)
        dmask = np.zeros(self.n, bool)
        dmask[demand] = True
        misses = 0
        for i in demand:
            if not self.resident[i]:
                misses += 1
                if self.count >= self.cap:
                    cand = self.resident & ~dmask
                    if self.policy == "lfu":
                        key = np.where(cand, self.freq * (1 << 40) + self.last, np.iinfo(np.int64).max)
                    else:
                        key = np.where(cand, self.last, np.iinfo(np.int64).max)
                    v = int(key.argmin())
                    self.resident[v] = False
                    self.count -= 1
                self.resident[i] = True
                self.count += 1
            self.clock += 1
            self.freq[i] += 1
            self.last[i] = self.clock
            if self.policy == "lfu" and self.halve and self.clock % self.halve == 0:
                self.freq >>= 1
        return misses


def main():
    trace, run = Path(sys.argv[1]), Path(sys.argv[2])
    meta = json.loads((run / "meta.json").read_text())
    env = meta["env"]
    policy = "lru" if env["LLAMA_CPS_POLICY"] == "lru" else "lfu"
    halve = int(env.get("LLAMA_CPS_LFU_HALVE", 128))
    cap, ctx = int(env["LLAMA_CPS_CAPACITY"]), int(meta["ctx"])
    first = int(meta.get("first", ctx // 2))
    persistent = env.get("LLAMA_CPS_RESET") == "0"
    n_dec = ctx - first
    T, k = read_trace1(trace)
    n_expert = 512
    order = np.lexsort((T["ordinal"], T["stream"], T["layer"]))
    streams = np.unique(T["stream"])
    layers = np.unique(T["layer"])
    sidx = {int(s): i for i, s in enumerate(streams)}
    shape = (len(streams), len(layers), n_dec)
    retained, loads, changed = np.zeros(shape, np.float32), np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    bad, n_rec = 0, 0
    for li, layer in enumerate(layers):
        rows = T[order[T["layer"][order] == layer]]
        c = Cache(n_expert, cap, policy, halve)
        prev_stream, s0 = None, None
        for r in rows:
            st, o = int(r["stream"]), int(r["ordinal"])
            if st != prev_stream:
                if not persistent:
                    c.reset()
                prev_stream = st
            if o == first:
                s0 = c.resident.copy()
            m = c.access(r["sel"])
            n_rec += 1
            bad += m != int(r["n_miss"])
            if o >= first and o < ctx:
                t, w = o - first, sidx[st]
                retained[w, li, t] = (s0 & c.resident).sum() / max(1, s0.sum())
                loads[w, li, t] = m
                changed[w, li, t] = k - len(np.intersect1d(r["sel"], r["orig"]))
    # the last scored row is ctx - 2; the instrument also routes token ctx - 1
    out = {"records": n_rec, "miss_mismatches": int(bad), "exact": bad == 0, "policy": policy, "halve": halve,
           "capacity": cap, "first": first, "persistent": persistent, "windows": len(streams), "layers": len(layers),
           "retained_at": {str(t): float(retained[:, :, t].mean()) for t in (0, 15, 31, 63, 127, 255, n_dec - 2) if t < n_dec},
           "loads_per_token_layer": float(loads.mean()), "changed_per_token_layer": float(changed.mean())}
    np.savez_compressed(run / "turnover.npz", retained=retained.mean(1), loads=loads.mean(1), changed=changed.mean(1))
    (run / "turnover.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    if bad:
        sys.exit(f"{run.name}: replayed misses differ from the instrument's in {bad} records; trace kept")
    trace.unlink()  # the trace is regenerable and large; the curves above are what is kept


if __name__ == "__main__":
    main()
