#!/usr/bin/env python3
"""Exact replay of a CPS2 trace with an independent implementation of the selector and the caches.

The batched teacher-forced run records, for every (stream, layer, token), the selection scores it saw and the
experts it chose. Under per-layer caches, decode semantics require that each layer processes its tokens in
stream order against its own cache. This script replays every layer sequentially from the recorded scores and
checks that selection, misses, bias activation and phase match the instrument record for record.

Usage: replay_check.py trace.bin --factor 2 --protect 1 --capacity 16 [--policy lfu] [--n-prefill 512] [--persistent]
       replay_check.py trace.bin --lambda 0.2 --protect 1 --capacity 16   (additive rule, softmax routers)

Additive rule (Skliar et al., arXiv:2412.00099, eq. 9): a resident expert's routing logit gets lambda times the layer's
logit range (max - min), a running mean over every token the layer has routed so far, this one included, and never
reset. On softmax probabilities that is the factor exp(lambda * mean range), recomputed here from the recorded scores.
"""

import argparse
import json
import math

import numpy as np

FLT_MIN, FLT_MAX = 1.1754943508222875e-38, 3.4028234663852886e+38


def read_trace2(path):
    """CPS2: selection scores per record; CPS3 (sigmoid routers with a bias): scores, affinities and biases."""
    with open(path, "rb") as f:
        magic, k, n_expert = np.frombuffer(f.read(12), dtype="<u4")
        assert magic in (0x32535043, 0x33535043), "need a CPS2/CPS3 trace (LLAMA_CPS_TRACE_PROBS=1)"
        k, n_expert = int(k), int(n_expert)
        fields = [("layer", "<i4"), ("stream", "<i4"), ("ordinal", "<i4"), ("phase", "u1"), ("biased", "u1"),
                  ("n_miss", "u1"), ("pad", "u1"), ("gap", "<f4"), ("sel", "<i2", (k,)), ("orig", "<i2", (k,)),
                  ("p", "<f4", (n_expert,))]
        if magic == 0x33535043:
            fields += [("aff", "<f4", (n_expert,)), ("lbias", "<f4", (n_expert,))]
        return np.frombuffer(f.read(), dtype=np.dtype(fields)), k, n_expert


def select(p, resident, k, factor, protect, allow_bias, aff=None, lbias=None):
    """aff/lbias: sigmoid routers with a load-balancing bias (p = aff + lbias). A resident expert's key is
    factor*aff + lbias in float32; hard preference ranks resident experts above all others, by affinity."""
    n = len(p)
    ids = list(range(n))
    orig_set = sorted(ids, key=lambda i: (-p[i], -i))[:k]
    original = sorted(orig_set, key=lambda i: (-p[i], i))
    bias = allow_bias and factor > 1 and any(not resident[i] for i in original[protect:])
    if not bias:
        return original, False
    prot = set(original[:protect])

    if aff is not None:
        def tier_key(i):
            if i in prot:
                return (2, 0.0)
            if not resident[i]:
                return (0, float(p[i]))
            if math.isinf(factor):
                return (1, float(aff[i]))
            return (0, float(np.float32(np.float32(np.float32(factor) * np.float32(aff[i])) + np.float32(lbias[i]))))

        chosen = sorted(ids, key=lambda i: (-tier_key(i)[0], -tier_key(i)[1], -i))[:k]
        return sorted(chosen, key=lambda i: (-p[i], i)), True

    def key(i):
        if i in prot:
            return math.inf
        if resident[i]:
            return float(np.float32(2.0) + np.float32(p[i])) if math.isinf(factor) else float(np.float32(p[i]) * np.float32(factor))
        return float(p[i])

    chosen = sorted(ids, key=lambda i: (-key(i), -i))[:k]
    return sorted(chosen, key=lambda i: (-p[i], i)), True


class RunningRange:
    """Per-layer running mean of the logit range, and the factor it gives. Doubles and scalar libm calls, in the
    instrument's order of operations."""

    def __init__(self, lam):
        self.lam, self.sum, self.n = lam, {}, {}

    def factor(self, layer, p):
        r = math.log(float(p.max())) - math.log(max(float(p.min()), FLT_MIN))
        self.sum[layer] = self.sum.get(layer, 0.0) + r
        self.n[layer] = self.n.get(layer, 0) + 1
        scale = self.lam * (self.sum[layer] / self.n[layer])
        try:
            f = math.exp(scale)
        except OverflowError:
            return math.inf
        return math.inf if f > FLT_MAX else float(np.float32(f))

    def means(self):
        return {str(k): self.sum[k] / self.n[k] for k in sorted(self.sum)}


class Cache:
    def __init__(self, n_expert, capacity, policy, halve):
        self.n, self.cap, self.policy, self.halve = n_expert, capacity, policy, halve
        self.reset()

    def reset(self):
        self.resident = [False] * self.n
        self.freq = [0] * self.n
        self.last = [0] * self.n
        self.count = 0
        self.clock = 0

    def access(self, sel):
        demand = sorted(sel)
        misses = 0
        for i in demand:
            if not self.resident[i]:
                misses += 1
                if self.count >= self.cap:
                    cands = [j for j in range(self.n) if self.resident[j] and j not in demand]
                    if self.policy == "lfu":
                        v = min(cands, key=lambda j: (self.freq[j], self.last[j]))
                    else:
                        v = min(cands, key=lambda j: self.last[j])
                    self.resident[v] = False
                    self.count -= 1
                self.resident[i] = True
                self.count += 1
            self.clock += 1
            self.freq[i] += 1
            self.last[i] = self.clock
            if self.policy == "lfu" and self.halve and self.clock % self.halve == 0:
                self.freq = [f >> 1 for f in self.freq]
        return misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--factor", type=float, default=1.0)
    ap.add_argument("--lambda", dest="lam", type=float, default=None)
    ap.add_argument("--protect", type=int, required=True)
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--policy", default="lfu")
    ap.add_argument("--halve", type=int, default=128)
    ap.add_argument("--n-prefill", type=int, default=512)
    ap.add_argument("--persistent", action="store_true", help="one cache across streams (LLAMA_CPS_RESET=0)")
    a = ap.parse_args()
    T, k, n_expert = read_trace2(a.trace)
    assert a.lam is None or a.factor == 1.0, "--lambda replaces --factor"
    rr = RunningRange(a.lam) if a.lam is not None else None
    caches = {}
    last_ordinal = {}
    last_stream = {}
    bad = {"order": 0, "phase": 0, "selection": 0, "misses": 0, "biased": 0}
    first_bad = None
    for r in T:
        layer, stream, ordinal = int(r["layer"]), int(r["stream"]), int(r["ordinal"])
        c = caches.setdefault(layer, Cache(n_expert, a.capacity, a.policy, a.halve))
        if last_stream.get(layer) != stream:
            if not a.persistent:
                c.reset()  # each chunk is a fresh stream with a cold cache (LLAMA_CPS_RESET default)
            last_stream[layer] = stream
            last_ordinal[layer] = -1
        if ordinal != last_ordinal[layer] + 1:
            bad["order"] += 1
        last_ordinal[layer] = ordinal
        decode = ordinal >= a.n_prefill
        if int(r["phase"]) != int(decode):
            bad["phase"] += 1
        has_aff = "aff" in T.dtype.names
        assert rr is None or not has_aff, "the additive rule is defined for softmax routers only"
        factor = rr.factor(layer, r["p"]) if rr else a.factor
        sel, biased = select(r["p"], c.resident, k, factor, a.protect, decode,
                             r["aff"] if has_aff else None, r["lbias"] if has_aff else None)
        n_miss = c.access(sel)
        ok_sel = sorted(sel) == sorted(int(x) for x in r["sel"])
        for name, ok in (("selection", ok_sel), ("misses", n_miss == int(r["n_miss"])), ("biased", biased == bool(r["biased"]))):
            if not ok:
                bad[name] += 1
                if first_bad is None:
                    first_bad = {"what": name, "layer": layer, "stream": stream, "ordinal": ordinal}
    # every layer must route every token of every stream
    per = {}
    for layer, stream in zip(T["layer"].tolist(), T["stream"].tolist()):
        per[(stream, layer)] = per.get((stream, layer), 0) + 1
    by_stream = {}
    for (stream, layer), n in per.items():
        by_stream.setdefault(stream, set()).add(n)
    bad["layer_token_counts"] = sum(1 for v in by_stream.values() if len(v) != 1)
    out = {"records": int(len(T)), "k": k, "n_expert": n_expert, "mismatches": bad, "first_mismatch": first_bad,
           "biased_records": int(T["biased"].sum()), "decode_records": int((T["phase"] == 1).sum()),
           "changed_records": int(sum(1 for r in T if sorted(r["sel"].tolist()) != sorted(r["orig"].tolist()))),
           "exact": all(v == 0 for v in bad.values())}
    if rr:
        out["lambda"] = a.lam
        out["logit_range_mean_by_layer"] = rr.means()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
