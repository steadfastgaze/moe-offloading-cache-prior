#!/usr/bin/env python3
"""Amendment 2's reference cross-check: our BF16 teacher against the author's recorded teacher outputs.

Amendment 1 found KLD 0.014 [0.012, 0.018] between the two on 16,384 rows with identical context, with two differences
between the runs: window length (ours 1024, the author's 2048) and teacher code (the author's is later, with a PLE row
cache). The stress teacher ran the 32 wikitext windows at 2048 tokens, so the two causes separate:

- code:   ours (2048) vs the author's (2048), same windows and positions (64..2046)
- length: ours (2048) vs ours (1024, Amendment 1's run-w64), same code, on the rows both scored
- both:   ours (1024) vs the author's (2048), Amendment 1's comparison recomputed with this script

The divergence is the lumped KL of teacher_kld.py's convention: KL(P || Q) over P's top-64 ids that Q also lists, the
rest of each side's mass lumped into one category (a lower bound on the full-vocabulary KL). P is our 2048-token run in
"code" and "length", our 1024-token run in "both" (as in Amendment 1). Window bootstrap, 2,000 resamples, seed 20261106.

Usage: stress_teacher_crosscheck.py   (writes results/qwen38-stress/teacher-crosscheck.json)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUTHOR = (Path.home() / ".cache/huggingface/hub/Qwen3.8-Flash-Next-MoEspressoV2-research/calibration/multicorpus_v1"
          / "teacher_work" / "head.npz")
OURS_2048 = ROOT / "work/stress/run-wiki/head.npz"
OURS_1024 = ROOT / "work/teacher/run-w64/head.npz"
WINDOWS_2048 = ROOT / "work/stress/teacher-wiki.json"
WINDOWS_1024 = ROOT / "work/teacher/windows-w64.json"
AUTHOR_WIKI0 = 237  # the author's window_index of heldout_wikitext_test_00 (checked below on target ids)
SEED, B = 20261106, 2000


def logprobs(h, idx):
    return h["top_logits"][idx] - h["log_partition"][idx][:, None]


def kl_lumped(p_ids, p_lp, q_ids, q_lp, chunk=4096):
    out = np.empty(len(p_ids))
    for s in range(0, len(p_ids), chunk):
        pi, pl, qi, ql = p_ids[s:s + chunk], p_lp[s:s + chunk], q_ids[s:s + chunk], q_lp[s:s + chunk]
        eq = pi[:, :, None] == qi[:, None, :]
        m = eq.any(2)
        q_on_p = np.where(m, (eq * np.exp(ql)[:, None, :]).sum(2), 0.0)
        p = np.where(m, np.exp(pl), 0.0)
        pr = np.maximum(1 - p.sum(1), 1e-300)
        qr = np.maximum(1 - q_on_p.sum(1), 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(m, p * (np.log(np.where(m, p, 1)) - np.log(np.where(m, q_on_p, 1))), 0.0)
        out[s:s + chunk] = t.sum(1) + pr * (np.log(pr) - np.log(qr))
    return out


def compare(name, P, ip, Q, iq, unit):
    k = kl_lumped(P["top_ids"][ip], logprobs(P, ip), Q["top_ids"][iq], logprobs(Q, iq))
    units = np.unique(unit)
    per = np.array([k[unit == u].mean() for u in units])
    rng = np.random.default_rng(SEED)
    b = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    same = P["argmax"][ip] == Q["argmax"][iq]
    sb = np.array([same[unit == u].mean() for u in units])[rng.integers(0, len(units), (B, len(units)))].mean(1)
    dn = P["target_nll"][ip] - Q["target_nll"][iq]
    r = {"rows": int(len(k)), "windows": int(len(units)),
         "kl_mean": float(k.mean()), "kl_ci": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
         "kl_median": float(np.median(k)), "kl_p99": float(np.quantile(k, .99)),
         "same_argmax": float(same.mean()), "same_argmax_ci": [float(np.quantile(sb, .025)), float(np.quantile(sb, .975))],
         "mean_abs_dnll": float(np.abs(dn).mean()), "mean_dnll": float(dn.mean()),
         "top64_overlap": float((P["top_ids"][ip][:, :, None] == Q["top_ids"][iq][:, None, :]).any(2).sum(1).mean())}
    print(f"{name:7s} rows {r['rows']:6d}  KL {r['kl_mean']:.4f} [{r['kl_ci'][0]:.4f}, {r['kl_ci'][1]:.4f}]  "
          f"median {r['kl_median']:.5f}  p99 {r['kl_p99']:.3f}  same top-1 {r['same_argmax']:.4f}  "
          f"top-64 overlap {r['top64_overlap']:.1f}")
    return r


def main():
    A = {k: v for k, v in np.load(AUTHOR).items()}
    O2 = {k: v for k, v in np.load(OURS_2048).items()}
    O1 = {k: v for k, v in np.load(OURS_1024).items()}
    wins = json.loads(WINDOWS_2048.read_text())["windows"]
    wid = [w["provenance"]["window_id"] for w in wins]
    assert wid == [f"heldout_wikitext_test_{i:02d}" for i in range(len(wid))], wid

    ka = {(int(w), int(j)): i for i, (w, j) in enumerate(zip(A["window_index"], A["token_offset"]))}
    k2 = {(int(w), int(j)): i for i, (w, j) in enumerate(zip(O2["window_index"], O2["token_offset"]))}

    # code: same 2048-token windows, every row our stress teacher scored
    ip, iq = [], []
    for i, (w, j) in enumerate(zip(O2["window_index"], O2["token_offset"])):
        ip.append(i)
        iq.append(ka[(AUTHOR_WIKI0 + int(w), int(j))])
    ip, iq = np.array(ip), np.array(iq)
    assert (O2["target_ids"][ip] == A["target_ids"][iq]).all(), "window mapping: target ids differ"
    res = {"code": compare("code", O2, ip, A, iq, O2["window_index"][ip])}
    res["code"]["bit_identical"] = {k: bool(np.array_equal(O2[k][ip], A[k][iq]))
                                    for k in ("top_ids", "top_logits", "log_partition", "target_nll")}

    # length: our 1024-token run's even windows are the first halves of the 2048-token windows
    w1 = json.loads(WINDOWS_1024.read_text())["windows"]
    prefix_equal = sum(w1[2 * k]["input_ids"] == wins[k]["input_ids"][:len(w1[2 * k]["input_ids"])] for k in range(len(wins)))
    assert prefix_equal == len(wins), f"only {prefix_equal} of {len(wins)} prefixes are token-identical"
    ip, iq = [], []
    for i, (w, j) in enumerate(zip(O1["window_index"], O1["token_offset"])):
        if w % 2 == 0 and (int(w) // 2, int(j)) in k2:
            ip.append(k2[(int(w) // 2, int(j))])
            iq.append(i)
    ip, iq = np.array(ip), np.array(iq)
    assert (O2["target_ids"][ip] == O1["target_ids"][iq]).all(), "length mapping: target ids differ"
    res["length"] = compare("length", O2, ip, O1, iq, O2["window_index"][ip])
    res["length"]["prefix_windows_token_identical"] = f"{prefix_equal}/{len(wins)}"
    res["length"]["mean_target_nll"] = {"ours_2048": float(O2["target_nll"][ip].mean()),
                                        "ours_1024": float(O1["target_nll"][iq].mean())}
    # code on exactly the length comparison's rows, so the two are on one footing
    iq_a = np.array([ka[(AUTHOR_WIKI0 + int(O2["window_index"][i]), int(O2["token_offset"][i]))] for i in ip])
    res["code_same_rows"] = compare("code*", O2, ip, A, iq_a, O2["window_index"][ip])

    # both: Amendment 1's comparison (our 1024 vs the author's 2048)
    ip, iq = [], []
    for i, (w, j) in enumerate(zip(O1["window_index"], O1["token_offset"])):
        if w % 2 == 0 and (AUTHOR_WIKI0 + int(w) // 2, int(j)) in ka:
            ip.append(i)
            iq.append(ka[(AUTHOR_WIKI0 + int(w) // 2, int(j))])
    ip, iq = np.array(ip), np.array(iq)
    res["both"] = compare("both", O1, ip, A, iq, O1["window_index"][ip])

    # every stress batch: each window against the author's window with the same tokens, on the rows both scored
    # (the author's run scored a subset of some windows: spine_079, and the tool windows' masked rows)
    aw, ao = A["window_index"], A["token_offset"]
    arow = {int(x): dict(zip(ao[aw == x].tolist(), np.flatnonzero(aw == x).tolist())) for x in np.unique(aw)}
    panel = {}
    for batch in ("wiki", "c4code", "spine", "tool"):
        O = {k: v for k, v in np.load(ROOT / f"work/stress/run-{batch}/head.npz").items()}
        ws = json.loads((ROOT / f"work/stress/teacher-{batch}.json").read_text())["windows"]
        for i, w in enumerate(ws):
            s = np.flatnonzero(O["window_index"] == i)
            best = None
            for x, d in arow.items():
                shared = [(r, d[int(o)]) for r, o in zip(s, O["token_offset"][s]) if int(o) in d]
                if shared and all(O["target_ids"][r] == A["target_ids"][q] for r, q in shared[:64]):
                    rr, qq = map(np.array, zip(*shared))
                    if (O["target_ids"][rr] == A["target_ids"][qq]).all() and (best is None or len(rr) > len(best[1])):
                        best = (x, rr, qq)
            wid = w["provenance"]["window_id"]
            if best is None:
                panel[wid] = {"author_window": None}
                continue
            x, rr, qq = best
            panel[wid] = {"author_window": x, "ours_rows": int(len(s)), "shared_rows": int(len(rr)),
                          "bit_identical": all(np.array_equal(O[k][rr], A[k][qq])
                                               for k in ("top_ids", "top_logits", "log_partition", "target_nll"))}
    n_id = sum(bool(v.get("bit_identical")) for v in panel.values())
    res["panel"] = {"windows": len(panel), "bit_identical_windows": n_id,
                    "shared_rows": sum(v.get("shared_rows", 0) for v in panel.values()),
                    "ours_rows": sum(v.get("ours_rows", 0) for v in panel.values()), "per_window": panel}
    print(f"panel   {n_id}/{len(panel)} windows bit-identical on {res['panel']['shared_rows']} shared rows "
          f"(ours {res['panel']['ours_rows']})")

    res["method"] = {"divergence": "lumped KL(P||Q) over P's top-64 ids listed by Q plus one remainder category",
                     "P": {"code": "ours 2048", "length": "ours 2048", "code_same_rows": "ours 2048", "both": "ours 1024"},
                     "bootstrap": {"unit": "window", "resamples": B, "seed": SEED},
                     "author_window_index": f"{AUTHOR_WIKI0} + k for heldout_wikitext_test_k (target ids checked)"}
    out = ROOT / "results/qwen38-stress/teacher-crosscheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
