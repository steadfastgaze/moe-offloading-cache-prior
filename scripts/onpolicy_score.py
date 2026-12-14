#!/usr/bin/env python3
"""Gates and scoring for the on-policy KLD pilot and for the parts of
the confirmatory draw.

llama-cps-replay feeds a committed answer back through llama-cps-generate's path under one configuration's
instrument settings and streams the logits of every step through a pipe (about 1 MB per row, never stored). Row 0
of a sequence is the prompt's last logits (prefill row); row r >= 1 is the logits after the r-th forced token
(decode row r).

Modes:
- gate1:  G1 on GSM8K questions 0-7, the four configurations on their own answers: argmax of every row against
          the committed tokens, per-question counters against Amendment 3's counters.jsonl, phase check.
- gate2:  G2 on the first 8 wikitext windows of Amendment 1, scored against the existing teacher rows and compared
          with results/qwen38-wiki64 on the same windows (within 20%).
- run TASK CONFIG [--text T]: the pilot questions of TASK, CONFIG replayed on the answers of T (default: its own),
          scored against the BF16 teacher on the same token sequence. On its own answers G1 is checked again on
          every question, and nothing is written when it fails.

Results: results/qwen38-onpolicy/gates.json and results/qwen38-onpolicy/<task>/<run>/{questions.json, meta.json};
per-row arrays in work/onpolicy/rows/. Exit status 1 on a failed gate.

With ONPOLICY_PART=k in the environment (see onpolicy_windows.py) the questions are part k of the confirmatory
draw: results/qwen38-onpolicy-confirm/gates.json and results/qwen38-onpolicy-confirm/part<k>/<task>/<run>/, per-row
arrays in work/onpolicy-part<k>/rows/, and no KLD is printed (no part is read before all adopted parts are scored;
scripts/onpolicy_confirm.py reads them).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402
import generation_grid as gg  # noqa: E402
import onpolicy_windows as ow  # noqa: E402
from teacher_kld import Teacher  # noqa: E402

BIN = gg.LLAMA / "build-cps-replay" / "bin" / "llama-cps-replay"
PART = ow.PART
RES = cps.ROOT / "results" / ("qwen38-onpolicy" if PART is None else "qwen38-onpolicy-confirm")
UNITS = RES if PART is None else RES / f"part{PART}"
STATUS = "pilot" if PART is None else "confirmatory"
OUT = ow.OUT
WIKI_TEACHER = cps.WORK / "teacher" / "run-w64" / "head.npz"
WIKI_REF = cps.ROOT / "results" / "qwen38-wiki64" / "runs"
REF_RUNS = {"q4k_112_4x1": "q4_k__m0.2202__a4_j1__lfu", "q2_223_orig": "q2mix__m0.2202__a1_j2__lfu",
            "q2_223_2x2": "q2mix__m0.2202__a2_j2__lfu", "q4k_512_orig": "q4_k__m1__a1_j2__lfu"}
G2_TOLERANCE = 0.20
EDGES = [64, 128, 256, 512]  # decode rows 1-64, 65-128, 129-256, 257-512, beyond
BLOCK = 64
COUNTERS = [f"{ph}_{k}" for ph in ("prefill", "decode") for k in ("accesses", "misses", "bytes", "changed", "biased")]


def read_exact(fd: int, view: memoryview):
    got = 0
    while got < len(view):
        n = os.readv(fd, [view[got:]])
        if n == 0:
            raise EOFError(f"the logits stream ended after {got} of {len(view)} bytes")
        got += n


def read_seqs(path: Path) -> list[tuple[str, int, int]]:
    rows = []
    for line in path.read_text().splitlines():
        i, p, f = line.split("\t")
        rows.append((i, len(p.split()), len(f.split())))
    return rows


def replay(config: str, seq_path: Path, tag: str, sink) -> dict:
    """Run llama-cps-replay under config's instrument settings; sink(sequence index, first row, logits block)."""
    model, cfg_env = gg.CONFIGS[config]
    work = OUT / "replay" / tag
    if work.exists():
        shutil.rmtree(work)
    (work / "stats").mkdir(parents=True)
    env = {**gg.COMMON, **cfg_env}
    seqs = read_seqs(seq_path)
    r, w = os.pipe()
    cmd = [str(BIN), "-m", str(gg.MODELS[model]), "-s", str(seq_path), "-o", str(work / "argmax.jsonl"),
           "--logits", f"/dev/fd/{w}", "--stats-dir", str(work / "stats"), "-c", "4096", "-ngl", "99"]
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_CPS")}
    t0 = time.time()
    with open(work / "driver.log", "w") as log:
        log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} env {json.dumps(env)}\n# cmd {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**base_env, **env}, pass_fds=(w,))
        os.close(w)
        try:
            head = bytearray(8)
            read_exact(r, memoryview(head))
            assert bytes(head[:4]) == b"CPSL", head
            vocab = int(np.frombuffer(bytes(head[4:]), dtype="<i4")[0])
            for si, (_, _, n_forced) in enumerate(seqs):
                for a in range(0, n_forced + 1, BLOCK):
                    buf = np.empty((min(n_forced + 1, a + BLOCK) - a, vocab), dtype="<f4")
                    read_exact(r, memoryview(buf).cast("B"))
                    sink(si, a, buf)
            assert os.read(r, 1) == b"", "the logits stream has more rows than the sequences"
        except BaseException:
            proc.kill()
            raise
        finally:
            os.close(r)
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"{tag}: llama-cps-replay failed ({rc}), see {work / 'driver.log'}")
    tool = gg.read_jsonl(work / "argmax.jsonl")
    assert [(t["id"], t["n_prompt"], t["n_forced"]) for t in tool] == seqs
    return {"work": work, "seqs": seqs, "tool_argmax": [t["argmax"] for t in tool], "vocab": vocab,
            "seconds": round(time.time() - t0, 1), "cmd": cmd, "env": env, "config": config,
            "model": str(gg.MODELS[model].relative_to(cps.ROOT)), "binary": str(BIN), "binary_sha256": gg.sha256(BIN),
            "llama_cpp_head": gg.git_head(gg.LLAMA), "study_head": gg.git_head(cps.ROOT),
            "scoring_script_sha256": gg.sha256(Path(__file__)), "sequences_sha256": gg.sha256(seq_path)}


def log_softmax(buf: np.ndarray) -> np.ndarray:
    x = buf.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def provenance(r: dict) -> dict:
    return {k: r[k] for k in ("config", "model", "env", "cmd", "binary", "binary_sha256", "llama_cpp_head",
                              "study_head", "scoring_script_sha256", "sequences_sha256", "vocab", "seconds")}


def check_g1(r: dict, argmax: list[list[int]], gens: list[dict], own: bool, counters: list[dict] | None) -> dict:
    """The exact checks of G1 for one replay. gens: the generation rows of the replayed text, in sequence order."""
    rows = sum(len(a) for a in argmax)
    tool_diff = sum(int(x != y) for a, t in zip(argmax, r["tool_argmax"]) for x, y in zip(a, t))
    tool_diff += sum(int(len(a) != len(t)) for a, t in zip(argmax, r["tool_argmax"]))
    stats = gg.compact(r["work"] / "stats", gens)
    phase_bad = [s["id"] for s in stats if not (s["consistent"] and s["phase_ok"])]
    out = {"questions": len(gens), "rows": rows, "tool_argmax_mismatches": tool_diff, "phase_failures": phase_bad}
    ok = tool_diff == 0 and not phase_bad
    if own:
        bad_rows, first = 0, None
        for g, a in zip(gens, argmax):
            expect = g["tokens"] + ([g["eog_token"]] if g["stop"] == "eog" else [])
            assert len(expect) == len(a), (g["id"], len(expect), len(a))
            d = [i for i, (x, y) in enumerate(zip(a, expect)) if x != y]
            bad_rows += len(d)
            if d and first is None:
                first = {"id": g["id"], "row": d[0], "argmax": a[d[0]], "committed": expect[d[0]], "rows": len(d)}
        by_id = {c["id"]: c for c in counters}
        counter_bad = [s["id"] for s in stats if s != by_id[s["id"]]]
        out.update({"argmax_mismatches": bad_rows, "first_argmax_mismatch": first,
                    "questions_with_argmax_mismatch": sum(
                        int(a != g["tokens"] + ([g["eog_token"]] if g["stop"] == "eog" else []))
                        for g, a in zip(gens, argmax)),
                    "counter_mismatches": counter_bad})
        if counter_bad:
            s = next(s for s in stats if s["id"] == counter_bad[0])
            out["first_counter_mismatch"] = {"id": s["id"], "replay": {k: s[k] for k in COUNTERS},
                                             "amendment3": {k: by_id[s["id"]][k] for k in COUNTERS}}
        ok = ok and bad_rows == 0 and not counter_bad
    out["pass"] = bool(ok)
    return out


def update_gates(key: str, sub: str | None, value: dict):
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / "gates.json"
    g = json.loads(p.read_text()) if p.exists() else {}
    if sub is None:
        g[key] = value
    else:
        g.setdefault(key, {})[sub] = value
    p.write_text(json.dumps(g, indent=1) + "\n")


def gate1() -> bool:
    ok = True
    for c in ow.CONFIGS:
        gens = ow.read_generations("gsm8k", c)[:ow.GATE]
        argmax = [[] for _ in gens]
        r = replay(c, OUT / f"seq-gate-{c}.tsv", f"gate1-{c}", lambda si, a, buf: argmax[si].extend(buf.argmax(axis=1).tolist()))
        res = check_g1(r, argmax, gens, True, gg.read_jsonl(gg.RES / "gsm8k" / c / "counters.jsonl"))
        res.update(provenance(r))
        update_gates("g1_first8", c, res)
        print(f"G1 first-8 {c}: {'pass' if res['pass'] else 'FAIL'} rows {res['rows']} argmax mismatches "
              f"{res['argmax_mismatches']} counter mismatches {len(res['counter_mismatches'])} "
              f"phase failures {len(res['phase_failures'])} ({r['seconds']} s)", flush=True)
        ok = ok and res["pass"]
        if not ok:
            break  # a failed gate stops the GPU work
    return ok


def gate2() -> bool:
    wins = json.loads(ow.W64.read_text())["windows"][:ow.WIKI]
    t = Teacher(WIKI_TEACHER, ow.W64)
    ok = True
    for c in ow.CONFIGS:
        _, cfg_env = gg.CONFIGS[c]
        ref_meta = json.loads((WIKI_REF / REF_RUNS[c] / "meta.json").read_text())
        assert all(ref_meta["env"][k] == v for k, v in cfg_env.items()), (c, ref_meta["env"])
        ref = json.loads((WIKI_REF / REF_RUNS[c] / "kld.json").read_text())
        assert ref["fields"][:2] == ["count", "sum_kld"] and ref["first"] == 512 and ref["n_ctx"] == 1024
        kld = [np.zeros(512) for _ in wins]
        same = [np.zeros(512, dtype=bool) for _ in wins]
        argmax = [[] for _ in wins]
        target_bad = 0

        def sink(si, a, buf):
            nonlocal target_bad
            rows = np.array([t.key[(si, 511 + a + i)] for i in range(len(buf))])
            target_bad += int((t.tgt[rows] != np.array(wins[si]["target_ids"][511 + a:511 + a + len(buf)])).sum())
            s = t.score(rows, log_softmax(buf))
            kld[si][a:a + len(buf)] = s["kld"]
            same[si][a:a + len(buf)] = s["same"]
            argmax[si].extend(buf.argmax(axis=1).tolist())

        r = replay(c, OUT / "seq-wiki8.tsv", f"gate2-{c}", sink)
        tool_diff = sum(int(a != x) for a, x in zip(argmax, r["tool_argmax"]))
        stats = [json.loads((r["work"] / "stats" / f"wiki_{w:02d}.json").read_text()) for w in range(len(wins))]
        phase_ok = all(s["token_counts_consistent"] and {lay["prefill"]["tokens"] for lay in s["layers"]} == {512}
                       and {lay["decode"]["tokens"] for lay in s["layers"]} == {511} for s in stats)
        mine = [float(k[1:].sum()) for k in kld]  # decode rows: positions 512..1022
        theirs = [ch[1] for ch in ref["chunks"][:len(wins)]]
        assert all(ch[0] == 511 for ch in ref["chunks"][:len(wins)])
        ratio = sum(mine) / sum(theirs)
        res = {"windows": len(wins), "decode_rows": 511 * len(wins),
               "replay_mean_kld": sum(mine) / (511 * len(wins)), "amendment1_mean_kld": sum(theirs) / (511 * len(wins)),
               "ratio": ratio, "tolerance": G2_TOLERANCE,
               "per_window_ratio": [m / x for m, x in zip(mine, theirs)],
               "replay_same_top": int(sum(s[1:].sum() for s in same)),
               "amendment1_same_top": int(sum(ch[4] for ch in ref["chunks"][:len(wins)])),
               "prefill_row_mean_kld": float(np.mean([k[0] for k in kld])),
               "teacher_target_mismatches": target_bad, "tool_argmax_mismatches": tool_diff, "phase_ok": bool(phase_ok),
               "reference_run": f"results/qwen38-wiki64/runs/{REF_RUNS[c]}"}
        res["pass"] = bool(abs(ratio - 1) <= G2_TOLERANCE and target_bad == 0 and tool_diff == 0 and phase_ok)
        res.update(provenance(r))
        update_gates("g2", c, res)
        print(f"G2 {c}: {'pass' if res['pass'] else 'FAIL'} replay {res['replay_mean_kld']:.4f} amendment 1 "
              f"{res['amendment1_mean_kld']:.4f} ratio {ratio:.3f} ({r['seconds']} s)", flush=True)
        ok = ok and res["pass"]
        if not ok:
            break
    return ok


def run(task: str, config: str, text: str) -> bool:
    own = text == config
    name = config if own else f"{config}__on__{text}"
    index = json.loads((OUT / "index.json").read_text())
    unit = index["units"][f"{task}/{text}"]
    qs = unit["questions"]
    batch = unit["batch"]
    t = Teacher(OUT / "teacher" / batch / "head.npz", OUT / f"teacher-{batch}.json")
    seq_path = OUT / f"seq-{task}-{text}.tsv"
    assert [q["id"] for q in qs] == [s[0] for s in read_seqs(seq_path)]
    all_gens = {g["id"]: g for g in ow.read_generations(task, text)}
    gens = [all_gens[q["id"]] for q in qs]
    rows = [np.array([t.key[(q["window"], q["n_prompt"] - 1 + i)] for i in range(len(q["expect"]))]) for q in qs]
    target_bad = sum(int((t.tgt[r] != np.array(q["expect"])).sum()) for r, q in zip(rows, qs))
    cols = {k: [np.zeros(len(q["expect"])) for q in qs] for k in ("kld", "dnll", "p_rest")}
    same = [np.zeros(len(q["expect"]), dtype=bool) for q in qs]
    argmax = [[] for _ in qs]

    def sink(si, a, buf):
        s = t.score(rows[si][a:a + len(buf)], log_softmax(buf))
        for k in cols:
            cols[k][si][a:a + len(buf)] = s[k]
        same[si][a:a + len(buf)] = s["same"]
        argmax[si].extend(buf.argmax(axis=1).tolist())

    r = replay(config, seq_path, f"{task}-{name}", sink)
    counters = gg.read_jsonl(gg.RES / task / config / "counters.jsonl") if own else None
    g1 = check_g1(r, argmax, gens, own, counters)
    g1["teacher_target_mismatches"] = target_bad
    g1["pass"] = bool(g1["pass"] and target_bad == 0)
    g1.update(provenance(r))
    if PART is None:
        update_gates("g1_pilot" if own else "checks_other_text", f"{task}/{name}", g1)
    else:
        update_gates("g1_units" if own else "checks_other_text", f"part{PART}/{task}/{name}", g1)
    print(f"{task}/{name}: checks {'pass' if g1['pass'] else 'FAIL'} rows {g1['rows']} "
          f"argmax mismatches {g1.get('argmax_mismatches', 'n/a')} ({r['seconds']} s)", flush=True)
    if not g1["pass"]:
        return False
    out = UNITS / task / name
    out.mkdir(parents=True, exist_ok=True)
    questions = []
    for qi, (q, g) in enumerate(zip(qs, gens)):
        k = cols["kld"][qi]
        n = len(k) - 1  # decode rows
        pos = np.arange(1, n + 1)
        bucket = np.searchsorted(EDGES, pos, side="left")
        questions.append({
            "id": q["id"], "n_prompt": q["n_prompt"], "stop": q["stop"], "decode_rows": n,
            "kld_sum": float(k[1:].sum()), "same_top": int(same[qi][1:].sum()),
            "teacher_rest_sum": float(cols["p_rest"][qi][1:].sum()), "dnll_sum": float(cols["dnll"][qi][1:].sum()),
            "prefill_row_kld": float(k[0]), "prefill_row_same_top": bool(same[qi][0]),
            "bucket_rows": [int((bucket == b).sum()) for b in range(len(EDGES) + 1)],
            "bucket_kld_sum": [float(k[1:][bucket == b].sum()) for b in range(len(EDGES) + 1)]})
    (out / "questions.json").write_text(json.dumps(
        {"status": STATUS, "task": task, "config": config, "text": text, "bucket_edges": EDGES,
         "questions": questions}, indent=1) + "\n")
    meta = {"status": STATUS, "task": task, "config": config, "text": text, "teacher_batch": batch,
            "teacher_head_sha256": gg.sha256(OUT / "teacher" / batch / "head.npz"),
            "teacher_windows_sha256": gg.sha256(OUT / f"teacher-{batch}.json"), **provenance(r),
            "checks": {k: v for k, v in g1.items() if k not in provenance(r)}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    (OUT / "rows").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "rows" / f"{task}__{name}.npz",
                        question=np.concatenate([np.full(len(c), i) for i, c in enumerate(cols["kld"])]),
                        row=np.concatenate([np.arange(len(c)) for c in cols["kld"]]),
                        same=np.concatenate(same), **{k: np.concatenate(v) for k, v in cols.items()})
    tot = sum(x["decode_rows"] for x in questions)
    if PART is None:
        print(f"{task}/{name}: pilot mean decode-row KLD {sum(x['kld_sum'] for x in questions) / tot:.4f} over {tot} "
              "rows", flush=True)
    else:
        print(f"part {PART} {task}/{name}: {tot} decode rows scored", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("gate1")
    sub.add_parser("gate2")
    p = sub.add_parser("run")
    p.add_argument("task", choices=list(ow.PILOT))
    p.add_argument("config", choices=ow.CONFIGS)
    p.add_argument("--text", choices=ow.CONFIGS)
    a = ap.parse_args()
    ok = gate1() if a.mode == "gate1" else gate2() if a.mode == "gate2" else run(a.task, a.config, a.text or a.config)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
