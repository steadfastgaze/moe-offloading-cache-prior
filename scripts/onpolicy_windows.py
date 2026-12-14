#!/usr/bin/env python3
"""Sequences and teacher windows for the on-policy KLD pilot.

Source: Amendment 3's committed answers (results/qwen38-generation/<task>/<config>/generations.jsonl) and the
token-ID prompt files. A sequence is a prompt followed by one configuration's own answer, with the stop token when
the answer ended on one. Writes to work/onpolicy/ (not committed):

- seq-<task>-<text>.tsv: "<id>\\t<prompt tokens>\\t<forced tokens>" for llama-cps-replay, the pilot questions with
  the answers of configuration <text>; the forced tokens are the ones llama-cps-generate fed back (every generated
  token, except the last one of a capped answer);
- seq-gate-<text>.tsv: the same for GSM8K questions 0-7 (gate G1);
- seq-wiki8.tsv: the first 8 wikitext windows of Amendment 1, prompt = tokens 0-511, forced = 512-1022 (gate G2);
- teacher-<batch>.json: teacher window files (schema moespresso-qwen4-teacher-windows-v2), input = the sequence
  without its last token, target = the next token, scored from the prompt's last position on;
- index.json: per task and text configuration, the batch and per question the window, the prompt length, the stop
  reason and the expected next token of every row.

With ONPOLICY_PART=k in the environment the questions are part k of the confirmatory draw and the files go to work/onpolicy-part<k>/.

Usage: onpolicy_windows.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

GEN = cps.ROOT / "results" / "qwen38-generation"
PROMPTS = cps.WORK / "generation" / "prompts"
PART = os.environ.get("ONPOLICY_PART")  # unset: the pilot; "1", "2", ...: a part of the confirmatory draw
OUT = cps.WORK / ("onpolicy" if PART is None else f"onpolicy-part{PART}")
W64 = cps.WORK / "teacher" / "windows-w64.json"
SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/snapshots/"
            "de4b8e4d43b917e7706784d8bb445c9af86a3540")
CONFIGS = ["q4k_112_4x1", "q2_223_orig", "q2_223_2x2", "q4k_512_orig"]
CEILING = "q4k_512_orig"
SEED = 20261110
PILOT = {"gsm8k": (1319, 48), "humaneval": (164, 24)}  # questions in the task, questions drawn; drawn in this order
GATE = 8  # GSM8K questions 0..7, Amendment 3's test prompts
WIKI = 8
BATCHES = {**{f"gsm8k-{c}": [("gsm8k", c)] for c in CONFIGS}, "humaneval": [("humaneval", c) for c in CONFIGS]}
if PART is not None:  # a part's HumanEval answers reach 46,000 tokens; two batches stay within what the pilot ran
    BATCHES = {**{f"gsm8k-{c}": [("gsm8k", c)] for c in CONFIGS},
               "humaneval-a": [("humaneval", c) for c in CONFIGS[:2]],
               "humaneval-b": [("humaneval", c) for c in CONFIGS[2:]]}


SUBSET = {  # the draw of subset(), written out so that it does not depend on the generator's implementation
    "gsm8k": [104, 135, 148, 167, 171, 181, 287, 314, 332, 356, 357, 368, 371, 379, 421, 422, 443, 456, 468, 492, 541,
              612, 627, 653, 670, 671, 720, 764, 793, 820, 824, 888, 917, 959, 965, 975, 987, 1017, 1088, 1092, 1109,
              1116, 1118, 1146, 1156, 1159, 1215, 1264],
    "humaneval": [5, 7, 12, 18, 20, 33, 34, 37, 43, 50, 55, 63, 69, 73, 77, 80, 90, 98, 115, 118, 127, 150, 157, 162],
}


def subset() -> dict[str, list[int]]:
    rng = random.Random(SEED)
    drawn = {task: sorted(rng.sample(range(n), k)) for task, (n, k) in PILOT.items()}
    assert drawn == SUBSET
    return SUBSET


CONFIRM_SEED = 20261111
PARTS = {  # the first two parts of confirm_part(), written out like SUBSET
    1: {"gsm8k": [49, 71, 116, 158, 170, 174, 182, 187, 195, 202, 203, 284, 339, 344, 409, 451, 483, 499, 505, 559, 562,
                  619, 685, 750, 753, 773, 794, 859, 870, 884, 918, 932, 961, 1007, 1036, 1046, 1066, 1086, 1110, 1196,
                  1230, 1232, 1241, 1271, 1282, 1284, 1309, 1317],
        "humaneval": [4, 8, 15, 23, 39, 47, 49, 57, 61, 64, 70, 76, 78, 93, 109, 111, 113, 117, 123, 143, 147, 159, 160,
                      161]},
    2: {"gsm8k": [34, 57, 61, 102, 156, 234, 243, 244, 288, 296, 373, 430, 440, 473, 496, 500, 598, 609, 621, 667, 668,
                  681, 719, 723, 738, 752, 795, 817, 830, 928, 930, 935, 976, 980, 1089, 1101, 1112, 1131, 1205, 1226,
                  1238, 1251, 1252, 1260, 1268, 1298, 1304, 1316],
        "humaneval": [3, 24, 30, 32, 45, 51, 54, 59, 66, 67, 68, 71, 81, 82, 95, 100, 101, 108, 114, 116, 125, 134, 136,
                      139]},
}


def confirm_part(k: int) -> dict[str, list[int]]:
    """Part k of the confirmatory draw: the questions outside the pilot's subset and the gate's, shuffled once per
    task, in consecutive blocks of the pilot's sizes."""
    rng = random.Random(CONFIRM_SEED)
    part = {}
    for task, (n, m) in PILOT.items():
        rest = sorted(set(range(n)) - set(SUBSET[task]) - set(range(GATE if task == "gsm8k" else 0)))
        rng.shuffle(rest)
        assert 1 <= k and k * m <= len(rest), (task, k)
        part[task] = sorted(rest[(k - 1) * m:k * m])
    assert k not in PARTS or part == PARTS[k]
    return part


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_sha256(payload) -> str:
    return sha(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def read_prompts(task: str) -> dict[str, list[int]]:
    rows = {}
    for line in (PROMPTS / f"{task}.tsv").read_text().splitlines():
        i, toks = line.split("\t")
        rows[i] = [int(t) for t in toks.split()]
    return rows


def read_generations(task: str, config: str) -> list[dict]:
    return [json.loads(line) for line in (GEN / task / config / "generations.jsonl").read_text().splitlines()]


def sequence(prompt: list[int], g: dict) -> dict:
    assert g["n_prompt"] == len(prompt) and g["n_gen"] == len(g["tokens"])
    eog = g["stop"] == "eog"
    expect = g["tokens"] + ([g["eog_token"]] if eog else [])
    return {"id": g["id"], "prompt": prompt, "forced": g["tokens"] if eog else g["tokens"][:-1], "expect": expect,
            "n_prompt": len(prompt), "stop": g["stop"]}


def write_tsv(path: Path, seqs: list[dict]):
    path.write_text("".join(f"{s['id']}\t{' '.join(map(str, s['prompt']))}\t{' '.join(map(str, s['forced']))}\n"
                            for s in seqs))


def main():
    from tokenizers import Tokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((GEN / "prompts.json").read_text())
    tok_path = SNAPSHOT / "tokenizer.json"
    tok_sha = sha(tok_path.read_bytes())
    assert tok_sha == meta["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(tok_path))
    template_sha = meta["template"]["sha256"]
    sub = subset() if PART is None else confirm_part(int(PART))
    name = "pilot" if PART is None else f"part{PART}"
    index = {"seed": SEED if PART is None else CONFIRM_SEED, "subset": sub, "units": {}}
    units = {}
    for task, idx in sub.items():
        prompts = read_prompts(task)
        for c in CONFIGS:
            gens = read_generations(task, c)
            seqs = [sequence(prompts[gens[i]["id"]], gens[i]) for i in idx]
            units[(task, c)] = seqs
            write_tsv(OUT / f"seq-{task}-{c}.tsv", seqs)
            if task == "gsm8k":
                write_tsv(OUT / f"seq-gate-{c}.tsv", [sequence(prompts[g["id"]], g) for g in gens[:GATE]])
    for batch, members in BATCHES.items():
        rows = []
        for task, c in members:
            for s in units[(task, c)]:
                full = s["prompt"] + s["expect"]
                inp, tgt = full[:-1], full[1:]
                mask = [j >= s["n_prompt"] - 1 for j in range(len(inp))]
                rendered = tok.decode(inp, skip_special_tokens=False)
                rows.append((task, c, s, {
                    "provenance": {
                        "window_id": f"onpolicy-{c}-{s['id']}",
                        "rendered_text": rendered,
                        "rendered_text_sha256": sha(rendered.encode()),
                        "token_ids_sha256": sha(np.ascontiguousarray(inp, dtype="<i8").tobytes()),
                        "tokenizer_identity": tok_sha,
                        "template_identity": template_sha,
                        "source_identity": f"results/qwen38-generation/{task}/{c}/generations.jsonl",
                        "source_revision": sha((GEN / task / c / "generations.jsonl").read_bytes()),
                        "selection_identity": (
                            f"random.Random({SEED}) sample of {PILOT[task][1]} of {PILOT[task][0]}" if PART is None else
                            f"random.Random({CONFIRM_SEED}) shuffle of the questions outside the pilot and the gate, "
                            f"block {PART} of {PILOT[task][1]}"),
                        "transform_identity": "prompt, then the configuration's own greedy answer and stop token",
                        "bos_eos_policy": "bos=none;eos=the generated stop token as the last target",
                        "panel": f"cache-prior-study-onpolicy-{task}",
                        "partition": "pilot" if PART is None else "confirmatory",
                    },
                    "input_ids": inp, "stats_mask": mask, "target_ids": tgt, "score_mask": mask}))
        rows.sort(key=lambda r: len(r[3]["input_ids"]))  # similar lengths next to each other
        wins = [r[3] for r in rows]
        cap = {"schema": "moespresso-qwen4-teacher-windows-v2",
               "inventory_identity": sha(f"cache-prior-study-onpolicy-{name}".encode()),
               "capture_identity": {
                   "name": f"cache-prior-study-onpolicy-{name}-{batch}",
                   "corpus_sha256": canonical_sha256([w["provenance"]["source_revision"] for w in wins]),
                   "rendered_text_sha256": canonical_sha256({"schema": "moespresso-qwen4-ordered-rendered-text-v1",
                                                             "windows": [w["provenance"]["rendered_text"] for w in wins]}),
                   "token_ids_sha256": canonical_sha256({"schema": "moespresso-qwen4-ordered-token-ids-v1",
                                                         "windows": [w["input_ids"] for w in wins]}),
                   "tokenizer_sha256": tok_sha, "renderer_sha256": template_sha},
               "windows": wins}
        (OUT / f"teacher-{batch}.json").write_text(json.dumps(cap))
        for w, (task, c, s, win) in enumerate(rows):
            u = index["units"].setdefault(f"{task}/{c}", {"batch": batch, "questions": []})
            u["questions"].append({"id": s["id"], "window": w, "n_prompt": s["n_prompt"], "stop": s["stop"],
                                   "expect": s["expect"]})
        index.setdefault("batches", {})[batch] = {"windows": len(wins), "tokens": sum(len(w["input_ids"]) for w in wins),
                                                  "scored_rows": sum(sum(w["score_mask"]) for w in wins)}
    for u in index["units"].values():  # replay order is the order of the sequence file
        u["questions"].sort(key=lambda q: q["id"])
    wiki = json.loads(W64.read_text())["windows"][:WIKI]
    write_tsv(OUT / "seq-wiki8.tsv", [{"id": f"wiki_{w:02d}", "prompt": x["input_ids"][:512], "forced": x["input_ids"][512:]}
                                      for w, x in enumerate(wiki)])
    (OUT / "index.json").write_text(json.dumps(index))
    print(json.dumps({"subset": {t: len(i) for t, i in sub.items()}, "batches": index["batches"]}, indent=1))


if __name__ == "__main__":
    main()
