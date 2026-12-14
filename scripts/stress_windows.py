#!/usr/bin/env python3
"""Windows, orders and token streams for Amendment 2.

Source: the author's held-out validation partition of qwen38-multicorpus-v1 (its windows.json, read only). Writes to
work/stress/ (not committed: the window text is the author's):

- teacher-<batch>.json: teacher window files (schema moespresso-qwen4-teacher-windows-v2), the author's windows
  unchanged except for the masks, which select positions FIRST_MIN .. length-2 (every row any condition scores);
- order-g.json / order-x.json: the S-g (grouped by panel) and S-x (panels interleaved) window orders of the 85
  2048-token windows; L uses the S-g order (its cache is cold per window, so order does not matter);
- tokens-g.i32 / tokens-x.i32 / tokens-tool.i32: the windows' input_ids concatenated in that order (int32), for
  llama-perplexity's LLAMA_CPS_TOKENS;
- panels.json: window id -> panel.

Usage: stress_windows.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = (Path.home() / ".cache/huggingface/hub/Qwen3.8-Flash-Next-MoEspressoV2-research/calibration/multicorpus_v1"
       / "windows.json")
OUT = ROOT / "work" / "stress"
PANELS = ["heldout_wikitext_test", "heldout_c4", "heldout_code", "heldout_spine"]
TOOL = "heldout_tool_reasoning"
BATCHES = {"wiki": ["heldout_wikitext_test"], "c4code": ["heldout_c4", "heldout_code"], "spine": ["heldout_spine"],
           "tool": [TOOL]}
FIRST_MIN = 64


def canonical_sha256(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def main():
    src = json.loads(SRC.read_text())
    wins = [w for w in src["windows"] if w["provenance"]["partition"] == "validation"]
    by_panel = {p: [w for w in wins if w["provenance"]["panel"] == p] for p in PANELS + [TOOL]}
    OUT.mkdir(parents=True, exist_ok=True)
    tok_sha = src["capture_identity"]["tokenizer_sha256"]
    ren_sha = src["capture_identity"]["renderer_sha256"]
    for name, panels in BATCHES.items():
        rows = []
        for p in panels:
            for w in by_panel[p]:
                n = len(w["input_ids"])
                mask = [FIRST_MIN <= j <= n - 2 for j in range(n)]
                rows.append({"provenance": w["provenance"], "input_ids": w["input_ids"], "stats_mask": mask,
                             "target_ids": w["target_ids"], "score_mask": mask})
        cap = {"schema": "moespresso-qwen4-teacher-windows-v2",
               "inventory_identity": hashlib.sha256(b"cache-prior-study-amendment-2").hexdigest(),
               "capture_identity": {
                   "name": f"cache-prior-study-amendment-2-{name}",
                   "corpus_sha256": src["capture_identity"]["corpus_sha256"],
                   "rendered_text_sha256": canonical_sha256({"schema": "moespresso-qwen4-ordered-rendered-text-v1",
                                                             "windows": [r["provenance"]["rendered_text"] for r in rows]}),
                   "token_ids_sha256": canonical_sha256({"schema": "moespresso-qwen4-ordered-token-ids-v1",
                                                         "windows": [r["input_ids"] for r in rows]}),
                   "tokenizer_sha256": tok_sha, "renderer_sha256": ren_sha},
               "windows": rows}
        (OUT / f"teacher-{name}.json").write_text(json.dumps(cap))
    ids = {w["provenance"]["window_id"]: w for w in wins}
    grouped = [w["provenance"]["window_id"] for p in PANELS for w in by_panel[p]]
    queues = [[w["provenance"]["window_id"] for w in by_panel[p]] for p in PANELS]
    inter = []
    while any(queues):  # round robin over panels; a panel that runs out drops out of the rotation
        for q in queues:
            if q:
                inter.append(q.pop(0))
    assert sorted(inter) == sorted(grouped) and len(grouped) == 85
    for tag, order in (("g", grouped), ("x", inter), ("tool", [w["provenance"]["window_id"] for w in by_panel[TOOL]])):
        (OUT / f"order-{tag}.json").write_text(json.dumps(order))
        np.concatenate([np.asarray(ids[i]["input_ids"], dtype="<i4") for i in order]).tofile(OUT / f"tokens-{tag}.i32")
    (OUT / "panels.json").write_text(json.dumps({i: w["provenance"]["panel"] for i, w in ids.items()}))
    switches = sum(1 for a, b in zip(inter, inter[1:]) if ids[a]["provenance"]["panel"] != ids[b]["provenance"]["panel"])
    print(json.dumps({"windows": len(grouped), "tool_windows": len(by_panel[TOOL]),
                      "x_order_panel_switches": switches, "g_order_panel_switches": len(PANELS) - 1}))


if __name__ == "__main__":
    main()
