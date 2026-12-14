#!/usr/bin/env python3
"""Window file for the released-BF16 streamed teacher (schema moespresso-qwen4-teacher-windows-v2).

Windows are the contiguous 1024-token blocks of wikitext-2 test used by both engines in the H5 comparison:
window w = tokens[1024 w : 1024 (w + 1)], input = its first 1023 tokens, target = the next token. Scored rows
are logits at positions 511..1022: the engine's prefill row (511) and its 511 decode rows (512..1022), which
are also the rows llama-perplexity scores with -c 1024.

Usage: teacher_windows.py --tokenizer <Qwen3.8 snapshot>/tokenizer.json --out work/teacher/windows-w16.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
WIKI = ROOT / "work" / "data" / "wikitext-2-raw" / "wiki.test.raw"
SPAN, FIRST_SCORED = 1024, 511


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_sha256(payload) -> str:
    # same canonical form as the teacher core: sorted keys, compact separators, UTF-8
    return sha(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    text = WIKI.read_text()
    ids = tok.encode(text, add_special_tokens=False).ids
    tok_sha = sha(Path(a.tokenizer).read_bytes())
    rows = []
    for w in range(a.windows):
        win = ids[w * SPAN:(w + 1) * SPAN]
        inp, tgt = win[:-1], win[1:]
        score = [j >= FIRST_SCORED for j in range(len(inp))]
        rendered = tok.decode(inp, skip_special_tokens=False)
        rows.append({
            "provenance": {
                "window_id": f"wikitext2-test-c1024-w{w:02d}",
                "rendered_text": rendered,
                "rendered_text_sha256": sha(rendered.encode()),
                "token_ids_sha256": sha(np.ascontiguousarray(inp, dtype="<i8").tobytes()),
                "tokenizer_identity": tok_sha,
                "template_identity": sha(b"raw text, no template"),
                "source_identity": "wikitext-2-raw-v1/wiki.test.raw",
                "source_revision": sha(text.encode()),
                "selection_identity": f"contiguous blocks of {SPAN} tokens from token 0, block {w}",
                "transform_identity": "none",
                "bos_eos_policy": "bos=none;eos=none",
                "panel": "cache-prior-study-h5-w16",
                "partition": "heldout",
            },
            "input_ids": inp,
            "stats_mask": score,
            "target_ids": tgt,
            "score_mask": score,
        })
    capture = {
        "schema": "moespresso-qwen4-teacher-windows-v2",
        "inventory_identity": sha(b"cache-prior-study"),
        "capture_identity": {
            "name": "cache-prior-study-h5-wikitext2-test-c1024-w16",
            "corpus_sha256": sha(text.encode()),
            "rendered_text_sha256": canonical_sha256({"schema": "moespresso-qwen4-ordered-rendered-text-v1",
                                                      "windows": [r["provenance"]["rendered_text"] for r in rows]}),
            "token_ids_sha256": canonical_sha256({"schema": "moespresso-qwen4-ordered-token-ids-v1",
                                                  "windows": [r["input_ids"] for r in rows]}),
            "tokenizer_sha256": tok_sha,
            "renderer_sha256": sha(b"raw text, no template"),
        },
        "windows": rows,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(capture))
    print(json.dumps({"windows": len(rows), "tokens": len(ids), "scored_rows": sum(sum(r["score_mask"]) for r in rows)}))


if __name__ == "__main__":
    main()
