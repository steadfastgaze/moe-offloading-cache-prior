#!/usr/bin/env python3
"""Render the free-running evaluation prompts (Amendment 3) to token IDs for llama-cps-generate.

Each prompt is one user message rendered with the released Qwen3.8 chat template and tokenizer (transformers
apply_chat_template, thinking off, generation prompt added, no system prompt), then encoded without extra special
tokens. llama.cpp does no templating or tokenisation.

- GSM8K test (openai/grade-school-math): the question, a blank line, then INSTR_GSM8K.
- HumanEval (openai/human-eval): HUMANEVAL_HEAD, then the problem's prompt in a Python code block.

Outputs: work/generation/prompts/{gsm8k,humaneval}.tsv ("<id>\\t<token ids>"), and
results/qwen38-generation/prompts.json (sources, hashes, template hash, token counts).
Usage: generation_prompts.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cps  # noqa: E402

SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/snapshots/"
            "de4b8e4d43b917e7706784d8bb445c9af86a3540")
DATA = cps.WORK / "data"
OUT = cps.WORK / "generation" / "prompts"
RES = cps.ROOT / "results" / "qwen38-generation"
SOURCES = {
    "gsm8k": {"file": DATA / "gsm8k" / "test.jsonl", "repo": "https://github.com/openai/grade-school-math",
              "revision": "3101c7d5072418e28b9008a6636bde82a006892c", "path": "grade_school_math/data/test.jsonl",
              "license": "MIT"},
    "humaneval": {"file": DATA / "humaneval" / "HumanEval.jsonl.gz", "repo": "https://github.com/openai/human-eval",
                  "revision": "b9453e8f1865df0a0057a1383767caa400acfbcf", "path": "data/HumanEval.jsonl.gz",
                  "license": "MIT"},
}
INSTR_GSM8K = "Solve step by step and end with 'The answer is N.'"
HUMANEVAL_HEAD = "Complete the following Python function. Reply with the complete function in one Python code block."


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(task):
    f = SOURCES[task]["file"]
    if task == "gsm8k":
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        return [(f"gsm8k_{i:04d}", f"{r['question']}\n\n{INSTR_GSM8K}", r["answer"]) for i, r in enumerate(rows)]
    rows = [json.loads(line) for line in gzip.decompress(f.read_bytes()).decode().splitlines() if line.strip()]
    return [(f"humaneval_{int(r['task_id'].split('/')[1]):03d}",
             f"{HUMANEVAL_HEAD}\n\n```python\n{r['prompt']}```", r["task_id"]) for r in rows]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(SNAPSHOT))
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    manifest = {"template": {"file": "chat_template.jinja", "sha256": sha256(SNAPSHOT / "chat_template.jinja")},
                "tokenizer_sha256": sha256(SNAPSHOT / "tokenizer.json"), "snapshot": SNAPSHOT.name,
                "render": {"enable_thinking": False, "add_generation_prompt": True, "system_prompt": None,
                           "gsm8k_instruction": INSTR_GSM8K, "humaneval_head": HUMANEVAL_HEAD},
                "stop_ids": [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")],
                "tasks": {}}
    for task in ("gsm8k", "humaneval"):
        rows = load(task)
        lines, lengths = [], []
        for pid, content, _ in rows:
            text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), text[-80:]
            ids = tok.encode(text, add_special_tokens=False)
            assert tok.decode(ids) == text, pid
            lines.append(pid + "\t" + " ".join(map(str, ids)))
            lengths.append(len(ids))
        out = OUT / f"{task}.tsv"
        out.write_text("\n".join(lines) + "\n")
        src = SOURCES[task]
        manifest["tasks"][task] = {
            "source": {"repo": src["repo"], "revision": src["revision"], "path": src["path"], "license": src["license"],
                       "sha256": sha256(src["file"])},
            "prompts": len(rows), "prompt_file": str(out.relative_to(cps.ROOT)), "prompt_file_sha256": sha256(out),
            "prompt_tokens": {"min": min(lengths), "mean": sum(lengths) / len(lengths), "max": max(lengths)}}
        print(task, len(rows), "prompts; tokens", min(lengths), "-", max(lengths))
    (RES / "prompts.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
