"""Build an SFT mixture and a disjoint pool of GSM8K training prompts."""

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from time import monotonic

import pyarrow as pa
import pyarrow.dataset as ds
from datasets import load_dataset
from huggingface_hub import HfApi

from finetune.data import (
    MATH_INSTRUCTION, SOURCES, file_sha256, math_completion, numeric_answer,
    pair, positive_int, prompt_key, user_prompts, write_json, write_jsonl,
)

BENCHMARKS = ("google/IFEval", "HuggingFaceH4/MATH-500", "google-research-datasets/mbpp")
TULU_SUBSETS = {
    "ai2adaptdevpersonahubifdatamanualseedv329980",
    "norobots", "huggingfaceh4norobots", "personainstructionfollowing", "tulu3personaif",
    "tulu3personainstructionfollowing", "tulu3personasinstructionfollowing",
    "tulu3sftpersonasinstructionfollowing", "allenaitulu3sftpersonasinstructionfollowing",
}
PYTHON_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.IGNORECASE | re.DOTALL)


class BenchmarkPrompts:
    """Screen normalized prompts, including benchmark text inside longer wrappers."""

    def __init__(self, prompts):
        self.keys = {prompt_key(prompt) for prompt in prompts} - {""}
        self.by_anchor = {}
        for key in self.keys:
            if len(key) >= 32:
                self.by_anchor.setdefault(key[:24], []).append(key)
        self.anchor_pattern = (
            re.compile("|".join(sorted(self.by_anchor))) if self.by_anchor else None
        )

    def overlaps(self, prompt):
        key = prompt_key(prompt)
        if key in self.keys or any(prompt_key(line) in self.keys for line in prompt.splitlines()):
            return True
        if self.anchor_pattern is None:
            return False
        return any(
            key.startswith(blocked, match.start())
            for match in self.anchor_pattern.finditer(key)
            for blocked in self.by_anchor[match.group()]
        )


def load_benchmark_prompts(revisions):
    ifeval, math, mbpp = BENCHMARKS
    prompts = list(load_dataset(ifeval, split="train", revision=revisions[ifeval])["prompt"])
    prompts.extend(load_dataset(math, split="test", revision=revisions[math])["problem"])
    for config, prompt_column in (("full", "text"), ("sanitized", "prompt")):
        for split in ("train", "test", "validation", "prompt"):
            records = load_dataset(mbpp, config, split=split, revision=revisions[mbpp])
            prompts.extend(records[prompt_column])
    return BenchmarkPrompts(prompts)


def math_row(row, index):
    reasoning, separator, answer = row["answer"].rpartition("####")
    if not separator or numeric_answer(answer) is None:
        return None
    question = row["question"].strip()
    if not question:
        return None
    prompt = f"{question}\n\n{MATH_INSTRUCTION}"
    return {
        "id": f"gsm8k:{index}", "question": question, "answer": answer.strip(),
        "messages": pair(prompt, math_completion(reasoning, answer)),
    }


def instruction_row(row, index):
    source = row["source"]
    if prompt_key(source) not in TULU_SUBSETS:
        return None
    messages = row["messages"]
    if (
        len(messages) != 2
        or [msg["role"] for msg in messages] != ["user", "assistant"]
        or not all(isinstance(msg["content"], str) and msg["content"].strip() for msg in messages)
    ):
        return None
    return {
        "id": f"tulu:{row['id']}", "subset": source,
        "messages": pair(*(msg["content"].strip() for msg in messages)),
    }


def python_solution(text):
    blocks = PYTHON_BLOCK.findall(text)
    for candidate in reversed(blocks or [text]):
        candidate = candidate.strip()
        try:
            tree = ast.parse(candidate)
        except (SyntaxError, ValueError):
            continue
        if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in tree.body):
            return candidate
    return None


def code_row(row, index):
    # Hugging Face declares this field as a string even when the Parquet data is numeric.
    if numeric_answer(str(row["average_test_score"])) != 1 or not row["input"].strip():
        return None
    code = python_solution(row["output"])
    if code is None:
        return None
    prompt = row["input"].strip() + "\n\nReturn the Python function without additional explanation."
    return {"id": f"opencode:{row['id']}", "messages": pair(prompt, f"```python\n{code}\n```")}


def collect(rows, task, converter, count, blocked, seen):
    if count == 0:
        return [], Counter()
    selected, stats = [], Counter()
    next_update = 0.0
    for index, raw in enumerate(rows):
        stats["scanned"] += 1
        now = monotonic()
        if now >= next_update:
            print(f"{task}: scanned {stats['scanned']:,} rows, kept {len(selected)}/{count}", flush=True)
            next_update = now + 10
        row = converter(raw, index)
        if row is None:
            stats["filtered"] += 1
            continue
        prompts = [row["question"]] if task == "math" else user_prompts(row)
        if task == "code":
            prompts.append(raw["input"])
        keys = {prompt_key(prompt) for prompt in [*prompts, *user_prompts(row)]} - {""}
        if keys & seen:
            stats["duplicate"] += 1
            continue
        if any(blocked.overlaps(prompt) for prompt in prompts):
            stats["benchmark_overlap"] += 1
            continue
        selected.append({**row, "task": task, "dataset": SOURCES[task], "split": "train"})
        seen.update(keys)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"{task}: collected {len(selected)} of {count} requested; {dict(stats)}")
    return selected, stats


def prepare(args, revisions, blocked):
    seen = set()
    selected = {}
    stats = {}
    for task, config, convert, count in (
        ("math", "main", math_row, args.math + args.reserve),
        ("instruction", None, instruction_row, args.instruction),
        ("code", None, code_row, args.code),
    ):
        dataset = SOURCES[task]
        print(f"{task}: opening the {dataset} training stream", flush=True)
        parquet_options = {}
        if task == "code":
            parquet_options = {
                "columns": ["id", "input", "output", "average_test_score"],
                "filters": ds.field("average_test_score").cast(pa.float64()) == 1.0,
            }
        rows = load_dataset(
            dataset, config, split="train", streaming=True, revision=revisions[dataset], **parquet_options
        )
        print(f"{task}: waiting for the first row (shuffle buffer {args.shuffle_buffer:,})", flush=True)
        rows = rows.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
        selected[task], stats[task] = collect(rows, task, convert, count, blocked, seen)
        print(f"{task}: selected {count} rows after scanning {stats[task]['scanned']}", flush=True)

    sft = selected["instruction"] + selected["math"][:args.math] + selected["code"]
    reserve = selected["math"][args.math:]
    files = {"sft.jsonl": sft, "distill_pool.jsonl": reserve}
    for filename, rows in files.items():
        write_jsonl(args.output_dir / filename, rows)
    write_json(args.output_dir / "manifest.json", {
        "seed": args.seed, "shuffle_buffer": args.shuffle_buffer, "revisions": revisions,
        "counts": {"instruction": args.instruction, "math": args.math, "code": args.code,
                   "distillation_pool": args.reserve},
        "tulu_subsets": Counter(row["subset"] for row in selected["instruction"]),
        "code_stream_filter": {"average_test_score": 1.0},
        "screening": "normalized exact, line, and embedded benchmark prompt comparison",
        "unique_benchmark_prompts": len(blocked.keys), "selection": stats,
        "files": {name: file_sha256(args.output_dir / name) for name in files},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instruction", type=positive_int, default=400)
    parser.add_argument("--math", type=positive_int, default=300)
    parser.add_argument("--code", type=positive_int, default=300)
    parser.add_argument("--reserve", type=positive_int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer", type=positive_int, default=1024)
    parser.add_argument("--revisions-from", type=Path, help="Reuse the revisions from a prior manifest")
    args = parser.parse_args()
    if args.revisions_from:
        revisions = json.loads(args.revisions_from.read_text())["revisions"]
    else:
        api = HfApi()
        revisions = {name: api.dataset_info(name).sha for name in (*SOURCES.values(), *BENCHMARKS)}
    if not all(revisions.get(name) for name in (*SOURCES.values(), *BENCHMARKS)):
        parser.error("dataset revisions must include all training and benchmark sources")
    prepare(args, revisions, load_benchmark_prompts(revisions))


if __name__ == "__main__":
    main()
