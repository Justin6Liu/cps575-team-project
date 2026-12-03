"""Prepare independently sourced training prompts for three-task teacher distillation."""

import argparse
import ast
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
from datasets import load_dataset
from inspect_evals.math.utils import last_boxed_only_string, remove_boxed

from experiments.prepare_continuation import function_signature
from finetune.data import file_sha256, pair, prepared_rows, prompt_key, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts, python_solution

NO_ROBOTS = "HuggingFaceH4/no_robots"
VERIFIED_IF = "allenai/IF_sft_data_verified"
CODE = "nvidia/OpenCodeInstruct"
REVISIONS = {
    NO_ROBOTS: "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b",
    VERIFIED_IF: "82aa64d36baf42e28c06cc263969c6cb130c48db",
}
FORMATS = {
    "json": 'Return a JSON object with exactly two keys: "summary" (a nonempty string) and "details" (an array of three nonempty strings). Output only JSON.',
    "bullets": "Use exactly four bullet points starting with '- '. Each bullet must contain 5 to 25 words. Include no other lines.",
    "sections": "Use exactly two Markdown headings, '## Overview' then '## Details'. Put a paragraph under each heading.",
    "lower": "Use only lowercase letters for all words in the answer. Use 35 to 80 words and no exclamation marks.",
    "numbered": "Write three numbered paragraphs beginning '1.', '2.' and '3.' in order. Separate the paragraphs with a blank line.",
    "ending": "Write two paragraphs, separated by a blank line. End the second paragraph with the exact words 'in practice.'",
    "single": "Use a single paragraph of 45 to 75 words. Do not use commas or bullet points.",
    "table": "Use only a Markdown table with two columns headed 'Point' and 'Explanation'. Include a separator and exactly three data rows.",
}


def code_candidates(revision, seed, seen_ids):
    # The decoded source contains executable asserts as strings. Require provider pass
    # statuses and keep at least two tests private from the teacher.
    stream = load_dataset(
        CODE,
        split="train",
        revision=revision,
        streaming=True,
        columns=[
            "id",
            "input",
            "output",
            "unit_tests",
            "tests_execution_status",
            "average_test_score",
        ],
        filters=ds.field("average_test_score").cast(pa.float64()) == 1.0,
    ).shuffle(seed=seed, buffer_size=256)
    for row in stream:
        ident = "opencode:" + str(row["id"])
        original = row["input"].strip()
        if ident in seen_ids or not 30 <= len(original) <= 4500:
            continue
        code = python_solution(row["output"])
        if not code or not function_signature(code):
            continue
        try:
            tests = json.loads(row["unit_tests"])
            status = json.loads(row["tests_execution_status"])
            if (
                not isinstance(tests, list)
                or not 4 <= len(tests) == len(status)
                or set(status) != {"pass"}
            ):
                continue
            tests = list(dict.fromkeys(t.strip() for t in tests))
            if len(tests) < 4 or any(len(t) > 750 or not t.startswith("assert ") for t in tests):
                continue
            for test in tests:
                if not all(isinstance(node, ast.Assert) for node in ast.parse(test).body):
                    raise ValueError
        except (ValueError, TypeError, AttributeError, SyntaxError):
            continue
        yield ident, original, code, tests


def prepare(args):
    previous = []
    for directory in (args.scale1, args.scale2):
        previous.extend(prepared_rows(directory, "sft.jsonl"))
    seen_ids = {r["id"] for r in previous}
    seen = {prompt_key(r["messages"][0]["content"]) for r in previous}
    revisions = {
        **json.loads((args.scale2 / "manifest.json").read_text())["revisions"],
        **REVISIONS,
    }
    screen = load_benchmark_prompts(revisions)
    prompts, support = [], []
    rng = random.Random(1303)

    def eligible(text):
        key = prompt_key(text)
        if key in seen or screen.overlaps(text):
            return False
        seen.add(key)
        return True

    data = load_dataset(NO_ROBOTS, split="train", revision=revisions[NO_ROBOTS]).shuffle(seed=1303)
    for row in data:
        if row["category"] not in {"Brainstorm", "Open QA"} or len(row["messages"]) != 2:
            continue
        question = row["prompt"].strip()
        if not 25 <= len(question) <= 550 or not eligible(question):
            continue
        kind = list(FORMATS)[len(prompts) % len(FORMATS)]
        prompt = question + "\n\n" + FORMATS[kind]
        prompts.append(
            {
                "id": "robots:" + str(row["prompt_id"]),
                "dataset": NO_ROBOTS,
                "split": "train",
                "task": "instruction",
                "prompt": prompt,
                "format": kind,
            }
        )
        if len(prompts) == 256:
            break

    verified = load_dataset(VERIFIED_IF, split="train", revision=revisions[VERIFIED_IF]).shuffle(
        seed=1303
    )
    for row in verified:
        if not row["id"].startswith(
            ("personahub_", "personas_math_easy_", "ai2-adapt-dev/no_robots_converted_")
        ):
            continue
        messages = row["messages"]
        if [m["role"] for m in messages] != ["user", "assistant"]:
            continue
        question, answer = [m["content"].strip() for m in messages]
        ident = "verified-if:" + row["id"]
        if ident in seen_ids or not answer or not eligible(question):
            continue
        seen_ids.add(ident)
        support.append(
            {
                "id": ident,
                "dataset": VERIFIED_IF,
                "split": "train",
                "task": "instruction",
                "messages": pair(question, answer),
            }
        )
        if len(support) == 1024:
            break

    used_code = 0
    for ident, original, code, tests in code_candidates(revisions[CODE], 1303, seen_ids):
        if not eligible(original):
            continue
        rng.shuffle(tests)
        prompt = (
            original
            + "\n\nExample calls that must pass:\n"
            + "\n".join(tests[:2])
            + "\n\nReturn only the implementation in one Python code block. Use the standard library."
        )
        common = {"id": ident, "dataset": CODE, "split": "train", "task": "code"}
        if used_code < 256:
            prompts.append(dict(**common, prompt=prompt, tests=tests))
        else:
            support.append(dict(**common, messages=pair(prompt, f"```python\n{code}\n```")))
        seen_ids.add(ident)
        used_code += 1
        if used_code == 896:
            break

    # These are deliberate replays of previously screened competition train problems.
    math = [r for r in prepared_rows(args.scale2, "sft.jsonl") if r["task"] == "math"]
    rng.shuffle(math)
    for row in math[:192]:
        solution = row["messages"][1]["content"]
        answer = remove_boxed(last_boxed_only_string(solution))
        prompts.append(
            {
                "id": row["id"],
                "dataset": row["dataset"],
                "split": "train",
                "task": "math",
                "prompt": row["messages"][0]["content"],
                "answer": answer,
            }
        )
    support.extend(math[192:448])
    rng.shuffle(prompts)
    if Counter(r["task"] for r in prompts) != {"math": 192, "instruction": 256, "code": 256}:
        raise ValueError("Incomplete teacher pool")
    if Counter(r["task"] for r in support) != {"math": 256, "instruction": 1024, "code": 640}:
        raise ValueError("Incomplete support mixture")
    files = {"prompts.jsonl": prompts, "support.jsonl": support}
    for name, rows in files.items():
        write_jsonl(args.output / name, rows)
    write_json(
        args.output / "manifest.json",
        {
            "revisions": revisions,
            "seed": 1303,
            "source_splits": "train",
            "prompt_counts": Counter(r["task"] for r in prompts),
            "support_counts": Counter(r["task"] for r in support),
            "files": {n: file_sha256(args.output / n) for n in files},
        },
    )
    print("teacher and support counts", len(prompts), len(support), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale1", type=Path, required=True)
    p.add_argument("--scale2", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    prepare(p.parse_args())
