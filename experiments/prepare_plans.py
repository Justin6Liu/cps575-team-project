"""Create training-only tasks for teaching a short plan before a verified final answer."""

import argparse
import ast
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

from experiments.prepare_big_teacher import CODE, FORMATS, NO_ROBOTS, code_candidates
from finetune.data import file_sha256, prepared_rows, prompt_key, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts

MBPP = "google-research-datasets/mbpp"


def assert_key(text):
    try:
        return ast.dump(ast.parse(text.strip()))
    except SyntaxError:
        return ""


def prepare(args):
    seed = 4147
    rng = random.Random(seed)
    revisions = json.loads((args.pool / "manifest.json").read_text())["revisions"]
    blocked = load_benchmark_prompts(revisions)
    prior = prepared_rows(args.pool, "prompts.jsonl") + prepared_rows(args.pool, "support.jsonl")
    for directory in (args.scale1, args.scale2):
        prior.extend(prepared_rows(directory, "sft.jsonl"))
    seen_ids = {r["id"] for r in prior}
    seen = {prompt_key(r.get("prompt") or r["messages"][0]["content"]) for r in prior}
    # A match on two actual benchmark asserts can catch a paraphrased code specification.
    bench_tests = defaultdict(set)
    for config in ("full", "sanitized"):
        data = load_dataset(MBPP, config, revision=revisions[MBPP])
        for split in data.values():
            for item in split:
                for test in item["test_list"]:
                    key = assert_key(test)
                    if key:
                        bench_tests[key].add(item["task_id"])
    exemplars = [
        r
        for r in prepared_rows(args.teacher, "sft.jsonl")
        if r.get("teacher") and r["task"] == "code"
    ]
    prompts = []
    for ident, original, code, tests in code_candidates(revisions[CODE], seed, seen_ids):
        key = prompt_key(original)
        if key in seen or blocked.overlaps(original):
            continue
        matches = Counter(i for test in tests for i in bench_tests.get(assert_key(test), ()))
        if matches and max(matches.values()) >= 2:
            continue
        seen.add(key)
        seen_ids.add(ident)
        rng.shuffle(tests)
        task = (
            original
            + "\n\nExample assertions:\n"
            + "\n".join(tests[:2])
            + "\nReturn a Python function using only the standard library."
        )
        if len(prompts) % 3 == 0:
            example = rng.choice(exemplars)["messages"]
            task = (
                "Here is a separate worked example.\n"
                + example[0]["content"]
                + "\nSolution:\n"
                + example[1]["content"]
                + "\n\nNow solve this new task.\n"
                + task
            )
        prompts.append(
            {
                "id": ident,
                "dataset": CODE,
                "split": "train",
                "task": "code",
                "prompt": task,
                "tests": tests,
            }
        )
        if len(prompts) == 480:
            break
    data = load_dataset(NO_ROBOTS, split="train", revision=revisions[NO_ROBOTS]).shuffle(seed=seed)
    for row in data:
        ident = "robots:" + str(row["prompt_id"])
        original = row["prompt"].strip()
        if (
            ident in seen_ids
            or row["category"] not in {"Brainstorm", "Open QA", "Generation"}
            or len(row["messages"]) != 2
            or not 25 <= len(original) <= 550
            or blocked.overlaps(original)
            or prompt_key(original) in seen
        ):
            continue
        seen_ids.add(ident)
        seen.add(prompt_key(original))
        kind = list(FORMATS)[len(prompts) % len(FORMATS)]
        mark = rng.choice(["!", ";"])
        request = (
            original
            + "\n\n"
            + FORMATS[kind]
            + f" Do not use the character {mark!r} in the response."
        )
        prompts.append(
            {
                "id": ident,
                "dataset": NO_ROBOTS,
                "split": "train",
                "task": "instruction",
                "prompt": request,
                "format": kind,
                "forbid_mark": mark,
            }
        )
        if len(prompts) == 736:
            break
    for row in prompts:
        row["brief_plan"] = True
        row["teacher_prompt"] = (
            row["prompt"] + "\n\nFor this training exercise, provide a brief PLAN of one "
            "to three sentences (under 65 words) explaining the algorithm and its edge cases, or how you will "
            "satisfy the requested format. Then write FINAL on its own line and give the requested answer. "
            "Only the text after FINAL is subject to the original response constraints. For Python, put the implementation "
            "in a single fenced python block. Begin with PLAN on its own line."
        )
    rng.shuffle(prompts)
    math = [r for r in prepared_rows(args.math, "sft.jsonl") if r["task"] == "math"]
    replay = rng.sample(math, 256)
    files = {"prompts.jsonl": prompts, "support.jsonl": replay}
    for name, rows in files.items():
        write_jsonl(args.output / name, rows)
    write_json(
        args.output / "manifest.json",
        {
            "seed": seed,
            "revisions": revisions,
            "prompt_counts": Counter(r["task"] for r in prompts),
            "replay_counts": Counter(r["task"] for r in replay),
            "files": {n: file_sha256(args.output / n) for n in files},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "teacher", "math", "scale1", "scale2", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    prepare(p.parse_args())
