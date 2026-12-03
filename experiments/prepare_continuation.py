"""Build a fresh instruction, competition-math and standard-library Python mixture."""

import argparse
import ast
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from inspect_evals.math.utils import last_boxed_only_string, remove_boxed

from finetune.data import file_sha256, pair, prepared_rows, prompt_key, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts, python_solution

COMPETITION = "DigitalLearningGmbH/MATH-lighteval"
REVISION = "0530c78699ea5e8eb5530600900e1f328b48acad"


def shingles(text):
    # Normalize numbers to catch exercises that differ only in numeric constants.
    words = re.findall(r"[a-z]+|\d+|[^\w\s]", text.casefold())
    words = ["#" if word.isdigit() else word for word in words]
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def function_signature(target):
    body = python_solution(target)
    if not body:
        return None
    tree = ast.parse(body)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add((node.module or "").split(".")[0])
    if imports - sys.stdlib_module_names:
        return None
    funcs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and not n.name.startswith(("_", "test"))
        and n.name != "main"
    ]
    if len(funcs) != 1 or funcs[0].decorator_list:
        return None
    return f"{funcs[0].name}({ast.unparse(funcs[0].args)})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.pool / "manifest.json").read_text())
    blocked = load_benchmark_prompts(manifest["revisions"])
    previous = prepared_rows(args.previous, "sft.jsonl") + prepared_rows(
        args.previous, "distill_pool.jsonl"
    )
    seen = {prompt_key(row["messages"][0]["content"]) for row in previous}
    counts = Counter()
    rows = []
    for row in prepared_rows(args.pool, "sft.jsonl"):
        task = row["task"]
        if task not in {"code", "instruction"} or counts[task] >= 600:
            continue
        prompt = row["messages"][0]["content"]
        key = prompt_key(prompt)
        if key in seen:
            continue
        if task == "code":
            signature = function_signature(row["messages"][1]["content"])
            if not signature:
                continue
            if counts[task] % 2 == 0:
                prompt += f"\nUse this Python signature: {signature}."
                row = {**row, "messages": pair(prompt, row["messages"][1]["content"])}
        seen.add(key)
        rows.append(row)
        counts[task] += 1

    # Held-out problem text is used solely for rejection. Solutions come from train.
    test = load_dataset(COMPETITION, split="test", revision=REVISION)
    test_keys = {prompt_key(problem) for problem in test["problem"]}
    index = defaultdict(list)
    for i, problem in enumerate(test["problem"]):
        for shingle in shingles(problem):
            index[shingle].append(i)
    train = load_dataset(COMPETITION, split="train", revision=REVISION)
    order = list(range(len(train)))
    random.Random(951).shuffle(order)
    subjects = Counter()
    excluded = Counter()
    for i in order:
        item = train[i]
        question, solution, subject = (
            item["problem"].strip(),
            item["solution"].strip(),
            item["type"],
        )
        if subjects[subject] >= 128:
            continue
        key = prompt_key(question)
        if key in seen or key in test_keys or blocked.overlaps(question):
            excluded["exact_or_embedded"] += 1
            continue
        grams = shingles(question)
        shared = Counter(j for gram in grams for j in index.get(gram, ()))
        if shared and max(shared.values()) >= 0.8 * len(grams):
            excluded["near_match_to_held_out_math"] += 1
            continue
        boxed = last_boxed_only_string(solution)
        if not boxed or not boxed.startswith(r"\boxed") or "[asy]" in question + solution:
            excluded["diagram_or_missing_answer"] += 1
            continue
        answer = remove_boxed(boxed).strip()
        if not answer or "\n" in answer:
            continue
        seen.add(key)
        rows.append(
            {
                "id": f"competition-train:{i}",
                "task": "math",
                "dataset": COMPETITION,
                "split": "train",
                "subject": subject,
                "level": item["level"],
                "messages": pair(
                    question + "\n\nShow your reasoning and finish with a separate ANSWER: line.",
                    solution + "\n\nANSWER: " + answer,
                ),
            }
        )
        counts["math"] += 1
        subjects[subject] += 1
        if counts["math"] == 896:
            break
    if counts != {"code": 600, "instruction": 600, "math": 896}:
        raise ValueError(f"Insufficient eligible training rows: {counts}")
    path = args.output_dir / "sft.jsonl"
    write_jsonl(path, rows)
    write_json(
        args.output_dir / "manifest.json",
        {
            "revisions": {**manifest["revisions"], COMPETITION: REVISION},
            "counts": counts,
            "math_subjects": subjects,
            "math_exclusions": excluded,
            "seed": 951,
            "pool_sha256": manifest["files"]["sft.jsonl"],
            "files": {path.name: file_sha256(path)},
        },
    )
    print(dict(counts), dict(excluded), flush=True)


if __name__ == "__main__":
    main()
