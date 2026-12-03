"""Build a larger, deduplicated mixture from verified training answers."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

from experiments.distill_multitask import tested_code
from experiments.prepare_big_teacher import CODE, VERIFIED_IF, code_candidates
from experiments.prepare_plans import MBPP, assert_key
from finetune.data import (
    file_sha256,
    pair,
    prepared_rows,
    prompt_key,
    validate_source,
    write_json,
    write_jsonl,
)
from finetune.prepare_data import load_benchmark_prompts

SEED = 7329


def main(args):
    rng = random.Random(SEED)
    revisions = json.loads((args.reference / "manifest.json").read_text())["revisions"]
    blocked = load_benchmark_prompts(revisions)
    ids, prompts, rows = set(), set(), []
    sources = Counter()
    parents = {}

    def include(row, source):
        validate_source(row)
        question = row["messages"][0]["content"]
        key = prompt_key(question)
        if row["id"] in ids or key in prompts or blocked.overlaps(question):
            return False
        ids.add(row["id"])
        prompts.add(key)
        rows.append(row)
        sources[source] += 1
        return True

    # Use long verified math targets. The earlier terse raw competition targets hurt math.
    for folder in (args.reference, args.worked, args.plans, args.large):
        parents[str(folder)] = file_sha256(folder / "sft.jsonl")
        for row in prepared_rows(folder, "sft.jsonl"):
            if folder == args.large and row["task"] in {"code", "math"}:
                continue
            include(row, str(folder))

    # The same benchmark-assertion screen is applied to all fresh code candidates.
    heldout = defaultdict(set)
    for config in ("full", "sanitized"):
        for split in load_dataset(MBPP, config, revision=revisions[MBPP]).values():
            for sample in split:
                for test in sample["test_list"]:
                    key = assert_key(test)
                    if key:
                        heldout[key].add(sample["task_id"])

    for ident, question, reference, tests in code_candidates(revisions[CODE], SEED, ids):
        if prompt_key(question) in prompts or blocked.overlaps(question):
            continue
        hits = Counter(i for test in tests for i in heldout.get(assert_key(test), ()))
        if hits and max(hits.values()) >= 2:
            continue
        answer = tested_code(reference, tests)
        if not answer:
            continue
        rng.shuffle(tests)
        user = question + "\n\nExamples:\n" + "\n".join(tests[:2])
        user += "\nGive the Python implementation using the standard library."
        record = {
            "id": ident,
            "task": "code",
            "dataset": CODE,
            "split": "train",
            "messages": pair(user, answer),
        }
        if include(record, "fresh-tested-python"):
            prompts.add(prompt_key(question))
        if sources["fresh-tested-python"] == 896:
            break

    data = load_dataset(VERIFIED_IF, split="train", revision=revisions[VERIFIED_IF]).shuffle(
        seed=SEED
    )
    for row in data:
        if not row["id"].startswith(("personahub_", "ai2-adapt-dev/no_robots_converted_")):
            continue
        if [m["role"] for m in row["messages"]] != ["user", "assistant"]:
            continue
        q, a = (m["content"].strip() for m in row["messages"])
        if not q or not a:
            continue
        include(
            {
                "id": "verified-if:" + row["id"],
                "task": "instruction",
                "dataset": VERIFIED_IF,
                "split": "train",
                "messages": pair(q, a),
            },
            "fresh-verified-instructions",
        )
        if sources["fresh-verified-instructions"] == 640:
            break
    if sources["fresh-verified-instructions"] != 640 or sources["fresh-tested-python"] != 896:
        raise ValueError(f"Insufficient eligible training examples: {sources}")
    rng.shuffle(rows)
    path = args.output / "sft.jsonl"
    write_jsonl(path, rows)
    counts = Counter(r["task"] for r in rows)
    write_json(
        args.output / "manifest.json",
        {
            "seed": SEED,
            "revisions": revisions,
            "source_counts": sources,
            "task_counts": counts,
            "input_hashes": parents,
            "files": {path.name: file_sha256(path)},
        },
    )
    print(dict(counts), dict(sources), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "worked", "plans", "large", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
