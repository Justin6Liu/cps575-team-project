"""Prepare disjoint OpenCodeInstruct cohorts with verified source assertions."""

import argparse
import json
import random
from pathlib import Path

from experiments.distill_multitask import tested_code
from experiments.math_grpo import ARCHIVES, archived_rows, code_cohorts
from experiments.prepare_reference import code_problems
from experiments.repair_code import family_names, overlaps, problem_grams, reference_code
from finetune.data import file_sha256, positive_int, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=positive_int, default=64)
    parser.add_argument("--dev", type=positive_int, default=32)
    parser.add_argument("--seed", type=int, default=27185)
    parser.add_argument("--extend-from", type=Path, help="Keep existing train and development cohorts")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    if not tested_code("def increment(x): return x + 1", ["assert increment(1) == 2"]):
        raise RuntimeError("The isolated code test runner failed its smoke check")
    manifest = json.loads((ARCHIVES / "reference/pool_manifest.json").read_text())
    split = json.loads((ARCHIVES / "repair/split.json").read_text())
    excluded = set(split["development_ids"]) | set(split["training_ids"])
    for path in ("reference/sft.jsonl.gz", "rejection/sft.jsonl.gz", "repair/hard-code/sft.jsonl.gz",
                 "repair/math/sft.jsonl.gz", "repair/python-control/sft.jsonl.gz"):
        archived, _ = archived_rows(path)
        excluded.update(row["id"] for row in archived if row["task"] == "code")
    revisions = manifest["revisions"]
    blocked = load_benchmark_prompts(revisions)
    candidates = code_problems(revisions, blocked, excluded, set(), random.Random(args.seed))
    rows, names, grams = [], set(), []
    required = args.train + args.dev
    fixed_dev = None
    if args.extend_from:
        rows, fixed_dev, _ = code_cohorts(args.extend_from)
        if len(rows) >= args.train or len(fixed_dev) != args.dev:
            parser.error("Expansion requires a larger train count and the existing dev count")
        required = args.train
        for row in rows + fixed_dev:
            excluded.add(row["id"])
            names.update(family_names(row))
            grams.append(problem_grams(row))
    for row in candidates:
        family, shingles = family_names(row), problem_grams(row)
        if not family or family & names or overlaps(shingles, grams):
            continue
        if not tested_code(reference_code(row), row["tests"]):
            continue
        names.update(family)
        grams.append(shingles)
        row.pop("teacher_prompt")
        rows.append(row)
        if len(rows) % 16 == 0:
            print(f"Verified {len(rows)}/{required} code prompts", flush=True)
        if len(rows) == required:
            break
    if len(rows) != required:
        raise ValueError(f"Collected only {len(rows)}/{required} screened prompts")
    random.Random(args.seed).shuffle(rows)
    files = {"train.jsonl": rows[:args.train], "dev.jsonl": fixed_dev if fixed_dev is not None else rows[args.train:]}
    for name, data in files.items():
        write_jsonl(args.output / name, data)
    write_json(args.output / "manifest.json", {
        "seed": args.seed, "revisions": revisions, "counts": {n: len(d) for n, d in files.items()},
        "files": {name: file_sha256(args.output / name) for name in files},
    })


if __name__ == "__main__":
    main()
