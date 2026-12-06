"""Expand the 192-prompt continuation to 96 prompts per task in rotating batches."""
import argparse
import json
from collections import Counter
from pathlib import Path
import random

from experiments.constraint_grpo import prepare
from experiments.prepare_weighted_mix import INSTRUCTION, OUT, ROOT, SEED
from finetune.data import file_sha256, prepared_rows, write_json, write_jsonl

BALANCED_OUT = Path("experiments/balanced_mix_results")
BALANCED_ROOT = Path("runs/balanced_mix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    previous = prepared_rows(OUT, "train.jsonl")
    instruction = prepared_rows(INSTRUCTION, "train.jsonl")
    instruction += [r for r in previous if r["task"] == "instruction"]
    assert file_sha256(args.parquet) == json.loads((INSTRUCTION/"manifest.json").read_text())["source_sha256"]
    prepare(args.parquet, BALANCED_ROOT/"instruction", prior=instruction, counts=(27,16,5), seed=SEED+1)
    new_if = prepared_rows(BALANCED_ROOT/"instruction", "train.jsonl")
    for row in new_if:
        row["partial_weight"] = 0.2
    prior_code = {r["id"] for r in prepared_rows(ROOT/"code", "train.jsonl")}
    new_code = [r for r in prepared_rows(BALANCED_ROOT/"code", "train.jsonl") if r["id"] not in prior_code]
    assert len(new_code) == len(new_if) == 48
    pool = previous + new_code + new_if
    assert len({r["id"] for r in pool}) == 288
    ancestor = json.loads(Path("runs/full_mix/mixed/settings.json").read_text())
    assert not set(ancestor["prompt_ids"]).intersection(r["id"] for r in pool)
    rng = random.Random(SEED)
    tasks = ("math", "code", "instruction")
    by_task = [[r for r in pool if r["task"] == task] for task in tasks]
    for rows in by_task:
        assert len(rows) == 96
        rng.shuffle(rows)
    ordered = []
    for counts in ((3,3,2), (3,2,3), (2,3,3))*12:
        batch = [rows.pop() for rows, count in zip(by_task, counts, strict=True) for _ in range(count)]
        rng.shuffle(batch)
        ordered.extend(batch)
    assert Counter(r["task"] for r in ordered[:192]) == dict.fromkeys(tasks,64)
    write_jsonl(BALANCED_OUT/"train.jsonl", ordered)
    write_json(BALANCED_OUT/"manifest.json", dict(seed=SEED, math=96, code=96, instruction=96,
               previous_manifest_sha256=file_sha256(OUT/"manifest.json"),
               files={"train.jsonl": file_sha256(BALANCED_OUT/"train.jsonl")}))


if __name__ == "__main__":
    main()
