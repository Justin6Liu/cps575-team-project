"""Prepare 24 fresh 4:2:2 batches for continuation from three-task step 158."""
import argparse
import json
from pathlib import Path
import random

from experiments.constraint_grpo import prepare
from experiments.math_grpo import archived_rows
from experiments.prepare_continuation import shingles
from experiments.prepare_reference import math_problems
from experiments.run_full_mix import CODE, INSTRUCTION
from finetune.data import file_sha256, prepared_rows, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts

ROOT = Path("runs/weighted_mix")
OUT = Path("experiments/weighted_mix_results")
SEED = 27186


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    old = json.loads(Path("runs/full_mix/mixed/settings.json").read_text())["prompt_ids"]
    excluded = set(old)
    known = []
    for row in archived_rows("reference/sft.jsonl.gz")[0]:
        if row["task"] == "math":
            excluded.add(row["id"])
            known.append(shingles(row["messages"][0]["content"].rsplit("\n\n", 1)[0]))
    revisions = json.loads(Path("experiments/reference/pool_manifest.json").read_text())["revisions"]
    source = math_problems(revisions, load_benchmark_prompts(revisions), excluded, set())
    math = []
    for row in source:
        grams = shingles(row["prompt"].rsplit("\n\n", 1)[0])
        if not grams or any(len(grams & g) >= .65 * max(1, min(len(grams), len(g))) for g in known):
            continue
        known.append(grams)
        row.pop("teacher_prompt")
        math.append(row)
        if len(math) == 96:
            break
    prior_if = prepared_rows(INSTRUCTION, "train.jsonl")
    assert file_sha256(args.parquet) == json.loads((INSTRUCTION/"manifest.json").read_text())["source_sha256"]
    prepare(args.parquet, ROOT/"instruction", prior=prior_if, counts=(27,16,5), seed=SEED)
    instruction = prepared_rows(ROOT/"instruction", "train.jsonl")
    for row in instruction:
        row["partial_weight"] = 0.2
    code = [r for r in prepared_rows(ROOT/"code", "train.jsonl") if r["id"] not in excluded]
    assert [len(math), len(code), len(instruction)] == [96,48,48]
    rng = random.Random(SEED)
    for pool in (math, code, instruction):
        rng.shuffle(pool)
    rows = []
    for i in range(24):
        batch = math[4*i:4*i+4] + code[2*i:2*i+2] + instruction[2*i:2*i+2]
        rng.shuffle(batch)
        rows.extend(batch)
    ids = {r["id"] for r in rows}
    assert len(ids) == 192 and not ids.intersection(old)
    write_jsonl(OUT/"train.jsonl", rows)
    write_json(OUT/"manifest.json", dict(seed=SEED, math=96, code=48, instruction=48,
               revisions=revisions, files={"train.jsonl":file_sha256(OUT/"train.jsonl")}))


if __name__ == "__main__":
    main()
