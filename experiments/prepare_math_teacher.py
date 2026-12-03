"""Reserve harder math teacher prompts and balanced replay from training splits."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from finetune.data import file_sha256, prepared_rows, prompt_key, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts, math_row


def prepare(args):
    rng = random.Random(2077)
    revisions = json.loads((args.previous_teacher / "manifest.json").read_text())["revisions"]
    blocked = load_benchmark_prompts(revisions)
    previous = prepared_rows(args.previous_teacher, "prompts.jsonl")
    prior_math = {r["id"] for r in previous if r["task"] == "math"}
    candidates = [
        r
        for r in prepared_rows(args.scale2, "sft.jsonl")
        if r["task"] == "math" and r["id"] not in prior_math
    ]
    rng.shuffle(candidates)
    prompts = []
    for row in candidates[:320]:
        solution, answer = row["messages"][-1]["content"].rsplit("\nANSWER: ", 1)
        if not solution.strip() or not answer.strip():
            raise ValueError("Expected a worked training solution")
        prompts.append(
            {
                "id": row["id"],
                "dataset": row["dataset"],
                "task": "math",
                "split": "train",
                "prompt": row["messages"][0]["content"],
                "answer": answer.strip(),
            }
        )

    seen = {
        prompt_key(r.get("question", ""))
        for name in ("sft.jsonl", "distill_pool.jsonl")
        for r in prepared_rows(args.scale1, name)
        if r["task"] == "math"
    }
    name = "openai/gsm8k"
    gsm = load_dataset(name, "main", split="train", revision=revisions[name])
    order = list(range(len(gsm)))
    rng.shuffle(order)
    for i in order:
        row = math_row(gsm[i], i)
        if row is None:
            continue
        question = row["question"]
        key = prompt_key(question)
        if key in seen or blocked.overlaps(question):
            continue
        seen.add(key)
        prompts.append(
            {
                "id": f"gsm8k-train:{i}",
                "dataset": name,
                "task": "math",
                "split": "train",
                "prompt": question
                + "\n\nGive a worked solution and state the result on its own ANSWER: line.",
                "answer": row["answer"],
            }
        )
        if len(prompts) == 480:
            break
    rng.shuffle(prompts)
    for row in prompts:
        row["teacher_prompt"] = (
            row["prompt"] + "\nExplain the important steps so a student can check the "
            "logic. Verify the result when useful. Use clear mathematical notation and give one final ANSWER: line."
        )

    accepted = [r for r in prepared_rows(args.teacher_data, "sft.jsonl") if r.get("teacher")]
    replay = []
    for task in ("instruction", "code"):
        eligible = [r for r in accepted if r["task"] == task]
        replay.extend(rng.sample(eligible, 112))
    files = {"prompts.jsonl": prompts, "support.jsonl": replay}
    for name, rows in files.items():
        write_jsonl(args.output / name, rows)
    write_json(
        args.output / "manifest.json",
        {
            "revisions": revisions,
            "seed": 2077,
            "prompt_counts": Counter(r["dataset"] for r in prompts),
            "replay_counts": Counter(r["task"] for r in replay),
            "files": {n: file_sha256(args.output / n) for n in files},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale1", type=Path, required=True)
    p.add_argument("--scale2", type=Path, required=True)
    p.add_argument("--previous-teacher", type=Path, required=True)
    p.add_argument("--teacher-data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    prepare(p.parse_args())
