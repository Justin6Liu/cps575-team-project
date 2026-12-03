"""Ask the teacher to shorten verified training solutions while preserving their final answers."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from finetune.data import file_sha256, prepared_rows, write_json, write_jsonl


def prepare(args):
    original = prepared_rows(args.pool, "prompts.jsonl")
    by_id = {row["id"]: row for row in original}
    rows = prepared_rows(args.data, "sft.jsonl")
    worked = [r for r in rows if r["task"] == "math"]
    rng = random.Random(840)
    rng.shuffle(worked)
    prompts = []
    for row in worked[:288]:
        item = by_id[row["id"]]
        reference = row["messages"][-1]["content"]
        prompts.append(
            {
                **item,
                "teacher_prompt": (
                    item["prompt"]
                    + "\n\nHere is a verified worked reference for this training exercise:\n"
                    + reference
                    + "\n\nWrite a concise, self-contained solution to the original problem. "
                    "Use at most 140 words and only the essential equations. Do not restate the question, "
                    "backtrack, add section headings, or give a second method. End with a separate ANSWER: line."
                ),
                "target_word_limit": 140,
            }
        )
    # Long verified solutions remain useful when a problem warrants more explanation.
    support = worked[288:320]
    for task in ("instruction", "code"):
        candidates = [r for r in rows if r["task"] == task]
        support.extend(rng.sample(candidates, 64))
    files = {"prompts.jsonl": prompts, "support.jsonl": support}
    for name, records in files.items():
        write_jsonl(args.output / name, records)
    write_json(
        args.output / "manifest.json",
        {
            "seed": 840,
            "revisions": json.loads((args.pool / "manifest.json").read_text())["revisions"],
            "reference_sha256": file_sha256(args.data / "sft.jsonl"),
            "prompt_counts": Counter(r["dataset"] for r in prompts),
            "replay_counts": Counter(r["task"] for r in support),
            "files": {name: file_sha256(args.output / name) for name in files},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    prepare(p.parse_args())
