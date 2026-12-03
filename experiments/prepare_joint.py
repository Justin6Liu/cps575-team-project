"""Combine verified concise math and answer plans with a small set of original targets."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from finetune.data import file_sha256, prepared_rows, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("concise", "plans", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    compact = prepared_rows(args.concise, "sft.jsonl")
    planned = prepared_rows(args.plans, "sft.jsonl")
    rows = {row["id"]: row for row in compact}
    for row in planned:
        if row["task"] != "math":
            rows.setdefault(row["id"], row)
    remaining_math = [r for r in planned if r["task"] == "math" and r["id"] not in rows]
    rng = random.Random(3091)
    for row in rng.sample(remaining_math, min(32, len(remaining_math))):
        rows[row["id"]] = row
    data = list(rows.values())
    rng.shuffle(data)
    out = args.output / "sft.jsonl"
    write_jsonl(out, data)
    write_json(
        args.output / "manifest.json",
        {
            "seed": 3091,
            "revisions": json.loads((args.concise / "manifest.json").read_text())["revisions"],
            "input_hashes": {
                str(path): file_sha256(path / "sft.jsonl") for path in (args.concise, args.plans)
            },
            "counts": Counter(row["task"] for row in data),
            "files": {out.name: file_sha256(out)},
        },
    )


if __name__ == "__main__":
    main()
