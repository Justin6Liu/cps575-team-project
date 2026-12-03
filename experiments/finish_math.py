"""Distill recovery on training-only math problems where the incumbent runs out of tokens."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from experiments.distill_multitask import TEACHER, verified_answer
from experiments.prepare_continuation import shingles
from experiments.repair_code import (
    INCUMBENT, REFERENCE, REPLAY, SEED, info, overlaps, sample_jobs, split_rows,
)
from finetune.data import ANSWER_LINE, file_sha256, pair, prepared_rows, write_json, write_jsonl

OUTPUT = Path("runs/finish_math")


def main():
    dev = split_rows("dev")
    screened = {r["id"] for r in dev}
    replay = prepared_rows(REPLAY, "sft.jsonl")
    old = {r["id"] for r in replay}
    for folder in (Path("runs/scale1/sft"), Path("runs/scale1/distill"),
                   Path("runs/math_teacher/short"), INCUMBENT):
        old.update(info(folder)["trained_example_ids"])
    dev_grams = [shingles(r["prompt"].split("\n\nShow your work")[0]) for r in dev if r["task"] == "math"]
    pool = [
        r for r in prepared_rows(REFERENCE, "prompts.jsonl")
        if r["task"] == "math" and r["split"] == "train" and r["id"] not in screened | old
        and not overlaps(shingles(r["prompt"].split("\n\nShow your work")[0]), dev_grams)
    ]
    jobs = [(r["id"], r["prompt"], 4096, 0, SEED) for r in pool]
    draws = sample_jobs(jobs, OUTPUT / "draws.jsonl", info(INCUMBENT)["checkpoint_path"])
    hard = [(r, s) for r, s in zip(pool, draws, strict=True)
            if s["stop"] == "length" and s["text"] and not ANSWER_LINE.search(s["text"])]
    jobs = []
    for r, s in hard:
        reference = r["teacher_prompt"].split("The training source provides this worked reference:\n")[1]
        reference = reference.rsplit("\n\nWrite a self-contained solution", 1)[0]
        prefix = s["text"][:1800].rsplit(" ", 1)[0]
        question = (r["prompt"] + "\n\nWorked reference for checking:\n" + reference
                    + "\n\nOpening of an attempt that ran out of space:\n" + prefix
                    + "\n\nWrite a self-contained corrected solution for the original problem. "
                    "Reuse a valid start if it helps. Where that approach would circle or branch "
                    "needlessly, show the decisive step. Complete the derivation and check the "
                    "answer. Do not mention the drafts. End with ANSWER: on a separate line.")
        jobs.append((r["id"], question, 1400, 0, SEED))
    teachers = sample_jobs(jobs, OUTPUT / "teacher.jsonl", TEACHER, teacher=True)
    retry_jobs = [
        (ident, prompt + "\nUse one method and around 150 to 250 words. Begin at the decisive step. "
         "Omit restatements and section headings.", 2200, temperature, seed)
        for (ident, prompt, _, temperature, seed), s in zip(jobs, teachers, strict=True)
        if s["stop"] == "length"
    ]
    retries = sample_jobs(retry_jobs, OUTPUT / "teacher_retry.jsonl", TEACHER, teacher=True)
    by_id = {r["id"]: r for r in retries}
    teachers = [by_id.get(r["id"], r) for r in teachers]
    rows = []
    for (r, _), answer in zip(hard, teachers, strict=True):
        target = verified_answer(r, answer["text"]) if answer["stop"] != "length" else None
        if target:
            rows.append({"id": r["id"], "dataset": r["dataset"], "task": "math",
                         "split": "train", "messages": pair(r["prompt"], target)})
    count = len(rows)
    if not count:
        raise ValueError("No verified recovery targets")
    rng = random.Random(SEED)
    for task in ("code", "instruction"):
        candidates = [r for r in replay if r["task"] == task and r["id"] not in screened]
        rows.extend(rng.sample(candidates, count))
    output = OUTPUT / "data"
    write_jsonl(output / "sft.jsonl", rows)
    write_json(output / "manifest.json", {
        "revisions": json.loads((REFERENCE / "manifest.json").read_text())["revisions"],
        "sampler": info(INCUMBENT)["checkpoint_path"], "teacher": TEACHER,
        "screened_math": len(pool), "capped_without_answer": len(hard), "verified": count,
        "counts": Counter(r["task"] for r in rows),
        "files": {"sft.jsonl": file_sha256(output / "sft.jsonl")},
    })
    print("Screened, capped without answer, verified", len(pool), len(hard), count, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()

