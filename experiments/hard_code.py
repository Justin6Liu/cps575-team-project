"""Recover verified 397B targets on difficult Python prompts omitted from student-only training."""

import json
import random
from collections import Counter
from pathlib import Path

from evaluation.renderer_utils import strip_thinking
from experiments.distill_multitask import TEACHER, tested_code
from experiments.repair_code import (
    INCUMBENT, PLANS, REFERENCE, REPLAY, ROOT, SEED, family_names, info, overlaps,
    problem_grams, sample_jobs, split_rows,
)
from finetune.data import file_sha256, pair, prepared_rows, read_jsonl, write_json, write_jsonl

OUT = Path("runs/hard_code")


def main():
    current = Path("runs/finish_math/student")
    dev = split_rows("dev")
    excluded = {r["id"] for r in dev}
    for folder in (Path("runs/scale1/sft"), Path("runs/scale1/distill"),
                   Path("runs/math_teacher/short"), INCUMBENT, current):
        excluded.update(info(folder)["trained_example_ids"])
    dev_code = [r for r in dev if r["task"] == "code"]
    dev_names = set().union(*(family_names(r) for r in dev_code))
    dev_grams = [problem_grams(r) for r in dev_code]
    matched = {r["id"] for r in read_jsonl(ROOT / "candidates.jsonl")}
    hard = {r["id"]: "zero of three" for r in split_rows("training") if r["id"] not in matched}
    for r in read_jsonl(REPLAY / "selections.jsonl"):
        if r["task"] == "code" and r["passed"] < 3:
            hard[r["id"]] = f"{r['passed']} of three"
    rows = {r["id"]: r for pool in (PLANS, REFERENCE) for r in prepared_rows(pool, "prompts.jsonl")
            if r["task"] == "code"}
    sources = [Path("runs/reference/data"), Path("runs/plans/data")]
    examples = []
    for folder in sources:
        for target in prepared_rows(folder, "sft.jsonl"):
            ident = target["id"]
            if ident not in hard or ident in excluded or target.get("teacher") != TEACHER:
                continue
            r = rows[ident]
            if r["prompt"] != target["messages"][0]["content"] or family_names(r) & dev_names:
                continue
            if overlaps(problem_grams(r), dev_grams):
                continue
            code = tested_code(strip_thinking(target["messages"][-1]["content"]), r["tests"])
            if code:
                examples.append((r, code))
    jobs = []
    for row, code in examples:
        q = (row["prompt"] + "\n\nProposed implementation:\n" + code + "\n\nSource assertions:\n"
             + "\n".join(row["tests"]) + "\n\nAudit this independently. Are the tested behaviors "
             "defined by the original problem and consistent with its own examples? Does the solution "
             "satisfy the stated requirements without hard-coded tests or ignoring explicit constraints? "
             'Reply with only a JSON object with boolean keys "clear" and "correct" and a short '
             'string "reason". Mark ambiguous or conflicting specifications false.')
        jobs.append((row["id"], q, 360, 0, SEED))
    audit = sample_jobs(jobs, OUT / "audit.jsonl", TEACHER, teacher=True)
    kept = []
    for (r, code), s in zip(examples, audit, strict=True):
        raw = s["text"].removeprefix("\x60\x60\x60json").removesuffix("\x60\x60\x60").strip()
        try:
            verdict = json.loads(raw)
        except ValueError:
            continue
        if (s["stop"] == "length" or not isinstance(verdict, dict) or verdict.get("clear") is not True
                or verdict.get("correct") is not True):
            continue
        kept.append({"id": r["id"], "dataset": r["dataset"], "task": "code", "split": "train",
                     "difficulty": hard[r["id"]], "messages": pair(r["prompt"], code)})
    if len(kept) < 8:
        raise ValueError(f"Only {len(kept)} hard examples survived the audit")
    counts = Counter(r["difficulty"] for r in kept)
    rng = random.Random(SEED)
    replay = prepared_rows(REPLAY, "sft.jsonl")
    count = len(kept)
    for task in ("math", "instruction"):
        kept.extend(rng.sample([r for r in replay if r["task"] == task], count))
    path = OUT / "data/sft.jsonl"
    write_jsonl(path, kept)
    write_json(OUT / "data/manifest.json", {
        "revisions": json.loads((REFERENCE / "manifest.json").read_text())["revisions"],
        "parent": info(current)["checkpoint_path"], "source": "archived 397B solutions plus a fresh teacher audit",
        "tested": len(examples), "accepted_by_previous_student_difficulty": counts,
        "counts": Counter(r["task"] for r in kept), "files": {"sft.jsonl": file_sha256(path)},
    })
    print("Eligible tested targets", len(examples), "accepted", dict(counts), flush=True)


if __name__ == "__main__":
    main()
