"""Build fresh training problems and give the 397B math teacher the source solution."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from inspect_evals.math.utils import last_boxed_only_string, remove_boxed

from experiments.prepare_big_teacher import CODE, VERIFIED_IF, code_candidates
from experiments.prepare_continuation import COMPETITION, REVISION, shingles
from experiments.prepare_plans import MBPP, assert_key
from finetune.data import file_sha256, pair, prepared_rows, prompt_key, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts

SEED = 17291


def math_problems(revisions, blocked, excluded, used):
    test = load_dataset(COMPETITION, split="test", revision=REVISION)
    test_keys = {prompt_key(q) for q in test["problem"]}
    index = defaultdict(list)
    for i, q in enumerate(test["problem"]):
        for gram in shingles(q):
            index[gram].append(i)
    train = load_dataset(COMPETITION, split="train", revision=revisions[COMPETITION])
    order = list(range(len(train)))
    random.Random(SEED).shuffle(order)
    subjects = Counter()
    for i in order:
        row = train[i]
        ident = f"competition-train:{i}"
        q, solution = row["problem"].strip(), row["solution"].strip()
        subject = row["type"]
        if ident in excluded or subjects[subject] >= 48 or "[asy]" in q + solution:
            continue
        key = prompt_key(q)
        if key in used or key in test_keys or blocked.overlaps(q):
            continue
        grams = shingles(q)
        counts = Counter(j for gram in grams for j in index.get(gram, ()))
        if not grams or (counts and max(counts.values()) >= 0.8 * len(grams)):
            continue
        boxed = last_boxed_only_string(solution)
        if not boxed or not boxed.startswith(r"\boxed"):
            continue
        answer = remove_boxed(boxed).strip()
        if not answer or "\n" in answer:
            continue
        prompt = q + "\n\nShow your work and give the result on a separate ANSWER: line."
        teacher = (
            prompt
            + "\n\nThe training source provides this worked reference:\n"
            + solution
            + "\n\nWrite a self-contained solution for a learner. Preserve the main reasoning and "
            "check the calculation. Use one method and finish with one ANSWER: line. "
            "Around 150 to 300 words is enough for most problems. "
            "Do not mention the supplied reference."
        )
        used.add(key)
        subjects[subject] += 1
        yield {
            "id": ident,
            "dataset": COMPETITION,
            "task": "math",
            "split": "train",
            "prompt": prompt,
            "teacher_prompt": teacher,
            "answer": answer,
            "subject": subject,
        }
        if sum(subjects.values()) == 336:
            break


def code_problems(revisions, blocked, excluded, used, rng):
    heldout = defaultdict(set)
    for config in ("full", "sanitized"):
        for data in load_dataset(MBPP, config, revision=revisions[MBPP]).values():
            for row in data:
                for test in row["test_list"]:
                    key = assert_key(test)
                    if key:
                        heldout[key].add(row["task_id"])
    count = 0
    for ident, source, reference, tests in code_candidates(revisions[CODE], SEED, excluded):
        key = prompt_key(source)
        hits = Counter(i for test in tests for i in heldout.get(assert_key(test), ()))
        if key in used or blocked.overlaps(source) or (hits and max(hits.values()) >= 2):
            continue
        used.add(key)
        rng.shuffle(tests)
        prompt = source + "\n\nExample calls:\n" + "\n".join(tests[:2])
        prompt += "\nReturn a standard-library Python implementation."
        teacher = (
            prompt
            + "\n\nAn implementation from the training source follows:\n"
            + reference
            + "\n\nSolve the task using one clear general-purpose function. Check edge cases, "
            "and return your solution in a single fenced Python block."
        )
        yield {
            "id": ident,
            "dataset": CODE,
            "task": "code",
            "split": "train",
            "prompt": prompt,
            "teacher_prompt": teacher,
            "tests": tests,
        }
        count += 1
        if count == 224:
            break


def main(args):
    revisions = json.loads((args.large / "manifest.json").read_text())["revisions"]
    blocked = load_benchmark_prompts(revisions)
    prior = []
    for folder, filenames in [
        (args.scale1, ["sft.jsonl", "distill_pool.jsonl"]),
        (args.scale2, ["sft.jsonl"]),
        (args.large, ["prompts.jsonl", "support.jsonl"]),
        (args.plans, ["prompts.jsonl"]),
    ]:
        for filename in filenames:
            prior.extend(prepared_rows(folder, filename))
    excluded = {r["id"] for r in prior}
    used = {prompt_key(r.get("prompt") or r["messages"][0]["content"]) for r in prior}
    rng = random.Random(SEED)
    prompts = list(math_problems(revisions, blocked, excluded, used))
    prompts.extend(code_problems(revisions, blocked, excluded, used, rng))
    support = []
    data = load_dataset(VERIFIED_IF, split="train", revision=revisions[VERIFIED_IF]).shuffle(
        seed=SEED
    )
    for row in data:
        if not row["id"].startswith(("personahub_", "ai2-adapt-dev/no_robots_converted_")):
            continue
        ident = "verified-if:" + row["id"]
        messages = row["messages"]
        if ident in excluded or [m["role"] for m in messages] != ["user", "assistant"]:
            continue
        q, a = (m["content"].strip() for m in messages)
        key = prompt_key(q)
        if not a or key in used or blocked.overlaps(q):
            continue
        support.append(
            {
                "id": ident,
                "dataset": VERIFIED_IF,
                "split": "train",
                "task": "instruction",
                "messages": pair(q, a),
            }
        )
        used.add(key)
        excluded.add(ident)
        if len(support) == 384:
            break
    counts = Counter(r["task"] for r in prompts + support)
    if counts != {"instruction": 384, "code": 224, "math": 336}:
        raise ValueError(f"Insufficient eligible rows: {counts}")
    rng.shuffle(prompts)
    files = {"prompts.jsonl": prompts, "support.jsonl": support}
    for name, rows in files.items():
        write_jsonl(args.output / name, rows)
    write_json(
        args.output / "manifest.json",
        {
            "seed": SEED,
            "revisions": revisions,
            "counts": counts,
            "subjects": Counter(r["subject"] for r in prompts if r["task"] == "math"),
            "files": {name: file_sha256(args.output / name) for name in files},
        },
    )
    print(dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scale1", "scale2", "large", "plans", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    main(parser.parse_args())
