"""Compose compatible format constraints around unmodified human answers from No Robots train."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from experiments.prepare_big_teacher import NO_ROBOTS
from experiments.prepare_continuation import shingles
from experiments.repair_code import (
    INCUMBENT, REFERENCE, REPLAY, SEED, info, overlaps, sample_jobs, split_rows,
)
from finetune.data import (
    file_sha256, pair, prepared_rows, prompt_key, read_jsonl, write_json, write_jsonl,
)
from finetune.prepare_data import load_benchmark_prompts

OUT = Path("runs/constraints")
SHAPES = {
    "json": 'Return just a JSON object with one string field named "answer".',
    "tag": "Enclose the answer in a single <answer>...</answer> element with no other text.",
    "bold": "Format the entire answer in Markdown bold using a single pair of double asterisks.",
    "label": "Put the answer on one line after the exact label 'Response | '.",
}


def variant(source, depth, index):
    question, gold = source["question"], source["gold"]
    shape = list(SHAPES)[(index + depth) % len(SHAPES)]
    upper = index % 2 == 0
    marker = ("Result" if index % 3 else "Finding") + " - "
    steps = [SHAPES[shape]]
    body = gold
    if depth >= 2:
        steps.append("Write the answer text itself in " + ("uppercase." if upper else "lowercase."))
        body = body.upper() if upper else body.lower()
    if depth == 3:
        marker = marker.upper() if upper else marker.lower()
        steps.append(f"Begin that answer text with the exact prefix {marker!r}.")
        body = marker + body
    marked = {"json": json.dumps({"answer": body}, ensure_ascii=False),
              "tag": f"<answer>{body}</answer>", "bold": f"**{body}**", "label": f"Response | {body}"}[shape]
    return {"id": source["id"] + f":v{depth}", "source_id": source["id"], "dataset": NO_ROBOTS,
            "task": "instruction", "split": "train", "depth": depth, "shape": shape,
            "upper": upper, "marker": marker, "gold": gold,
            "messages": pair(question + "\n\n" + " ".join(steps), marked)}


def grade(row, answer):
    shape = row["shape"]
    # An unwrapped correct category still earns the content point.
    structure_ok = False
    body = answer.strip()
    if shape == "json":
        try:
            obj = json.loads(answer)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
            structure_ok = set(obj) == {"answer"}
            body = obj["answer"]
    else:
        pattern = {"tag": r"<answer>([^<>]+)</answer>", "bold": r"\*\*([^*]+)\*\*",
                   "label": r"Response \| ([^\n]+)"}[shape]
        found = re.fullmatch(pattern, answer)
        if found:
            structure_ok = True
            body = found[1]
    depth = row["depth"]
    case_ok = depth == 1 or body == (body.upper() if row["upper"] else body.lower())
    prefix_ok = depth < 3 or body.startswith(row["marker"])
    if depth == 3 and body.casefold().startswith(row["marker"].casefold()):
        body = body[len(row["marker"]):]
    content_ok = prompt_key(body) == prompt_key(row["gold"])
    return structure_ok and bool(body.strip()) and case_ok and prefix_ok, content_ok


def prepare():
    revisions = json.loads((REFERENCE / "manifest.json").read_text())["revisions"]
    blocked = load_benchmark_prompts(revisions)
    dataset = load_dataset(NO_ROBOTS, split="train", revision=revisions[NO_ROBOTS])
    dev = split_rows("dev")
    old = {r["id"] for r in dev}
    known_prompts = set()
    for folder in (Path("runs/scale1/sft"), Path("runs/scale1/distill"),
                   Path("runs/math_teacher/short"), INCUMBENT):
        old.update(info(folder)["trained_example_ids"])
    for folder in (REPLAY, Path("runs/scale1/data"), Path("runs/math_teacher/data")):
        for row in prepared_rows(folder, "sft.jsonl"):
            if row["task"] == "instruction":
                known_prompts.add(prompt_key(row["messages"][0]["content"].split("\n\n")[0]))
    rng = random.Random(SEED)
    candidates = []
    for r in dataset:
        if r["category"] not in ("Closed QA", "Classify", "Open QA") or len(r["messages"]) != 2:
            continue
        q, a = r["prompt"].strip(), r["messages"][-1]["content"].strip()
        ident = "robots:" + str(r["prompt_id"])
        if (ident in old or prompt_key(q.split("\n\n")[0]) in known_prompts
                or not 30 <= len(q) <= 1800 or not 1 <= len(a.split()) <= 55
                or any(c in a for c in "\n<>*") or not a.isascii() or blocked.overlaps(q)
                or re.search(r"\b(bullets?|list|json|poem|letter|format|markdown|uppercase|lowercase)\b",
                             q.split("\n")[0], re.I)):
            continue
        candidates.append({"id": ident, "question": q, "gold": a, "category": r["category"]})
    rng.shuffle(candidates)
    # Reserve only unequivocal short answers for exact content measurement.
    probes, seen_grams = [], []
    for s in candidates:
        a = s["gold"].strip(" .")
        if (s["category"] != "Open QA" and re.fullmatch(r"[\w -]+", a) and len(a.split()) <= 5
                and a.casefold() in s["question"].casefold() and not overlaps(shingles(s["question"]), seen_grams)):
            probes.append(s)
            seen_grams.append(shingles(s["question"]))
            if len(probes) == 18:
                break
    if len(probes) < 10:
        raise ValueError("Insufficient held-out short-answer families")
    training = []
    for s in candidates:
        grams = shingles(s["question"])
        if not overlaps(grams, seen_grams) and s["id"] not in {p["id"] for p in probes}:
            training.append(s)
            seen_grams.append(grams)
        if len(training) == 80:
            break
    if len(training) != 80:
        raise ValueError("Insufficient training requests")
    rows = [variant(s, depth, i) for i, s in enumerate(training) for depth in (1, 2, 3)]
    probe_rows = [variant(s, depth, i) for i, s in enumerate(probes) for depth in (1, 2, 3)]
    if any(grade(r, r["messages"][-1]["content"]) != (True, True) for r in rows + probe_rows):
        raise ValueError("A derived reference changed its gold content or violated its own format")
    write_jsonl(OUT / "probe.jsonl", probe_rows)
    # Include one variant from each training family plus 16 extra from each depth.
    chosen = [rows[i * 3 + i % 3] for i in range(len(training))]
    used = {r["id"] for r in chosen}
    for depth in (1, 2, 3):
        chosen.extend(rng.sample([r for r in rows if r["id"] not in used and r["depth"] == depth], 16))
    replay = prepared_rows(REPLAY, "sft.jsonl")
    for task in ("math", "code"):
        chosen.extend(rng.sample([r for r in replay if r["task"] == task], 64))
    write_jsonl(OUT / "data/sft.jsonl", chosen)
    write_json(OUT / "data/manifest.json", {
        "revisions": revisions, "training_families": len(training), "probe_families": len(probes),
        "training_ids": [s["id"] for s in training], "probe_ids": [s["id"] for s in probes],
        "counts": Counter(r["task"] for r in chosen), "seed": SEED,
        "probe_sha256": file_sha256(OUT / "probe.jsonl"),
        "files": {"sft.jsonl": file_sha256(OUT / "data/sft.jsonl")},
    })
    print("Training families", len(training), "probe families", len(probes), flush=True)


def probe(directory):
    manifest = json.loads((OUT / "data/manifest.json").read_text())
    if file_sha256(OUT / "probe.jsonl") != manifest["probe_sha256"]:
        raise ValueError("Content probe changed")
    rows = read_jsonl(OUT / "probe.jsonl")
    sampler = info(directory)["checkpoint_path"]
    jobs = [(r["id"], r["messages"][0]["content"], 1024, 0, SEED) for r in rows]
    root = directory / "content_probe"
    outputs = sample_jobs(jobs, root / "responses.jsonl", sampler)
    metrics = []
    for row, out in zip(rows, outputs, strict=True):
        valid, correct = grade(row, out["text"])
        metrics.append({"id": row["id"], "format": valid, "extracted_content": correct,
                        "both": valid and correct})
    scores = {k:sum(r[k] for r in metrics) for k in ("format", "extracted_content", "both")}
    write_json(root / "scores.json", {"sampler": sampler, "total": len(rows), "scores": scores,
                                      "items": metrics, "probe_sha256": manifest["probe_sha256"]})
    print(directory, scores, "/", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "probe"])
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.directory:
        probe(args.directory)
    else:
        parser.error("probe requires a run directory")

