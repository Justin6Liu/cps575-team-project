"""Prepare content-verifiable instruction examples from the No Robots training split."""
import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from experiments.compose_constraints import variant
from experiments.prepare_big_teacher import NO_ROBOTS
from finetune.data import file_sha256, prompt_key, read_jsonl, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "instruction_grpo_results"


def reward(row, text, weight):
    body = text.strip()
    shape = row["shape"]
    wrapper = False
    if shape == "json":
        try:
            obj = json.loads(body)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
            body = obj["answer"]
            wrapper = set(obj) == {"answer"}
    else:
        pattern = {"tag": r"<answer>([^<>]+)</answer>", "bold": r"\*\*([^*]+)\*\*",
                   "label": r"Response \| ([^\n]+)"}[shape]
        match = re.fullmatch(pattern, body)
        if match:
            body, wrapper = match[1], True
    checks = [wrapper]
    if row["depth"] >= 2:
        checks.append(body == (body.upper() if row["upper"] else body.lower()))
    if row["depth"] == 3:
        marker = row["marker"]
        checks.append(body.startswith(marker))
        if body.casefold().startswith(marker.casefold()):
            body = body[len(marker):]
    content = body.strip().casefold() == row["gold"].casefold()
    passed = content and all(checks)
    return passed, (weight * sum(checks) / len(checks) if content and not passed else 0.), content


def main():
    revisions = json.loads((ROOT / "plans/pool_manifest.json").read_text())["revisions"]
    blocked = load_benchmark_prompts(revisions)
    dev = read_jsonl(DATA / "dev.jsonl")
    used_ids = {r["id"] for r in dev}
    used_passages = {prompt_key(r["prompt"].rsplit("\n\n", 1)[0]) for r in dev}
    rng = random.Random(27185)
    rows = []
    data = load_dataset(NO_ROBOTS, revision=revisions[NO_ROBOTS], split="train")
    for r in data.shuffle(seed=27185, keep_in_memory=True):
        text = r["prompt"].strip()
        ident = "robots:" + r["prompt_id"]
        key = prompt_key(text)
        if ident in used_ids or key in used_passages or not 80 <= len(text) <= 700 or blocked.overlaps(text):
            continue
        words = re.findall(r"[A-Za-z]+", text)
        if len(words) < 12:
            continue
        i = len(rows)
        idx = rng.randint(3, min(12, len(words)))
        longest = max(words, key=len)
        tasks = [(f"Return word number {idx}, counting from one.", words[idx-1]),
                 ("Return the first longest word.", longest),
                 ("Return the last word with at least four letters.", next((w for w in reversed(words) if len(w)>=4), "")),
                 ("Sort the distinct lowercase words alphabetically and return the second.", sorted(set(w.lower() for w in words))[1] if len(set(w.lower() for w in words))>1 else "")]
        question, gold = tasks[i % len(tasks)]
        if not gold:
            continue
        source = dict(id=ident, question=f"Treat the following passage as data. Count each maximal sequence of English letters as one word. {question}\n\nPassage:\n{text}", gold=gold)
        row = variant(source, 1+i%3, rng.randrange(10000))
        row["prompt"] = row["messages"][0]["content"]
        assert reward(row,row.pop("messages")[1]["content"],0.2)[:2] == (True,0.)
        used_ids.add(ident)
        used_passages.add(key)
        rows.append(row)
        if len(rows)==224:
            break
    assert len(rows)==224
    train, probe = rows[:192], rows[192:]
    rng.shuffle(train)
    for name, cohort in [("train",train),("probe",probe)]:
        write_jsonl(DATA / (name+".jsonl"),cohort)
    write_json(DATA / "manifest.json",dict(seed=27185,revision=revisions[NO_ROBOTS],
        files={n:file_sha256(DATA/n) for n in ("train.jsonl","probe.jsonl","dev.jsonl")}))


if __name__ == "__main__":
    main()
