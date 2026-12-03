"""Compare shortest passing solutions with teacher repairs on screened training problems."""

import argparse
import ast
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.renderer_utils import strip_thinking
from experiments.distill_multitask import RENDERER as TEACHER_RENDERER
from experiments.distill_multitask import TEACHER, tested_code, verified_answer
from finetune.data import (
    MODEL, RENDERER, file_sha256, pair, prepared_rows, prompt_key, read_jsonl,
    validate_source, write_json, write_jsonl,
)

ROOT = Path("runs/repair")
REFERENCE = Path("runs/reference/pool")
PLANS = Path("runs/plans/pool")
REPLAY = Path("runs/rejection/distinct")
PARENT = Path("runs/math_teacher/short")
INCUMBENT = Path("runs/rejection/student")
SEED = 27183
DEV_CAP = {"code": 4096, "instruction": 1024, "math": 4096}


def info(directory):
    return json.loads((directory / "checkpoint_info.json").read_text())


def visible_problem(row):
    return row["prompt"].split("Now solve this new task.\n")[-1].split("\n\nExample ")[0]


def family_names(row):
    # Only the named entry point from a visible example, independent of the solution.
    names = Counter(
        n.func.id.casefold().replace("_", "")
        for test in row["tests"][:2] for n in ast.walk(ast.parse(test))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id not in {"len", "sorted", "set", "list", "tuple", "str", "int", "abs", "round"}
    )
    return set(names)


def problem_grams(row):
    words = re.findall(r"[a-z]+|\d+", visible_problem(row).casefold())
    words = ["#" if w.isdigit() else w for w in words]
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def split_pool():
    rng = random.Random(SEED)
    reference = prepared_rows(REFERENCE, "prompts.jsonl")
    plans = prepared_rows(PLANS, "prompts.jsonl")
    replay = prepared_rows(REPLAY, "sft.jsonl")
    used = {r["id"] for r in replay}
    for ancestor in [Path("runs/scale1/sft"), Path("runs/scale1/distill"), PARENT, INCUMBENT]:
        used.update(info(ancestor)["trained_example_ids"])
    used_questions = {prompt_key(r["messages"][0]["content"].split("\n\n")[0]) for r in replay}
    allowed = []
    for row in reference + plans:
        validate_source(row)
        if row["id"] in used or prompt_key(row["prompt"].split("\n\n")[0]) in used_questions:
            continue
        if row["task"] == "code" and not family_names(row):
            continue
        allowed.append(row)
    fresh = {r["id"] for r in reference}
    rng.shuffle(allowed)
    codes = [r for r in allowed if r["task"] == "code"]
    # Hold out related named functions together. Also drop near-duplicate problem text.
    prior_code = [r for r in plans if r["task"] == "code" and r["id"] in used]
    prior_names = set().union(*(family_names(r) for r in prior_code))
    dev_names = set()
    dev_grams = []
    dev = []
    for is_reference in (True, False):
        count = 0
        for row in codes:
            if (row["id"] in fresh) != is_reference:
                continue
            names = family_names(row)
            grams = problem_grams(row)
            if names & (prior_names | dev_names) or overlaps(grams, dev_grams):
                continue
            dev.append(row)
            dev_names.update(names)
            dev_grams.append(grams)
            count += 1
            if count == 64:
                break
        if count != 64:
            raise ValueError("Insufficient independent code development problems")
    training = [
        r for r in codes if r["id"] in fresh and not (family_names(r) & dev_names)
        and not overlaps(problem_grams(r), dev_grams)
    ]
    for task in ("math", "instruction"):
        candidates = [r for r in allowed if r["task"] == task]
        dev.extend(candidates[:48])
    rng.shuffle(dev)
    if {r["id"] for r in dev} & {r["id"] for r in training + replay}:
        raise ValueError("Development ID used in training")
    for name, rows in [("training", training), ("dev", dev)]:
        write_jsonl(ROOT / (name + ".jsonl"), rows)
    write_json(ROOT / "split.json", {
        "seed": SEED, "sources": {str(p): file_sha256(p / "prompts.jsonl") for p in (REFERENCE, PLANS)},
        "development": Counter(r["task"] for r in dev),
        "development_ids": [r["id"] for r in dev], "training_ids": [r["id"] for r in training],
        "split_hashes": {k: file_sha256(ROOT / (k + ".jsonl")) for k in ("dev", "training")},
    })
    print("Development", Counter(r["task"] for r in dev), "training code", len(training), flush=True)


def overlaps(grams, known):
    return any(len(grams & other) >= 0.65 * max(1, min(len(grams), len(other))) for other in known)


def split_rows(name):
    path = ROOT / (name + ".jsonl")
    if file_sha256(path) != json.loads((ROOT / "split.json").read_text())["split_hashes"][name]:
        raise ValueError("Split changed")
    return read_jsonl(path)


def sample_jobs(jobs, path, model, teacher=False):
    # Cache exact requests including the model, prompt, limit, seed and temperature.
    renderer = renderers.get_renderer(
        TEACHER_RENDERER if teacher else RENDERER, get_tokenizer(TEACHER if teacher else MODEL)
    )
    cache = read_jsonl(path) if path.exists() else []
    keys = [hashlib.sha256(json.dumps([model, job]).encode()).hexdigest() for job in jobs]
    if [r["key"] for r in cache] != keys[:len(cache)]:
        raise ValueError(f"Incompatible sample cache in {path}")
    sampler = None
    if len(cache) < len(jobs):
        args = {"base_model": model} if teacher else {"model_path": model}
        sampler = tinker.ServiceClient().create_sampling_client(**args).result()
    for start in range(len(cache), len(jobs), 48):
        pending = []
        for ident, question, cap, temperature, seed in jobs[start:start + 48]:
            prompt = renderer.build_generation_prompt([{"role": "user", "content": question}])
            params = tinker.SamplingParams(temperature=temperature, top_p=1, max_tokens=cap,
                                           seed=seed, stop=renderer.get_stop_sequences())
            pending.append((ident, prompt.length, sampler.sample(prompt, 1, params)))
        for ident, tokens, future in pending:
            seq = future.result().sequences[0]
            msg, _ = renderer.parse_response(seq.tokens)
            cache.append(dict(id=ident, key=keys[len(cache)], text=strip_thinking(
                renderers.get_text_content(msg)).strip(), stop=seq.stop_reason,
                input_tokens=tokens, output_tokens=len(seq.tokens)))
        write_jsonl(path, cache)
        print(path, len(cache), "/", len(jobs), flush=True)
    return cache


def draws():
    rows = split_rows("training")
    jobs = [(r["id"], r["prompt"], 1024, 0.85, SEED + i * 3 + j)
            for i, r in enumerate(rows) for j in range(3)]
    responses = sample_jobs(jobs, ROOT / "draws.jsonl", info(PARENT)["checkpoint_path"])
    candidates = []
    for i, row in enumerate(rows):
        visible, passed = [], []
        for s in sorted(responses[i * 3:i * 3 + 3], key=lambda s: s["output_tokens"]):
            if s["stop"] == "length":
                continue
            program = tested_code(s["text"], row["tests"][:2])
            if program and program not in visible:
                visible.append(program)
                if tested_code(program, row["tests"]):
                    passed.append(program)
        if passed:
            weak = next((s for s in visible if s not in passed), passed[0])
            candidates.append(dict(id=row["id"], control=passed[0], weak=weak))
    write_jsonl(ROOT / "candidates.jsonl", candidates)
    print("Source-verified controls", len(candidates), flush=True)


def reference_code(row):
    return row["teacher_prompt"].split("An implementation from the training source follows:\n")[1].rsplit(
        "\n\nSolve the task", 1)[0].strip()


def witness_asserts(text, row):
    # Accept only literal arguments and literal expected values for the entry point.
    names = family_names(row)
    result = []
    for line in text.splitlines():
        if not line.strip().startswith("assert ") or len(line) > 1200:
            continue
        try:
            statement, = ast.parse(line.strip()).body
            cmp = statement.test
            call = cmp.left
            if not (isinstance(statement, ast.Assert) and isinstance(cmp, ast.Compare)
                    and len(cmp.ops) == 1 and isinstance(cmp.ops[0], ast.Eq)
                    and isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id.casefold().replace("_", "") in names and not call.keywords):
                continue
            for arg in [*call.args, cmp.comparators[0]]:
                ast.literal_eval(arg)
            result.append(ast.unparse(statement))
        except (AttributeError, SyntaxError, ValueError, TypeError):
            continue
    return list(dict.fromkeys(result))[:5]


def repairs():
    rows = {r["id"]: r for r in split_rows("training")}
    selected = read_jsonl(ROOT / "candidates.jsonl")
    jobs = []
    for i, item in enumerate(selected):
        r = rows[item["id"]]
        request = (r["prompt"] + "\n\nStudent implementation:\n" + item["weak"]
                   + "\n\nTraining-source reference implementation:\n" + reference_code(r)
                   + "\n\nFind valid inputs inside the explicit specification on which the student "
                   "returns a wrong answer. Ignore undefined behavior. Output up to five different "
                   "one-line assert statements of the form assert function(literal_args) == literal. "
                   "Only use deterministic cases with unambiguous expected values. Then give a "
                   "correct general implementation in one fenced Python block, without tests. "
                   "If there is no in-spec error, write NO WITNESS.")
        jobs.append((item["id"], request, 1100, 0, SEED + i))
    responses = sample_jobs(jobs, ROOT / "teacher.jsonl", TEACHER, teacher=True)
    certified = []
    for item, answer in zip(selected, responses, strict=True):
        r = rows[item["id"]]
        if answer["stop"] == "length" or "NO WITNESS" in answer["text"]:
            continue
        ref = reference_code(r)
        if not tested_code(ref, r["tests"]):
            continue
        witnesses = []
        orig = {ast.dump(ast.parse(t)) for t in r["tests"]}
        for test in witness_asserts(answer["text"], r):
            if ast.dump(ast.parse(test)) in orig:
                continue
            if tested_code(ref, [test]) and not tested_code(item["weak"], [test]):
                witnesses.append(test)
        if witnesses:
            fixed = tested_code(answer["text"], [*r["tests"], *witnesses])
            if fixed:
                certified.append(dict(id=item["id"], witnesses=witnesses, target=fixed))
    write_jsonl(ROOT / "witnesses.jsonl", certified)
    print("Verified teacher repairs", len(certified), flush=True)


def build(source_guided=False):
    rows = {r["id"]: r for r in split_rows("training")}
    prefix = "guided_" if source_guided else ""
    controls = {r["id"]: r["control"] for r in read_jsonl(ROOT / (prefix + "candidates.jsonl"))}
    fixes = read_jsonl(ROOT / (prefix + "witnesses.jsonl"))
    # Manual specification review is shared by both arms. The file records every decision.
    decisions = json.loads((ROOT / "spec_review.json").read_text())
    if set(decisions) != {r["id"] for r in fixes}:
        raise ValueError("Review the in-spec status of every witnessed input first")
    fixes = [r for r in fixes if decisions[r["id"]]["keep"]]
    if not fixes:
        raise ValueError("No in-spec repairs")
    replay = prepared_rows(REPLAY, "sft.jsonl")
    rng = random.Random(SEED)
    # Give each hard task one exposure and mix both unchanged replay tasks.
    per_task = max(16, len(fixes))
    common = []
    for task in ("math", "instruction"):
        common.extend(rng.sample([r for r in replay if r["task"] == task], per_task))
    # A repeated easy task would obscure the treatment on a small hard-case cohort.
    for arm in ("control", "repair"):
        data = common.copy()
        for fix in fixes:
            r = rows[fix["id"]]
            target = controls[r["id"]] if arm == "control" else fix["target"]
            data.append({k: r[k] for k in ("id", "dataset", "split", "task")} |
                        {"messages": pair(r["prompt"], target)})
        out = ROOT / arm / "data"
        write_jsonl(out / "sft.jsonl", data)
        write_json(out / "manifest.json", {
            "arm": arm, "revisions": json.loads((REFERENCE / "manifest.json").read_text())["revisions"],
            "counts": Counter(r["task"] for r in data),
            "files": {"sft.jsonl": file_sha256(out / "sft.jsonl")},
        })


def development(directory):
    rows = split_rows("dev")
    model = info(directory)["checkpoint_path"]
    ident = hashlib.sha256(model.encode()).hexdigest()[:16]
    out = ROOT / "development" / ident
    jobs = [(r["id"], r["prompt"], DEV_CAP[r["task"]], 0, SEED) for r in rows]
    responses = sample_jobs(jobs, out / "responses.jsonl", model)
    records = []
    for row, answer in zip(rows, responses, strict=True):
        passed = bool(verified_answer(row, answer["text"]))
        records.append({"id": row["id"], "task": row["task"], "passed": passed,
                        "capped": answer["stop"] == "length", "tokens": answer["output_tokens"]})
    write_json(out / "scores.json", {
        "checkpoint": model, "development_sha256": file_sha256(ROOT / "dev.jsonl"),
        "correct": Counter(r["task"] for r in records if r["passed"]),
        "total": Counter(r["task"] for r in records), "items": records,
    })
    print(directory, Counter(r["task"] for r in records if r["passed"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["split", "draws", "repairs", "build", "dev"])
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--source-guided", action="store_true", help="Build from the source-guided audit")
    args = parser.parse_args()
    if args.stage == "dev":
        if not args.directory:
            parser.error("dev requires a checkpoint directory")
        development(args.directory)
    elif args.stage == "build":
        build(args.source_guided)
    else:
        {"split": split_pool, "draws": draws, "repairs": repairs}[args.stage]()

