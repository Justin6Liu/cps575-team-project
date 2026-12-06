"""Evaluate saved constraint-GRPO candidates, then score each IFEval winner on math and code."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from inspect_ai.log import read_eval_log
from evaluation import eval_code, eval_ifeval, eval_math
from evaluation.eval_all import MAX_TOKENS
from finetune.data import MODEL, RENDERER, write_json
from finetune.verify_eval import BENCHMARKS

ROOT = Path("runs/constraint_grpo")
PARENT = "tinker://224d0f1f-0c12-55db-b8c1-7c7a32ea08b5:train:0/sampler_weights/finish-math-27183"
TASKS = {"ifeval": eval_ifeval.run, "math500": eval_math.run, "mbpp": eval_code.run}


def training_cost():
    dollars = 0.
    for arm in ("binary", "partial"):
        for segment in (ROOT/arm, ROOT/arm/"remainder"):
            summary = segment/"summary.json"
            if summary.exists():
                dollars += segment_cost(json.loads(summary.read_text()))
    return dollars


def segment_cost(values):
    return (0.30 * (values["input_tokens"] + values["reference_input_tokens"])
            + 0.807 * values["output_tokens"] + 1.463 * values["training_input_tokens"]) / 1e6


def evaluate(path, task, sampler, *, root=ROOT, budget=15, training_usd=None):
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["checkpoint_path"] != sampler:
            raise ValueError("Cached evaluation has different weights")
        return cached
    count, metric = BENCHMARKS[task]
    spent = sum(json.loads(p.read_text())["cost_usd"] for p in (root/"evaluated").glob("*/*.json"))
    # All candidates use the same course prompts. Allow a margin over recorded input lengths.
    inputs = {"ifeval": 30000, "math500": 90000, "mbpp": 210000}[task]
    bound = (0.30 * inputs + 0.807 * count * MAX_TOKENS[task])/1e6
    if training_usd is None:
        training_usd = training_cost()
    if training_usd + spent + bound > budget:
        raise RuntimeError("Remaining budget cannot cover this benchmark at its generation cap")
    log_dir = tempfile.mkdtemp(prefix="inspect-", dir=root)
    args = argparse.Namespace(checkpoint_path=sampler, base_model=MODEL, renderer_name=RENDERER,
                              temperature=0., top_p=1., max_tokens=MAX_TOKENS[task], limit=None,
                              log_dir=log_dir, verbose=False)
    data = asyncio.run(TASKS[task](args))
    log_file, = Path(log_dir).glob("*.eval")
    log = read_eval_log(log_file)
    if (log.status != "success" or len(log.samples or []) != count
            or any(s.error or not s.scores for s in log.samples)
            or len({s["id"] for s in data["samples"]}) != count
            or not math.isfinite(data["metrics"][metric])):
        raise ValueError(f"Incomplete {task} evaluation at {log_file}")
    usage, = log.stats.model_usage.values()
    result = dict(checkpoint_path=sampler, cost_usd=(usage.input_tokens*.30 + usage.output_tokens*.807)/1e6,
                  **data)
    write_json(path,result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if sys.platform == "darwin":
        os.environ["MBPP_PYTHON_ROOT"] = sys.base_prefix
        os.environ["PATH"] = str(Path("experiments/macos-bin").resolve()) + os.pathsep + os.environ["PATH"]
    results = ROOT/"evaluated"
    base = evaluate(results/"parent"/"ifeval.json", "ifeval", PARENT)
    if args.baseline_only:
        return
    for arm in ("binary","partial"):
        run = ROOT/arm
        checkpoints = {0: PARENT}
        saved = run/"intermediate_samplers.json"
        if saved.exists():
            checkpoints.update({r["step"]: r["sampler"] for r in json.loads(saved.read_text())})
        final = json.loads((run/"checkpoint_info.json").read_text())
        checkpoints[final["training"]["steps"]] = final["checkpoint_path"]
        if json.loads((run/"summary.json").read_text())["groups"] < 192:
            end = run/"remainder"
            while not (end/"checkpoint_info.json").exists():
                if (run/"resume_failed").exists():
                    raise RuntimeError(f"{arm} training continuation failed")
                time.sleep(10)
            if final["training"]["steps"] % 8:
                checkpoints.pop(final["training"]["steps"])
            saved = end/"intermediate_samplers.json"
            if saved.exists():
                checkpoints.update({r["step"]: r["sampler"] for r in json.loads(saved.read_text())})
            last = json.loads((end/"checkpoint_info.json").read_text())
            checkpoints[last["training"]["steps"]] = last["checkpoint_path"]
        history = []
        for step, sampler in sorted(checkpoints.items()):
            folder = results/(f"{arm}-{step}" if step else "parent")
            score = evaluate(folder/"ifeval.json","ifeval",sampler) if step else base
            history.append(dict(step=step,checkpoint_path=sampler,ifeval=score["metrics"][BENCHMARKS["ifeval"][1]]))
        best = max(history,key=lambda r:r["ifeval"])
        write_json(run/"public_selection.json",dict(best=best,history=history))
    for arm in ("binary","partial"):
        run = ROOT/arm
        best = json.loads((run/"public_selection.json").read_text())["best"]
        folder = results/(f"{arm}-{best['step']}" if best["step"] else "parent")
        result = dict(checkpoint_path=best["checkpoint_path"], base_model=MODEL,
                      settings=dict(renderer_name=RENDERER,temperature=0.,top_p=1.,max_tokens=MAX_TOKENS,limit=None))
        for task in TASKS:
            data = evaluate(folder/(task+".json"),task,best["checkpoint_path"])
            result[task] = {k:data[k] for k in ("metrics","samples")}
        write_json(run/"best_full_eval.json",result)


if __name__ == "__main__":
    main()
