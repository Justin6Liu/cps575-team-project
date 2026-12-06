"""Run and evaluate one shuffled epoch over the three previously trained cohorts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.distill_multitask import tested_code
from experiments.evaluate_constraint_grpo import PARENT, evaluate, segment_cost
from experiments.math_grpo import cohorts
from finetune.data import MODEL, prepared_rows, write_json
from finetune.verify_eval import BENCHMARKS, scores

ROOT = Path("runs/full_mix")
OUT = Path("experiments/full_mix_results")
CODE = Path("runs/grpo_matched/data")
INSTRUCTION = Path("experiments/constraint_grpo_results")
STATE = "tinker://49b1f835-f01a-5c06-b505-6e6710180fcf:train:0/weights/finish-math-27183"
SEED = 27185


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-usd", type=float, default=25)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.evaluate_only and not (ROOT/"mixed/checkpoint_info.json").is_file():
        parser.error("Missing completed training run")
    math, _, _ = cohorts(SEED)
    pools = [math, prepared_rows(CODE,"train.jsonl"), prepared_rows(INSTRUCTION,"train.jsonl")]
    historical = [Path("runs/grpo_matched/math-penalty/settings.json"),
                  Path("runs/grpo_matched/code-binary/settings.json"),
                  Path("experiments/constraint_grpo_results/binary-settings.json")]
    for pool, settings, size in zip(pools,historical,(249,192,192),strict=True):
        ids = {r["id"] for r in pool}
        if len(pool) != size or len(ids) != size or ids != set(read(settings)["prompt_ids"]):
            raise ValueError(f"Training cohort differs from {settings}")
    if not tested_code("def inc(x): return x+1", ["assert inc(1)==2"]):
        raise RuntimeError("Isolated Python verifier unavailable")
    run = ROOT/"mixed"
    if not (run/"checkpoint_info.json").exists():
        subprocess.run([sys.executable,"-u","-m","experiments.math_grpo","train","--full-pool",
                        "--mixed","--shuffle-three-tasks","--instruction-partial","--instruction-data",str(INSTRUCTION),
                        "--code-data",str(CODE),"--truncation-penalty","0.1","--seed",str(SEED),
                        "--state",STATE,"--sampler",PARENT,"--training-budget-usd","20.8",
                        "--save-every","8","--output",str(run)],check=True)
    if sys.platform == "darwin":
        os.environ["MBPP_PYTHON_ROOT"] = sys.base_prefix
        os.environ["PATH"] = str(Path("experiments/macos-bin").resolve()) + os.pathsep + os.environ["PATH"]
    summary = read(run/"summary.json")
    trained = read(run/"checkpoint_info.json")
    last = summary["updates"]
    candidates = {r["step"]:r["sampler"] for r in read(run/"intermediate_samplers.json")}
    candidates[last] = trained["checkpoint_path"]
    cost = segment_cost(summary)
    def score(step, task):
        return evaluate(ROOT/"evaluated"/str(step)/(task+".json"), task, candidates[step],
                        root=ROOT, budget=args.budget_usd, training_usd=cost)

    parent = read(Path("experiments/constraint_grpo_results/binary-best.json"))
    parent_scores = scores(run, parent, PARENT)
    history = [dict(step=0, checkpoint_path=PARENT, **parent_scores)]
    # Score the final weights first so the fixed-step comparison is available immediately.
    for step in [last, *sorted(set(candidates) - {last})]:
        result = dict(checkpoint_path=candidates[step], base_model=MODEL, settings=parent["settings"])
        for task in BENCHMARKS:
            section = score(step, task)
            result[task] = {k: section[k] for k in ("metrics", "samples")}
        metrics = scores(run, result, candidates[step])
        write_json(OUT/f"step-{step}.json", result)
        history.append(dict(step=step, checkpoint_path=candidates[step], **metrics))
    for row in history:
        row["mean"] = sum(row[k] for k in BENCHMARKS)/len(BENCHMARKS)
    history.sort(key=lambda row: row["step"])
    winner = max(history, key=lambda row: row["mean"])
    best_trained = max(history[1:], key=lambda row: row["mean"])
    write_json(OUT/"mean-selection.json", dict(winner=winner, best_trained=best_trained,
               history=history, groups=summary["groups"], training_usd=cost,
               evaluation_usd=sum(read(p)["cost_usd"] for p in (ROOT/"evaluated").glob("*/*.json"))))
    log = Path("EXPERIMENTS.md")
    text = log.read_text()
    table_start = text.index("| Run and public evaluation", text.index("## Current GRPO results"))
    table_end = text.index("\n\n", table_start)
    lines = [line for line in text[table_start:table_end].splitlines()
             if not line.startswith("| [Three-task mix,")]
    for row in (best_trained, history[-1]):
        step = row["step"]
        if step == last and row is not best_trained and best_trained["step"] == last:
            continue
        label = "best trained mean" if row is best_trained else "final"
        fields = " | ".join(f"{row[k]*100:.2f}" for k in (*BENCHMARKS,"mean"))
        lines.append(f"| [Three-task mix, {label}]({OUT}/step-{step}.json) | Parent | {summary['groups']} | {step}/{last} | — | {fields} |")
    text = text[:table_start] + "\n".join(lines) + text[table_end:]
    text = text.replace("The mean winner is pending full evaluations of the other candidates.",
                        f"The highest three-task mean was {100*winner['mean']:.2f}% at step {winner['step']}. "
                        f"[All checkpoint means]({OUT}/mean-selection.json)")
    log.write_text(text)


if __name__ == "__main__":
    main()
