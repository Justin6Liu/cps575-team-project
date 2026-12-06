"""Evaluate saved large-mix checkpoints while training continues, sharing the final sweep's cache."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv

from experiments.evaluate_constraint_grpo import evaluate, segment_cost
from experiments.run_full_mix import read
from finetune.data import write_json
from finetune.verify_eval import BENCHMARKS


def main():
    load_dotenv()
    if sys.platform == "darwin":
        os.environ["MBPP_PYTHON_ROOT"] = sys.base_prefix
        os.environ["PATH"] = str(Path("experiments/macos-bin").resolve()) + os.pathsep + os.environ["PATH"]
    root = Path("runs/balanced_round3")
    run = root/"continuation"
    previous = read(Path("experiments/balanced_round2_results/selection.json"))
    train_cap = 100 - previous["training_usd"] - previous["evaluation_usd"] - 28
    history = []
    with (root/"live-eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (run/"summary.json").exists():
            snapshots = run/"intermediate_samplers.json"
            if not snapshots.exists():
                time.sleep(15)
                continue
            for pair in read(snapshots)[len(history):]:
                row = {"step": pair["step"], "sampler":pair["sampler"]}
                for task, (_, key) in BENCHMARKS.items():
                    # Give the existing final sweep time to take over, including a budget stop.
                    with (run/"steps.jsonl").open() as stream:
                        batches = [json.loads(line) for line in stream if line.endswith("\n")]
                    if ((run/"summary.json").exists() or len(batches) >= 228
                            or sum(segment_cost(batch) for batch in batches) >= train_cap - 5):
                        return
                    cache = root/"evaluated"/str(row["step"])/(task+".json")
                    try:
                        data = evaluate(cache,task,row["sampler"],root=root,budget=28,training_usd=0)
                    except RuntimeError as exc:
                        if "Remaining budget" not in str(exc):
                            raise
                        print("Reached the live evaluation allowance; handing off to final sweep.", flush=True)
                        return
                    row[task] = data["metrics"][key]
                    print(f"Step {row['step']} {task}: {row[task]:.2%}",flush=True)
                row["mean"] = sum(row[k] for k in BENCHMARKS)/len(BENCHMARKS)
                history.append(row)
                write_json(root/"live-metrics.json",history)
            time.sleep(15)


if __name__ == "__main__":
    main()
