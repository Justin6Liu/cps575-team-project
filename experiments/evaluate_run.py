"""Run the course evaluation and check that every benchmark sample was scored."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

from inspect_ai.log import list_eval_logs, read_eval_log

from finetune.verify_eval import BENCHMARKS, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training directory containing checkpoint_info.json")
    parser.add_argument("--best-on-dev", action="store_true", help="Evaluate the development-selected sampler")
    args = parser.parse_args()
    run = args.run.resolve()
    metadata = "best_checkpoint.json" if args.best_on_dev else "checkpoint_info.json"
    checkpoint = json.loads((run / metadata).read_text())["checkpoint_path"]
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    if sys.platform == "darwin":
        bin_dir = root / "experiments/macos-bin"
        env["MBPP_PYTHON_ROOT"] = sys.base_prefix
        env["PATH"] = os.pathsep.join([str(bin_dir), env["PATH"]])
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                ["python", "-c", "import math, os; assert math.isqrt(144) == 12; "
                 "assert 'TINKER_API_KEY' not in os.environ"],
                cwd=directory, env=env, check=True,
            )
    # Each attempt has its own log directory so stale logs cannot validate a retry.
    log_dir = Path(tempfile.mkdtemp(prefix="eval-", dir=run))
    candidate = log_dir / "result.json"
    subprocess.run(
        [sys.executable, "-m", "evaluation.eval_all", "--checkpoint_path", checkpoint,
         "--log_dir", str(log_dir), "--output_path", str(candidate)],
        cwd=root, env=env, check=True,
    )
    result = json.loads(candidate.read_text())
    measured = scores(candidate, result, checkpoint)
    reference = json.loads((root / "results/extension_results.json").read_text())
    if reference["settings"] != result["settings"]:
        raise ValueError("Evaluation settings differ from the submitted pilot")
    for task in BENCHMARKS:
        ids = {sample["id"] for sample in result[task]["samples"]}
        if ids != {sample["id"] for sample in reference[task]["samples"]}:
            raise ValueError(f"Evaluation sample IDs changed for {task}")
    logs = list_eval_logs(str(log_dir), formats=["eval"])
    if len(logs) != len(BENCHMARKS):
        raise ValueError(f"Expected three Inspect logs, found {len(logs)}")
    for item in logs:
        log = read_eval_log(item)
        if log.status != "success" or not log.samples or any(
            sample.error or not sample.scores for sample in log.samples
        ):
            raise ValueError(f"Incomplete or errored samples in {item.name}")
    destination = run / ("best_full_eval.json" if args.best_on_dev else "full_eval.json")
    candidate.replace(destination)
    print(f"{destination}: {measured}; mean {mean(measured.values()):.4%}")


if __name__ == "__main__":
    main()
