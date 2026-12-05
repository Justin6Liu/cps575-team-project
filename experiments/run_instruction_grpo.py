"""Run the instruction reward probe, single-task comparison and matched three-task trials."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from finetune.data import write_json

ROOT = Path("runs/instruction_grpo")
DATA = ["--instruction-data", "experiments/instruction_grpo_results"]
MIX = ["--mixed", "--code-data", "runs/grpo_matched/data"]


def run(name, module, args, suffix):
    with (ROOT / f"{name}.{suffix}.log").open("a") as log:
        subprocess.run([sys.executable, "-u", "-m", module, *map(str,args)], stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def arm(name, args):
    dest = ROOT / name
    if not (dest / "checkpoint_info.json").exists():
        run(name, "experiments.math_grpo", ["train", *DATA, *args, "--full-pool", "--eval-every",
            "2", "--output", dest], "train")
    if not (dest / "best_full_eval.json").exists():
        run(name, "experiments.evaluate_run", [dest, "--best-on-dev"], "eval")
    return json.loads((dest / "best_checkpoint.json").read_text())


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    if not (ROOT / "probe/summary.json").exists():
        run("probe", "experiments.math_grpo", ["probe", *DATA, "--instruction-partial",
            "--output", ROOT / "probe"], "probe")
    with ThreadPoolExecutor(2) as pool:
        binary, partial = list(pool.map(arm, ["instruction-binary", "instruction-partial"],
                                       [[], ["--instruction-partial"]]))
        # Avoid public benchmark selection. Equal strict counts favor the simpler reward.
        use_partial = partial["correct"] > binary["correct"]
        chosen = ["--instruction-partial"] if use_partial else []
        write_json(ROOT / "selection.json", dict(binary=binary["correct"], partial=partial["correct"],
                   selected="partial" if use_partial else "binary", criterion="strict development correct"))
        list(pool.map(arm, ["three-binary-math", "three-penalty-math"],
                      [[*MIX, *chosen], [*MIX, *chosen, "--truncation-penalty", "0.1"]]))
    arm("two-task-control", [*MIX, "--instruction-dev-only"])


if __name__ == "__main__":
    main()
