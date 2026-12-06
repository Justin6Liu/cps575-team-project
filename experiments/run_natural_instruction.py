"""Score the common rule-reward probe before training the two natural-instruction arms."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from experiments.natural_instruction import OUT, rule_reward
from finetune.data import prepared_rows, read_jsonl, write_json

ROOT = Path("runs/natural_instruction")


def main():
    probe = prepared_rows(OUT, "probe.jsonl")
    responses = {r["id"]: r["text"] for r in read_jsonl(ROOT / "probe-responses.jsonl")}
    if len(responses) != 8 * len(probe):
        raise ValueError("Incomplete common probe sample")
    totals = Counter()
    for row in probe:
        rewards = [rule_reward(row, responses[f"{row['id']}/{i}"], 0.2) for i in range(8)]
        binary = {full for full, _ in rewards}
        partial = {1. if full else credit for full, credit in rewards}
        totals["binary_groups"] += len(binary) > 1
        totals["partial_groups"] += len(partial) > 1
        totals["extra_groups"] += len(binary) == 1 and len(partial) > 1
        totals["full_passes"] += sum(full for full, _ in rewards)
        totals["partial_passes"] += sum(credit > 0 for _, credit in rewards)
        totals["draws"] += len(rewards)
    write_json(ROOT/"probe_scores.json",dict(totals))
    print(dict(totals), flush=True)
    if not totals["partial_groups"]:
        raise RuntimeError("No informative probe groups")
    for name,options in [("binary",[]),("partial",["--instruction-partial"])]:
        dest=ROOT/name
        if not (dest/"checkpoint_info.json").exists():
            with (ROOT/(name+".train.log")).open("a") as log:
                subprocess.run([sys.executable,"-u","-m","experiments.math_grpo","train","--instruction-data",
                                str(OUT),"--full-pool","--eval-every","2","--output",str(dest),*options],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        if not (dest/"best_full_eval.json").exists():
            with (ROOT/(name+".eval.log")).open("a") as log:
                subprocess.run([sys.executable,"-m","experiments.evaluate_run",str(dest),"--best-on-dev"],
                               stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__ == "__main__":
    main()
