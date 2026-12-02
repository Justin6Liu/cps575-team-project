"""Check that the SFT and distillation results form a complete, matched comparison."""

import argparse
import json
import math
from pathlib import Path

from finetune.data import MODEL, RENDERER

BENCHMARKS = {
    "ifeval": (541, "google/IFEval/final_acc"),
    "math500": (500, "math500/accuracy"),
    "mbpp": (257, "mbpp/accuracy"),
}


def scores(path, result, expected_checkpoint):
    if result["base_model"] != MODEL or result["checkpoint_path"] != expected_checkpoint:
        raise ValueError(f"{path}: unexpected model or checkpoint")
    settings = result["settings"]
    if settings["renderer_name"] != RENDERER or settings["limit"] is not None:
        raise ValueError(f"{path}: expected a full {RENDERER} evaluation")
    output = {}
    for task, (expected_count, metric) in BENCHMARKS.items():
        section = result.get(task) or {}
        samples = section.get("samples") or []
        if section.get("error") or len({sample["id"] for sample in samples}) != expected_count:
            raise ValueError(f"{path}: incomplete {task} results")
        if len(samples) != expected_count:
            raise ValueError(f"{path}: duplicate {task} results")
        score = section.get("metrics", {}).get(metric)
        if not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{path}: invalid {metric}")
        output[task] = score
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-results", type=Path, required=True)
    parser.add_argument("--extension-results", type=Path, required=True)
    parser.add_argument("--sft-run", type=Path, required=True)
    parser.add_argument("--extension-run", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.sft_run.read_text())
    extension = json.loads(args.extension_run.read_text())
    if (
        baseline["stage"] != "sft" or extension["stage"] != "distillation"
        or extension["resumed_from"] != baseline["state_path"]
        or not baseline["published"] or not extension["published"]
    ):
        parser.error("Expected published checkpoints from a baseline and its distillation continuation")
    sft_results = json.loads(args.sft_results.read_text())
    extension_results = json.loads(args.extension_results.read_text())
    if sft_results["settings"] != extension_results["settings"]:
        parser.error("Evaluation settings differ between checkpoints")
    sft_scores = scores(args.sft_results, sft_results, baseline["checkpoint_path"])
    extension_scores = scores(args.extension_results, extension_results, extension["checkpoint_path"])
    for task in BENCHMARKS:
        sft_ids = {sample["id"] for sample in sft_results[task]["samples"]}
        extension_ids = {sample["id"] for sample in extension_results[task]["samples"]}
        if sft_ids != extension_ids:
            parser.error(f"The {task} sample IDs differ between checkpoints")
    print(f"{'Benchmark':<12} {'SFT':>8} {'Distilled':>10} {'Change (pp)':>12}")
    for task, before in sft_scores.items():
        after = extension_scores[task]
        print(f"{task:<12} {before:>8.2%} {after:>10.2%} {(after - before) * 100:>+12.2f}")


if __name__ == "__main__":
    main()
