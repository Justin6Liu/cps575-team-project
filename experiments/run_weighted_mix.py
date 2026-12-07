"""Continue from a selected mixed-task checkpoint and retain paired best-mean and latest checkpoints."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from dotenv import load_dotenv
import tinker
from experiments.distill_multitask import tested_code
from experiments.evaluate_constraint_grpo import evaluate, segment_cost
from experiments.prepare_weighted_mix import ROOT, OUT, SEED
from experiments.run_full_mix import CODE, INSTRUCTION, read
from finetune.data import MODEL, write_json
from finetune.verify_eval import BENCHMARKS, scores


def retain(rest, pair):
    run = tinker.types.ParsedCheckpointTinkerPath.from_tinker_path(pair["state"]).training_run_id
    for path in (pair["state"], pair["sampler"]):
        rest.set_checkpoint_ttl_from_tinker_path(path, ttl_seconds=None).result()
    live = {r.tinker_path:r for r in rest.list_checkpoints(run).result().checkpoints}
    if any(live[pair[key]].expires_at is not None for key in ("state", "sampler")):
        raise RuntimeError("Could not verify permanent retention")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--from-balanced-final", action="store_true", help="Use fresh balanced prompts from the step-72 parent")
    modes.add_argument("--balanced", action="store_true", help="Use the 288-prompt equal-task continuation")
    modes.add_argument("--large-balanced", action="store_true", help="Continue the latest balanced model on 2016 fresh prompts")
    parser.add_argument("--resume-snapshot",action="store_true")
    parser.add_argument("--replay-dir", type=Path, help="Reproduce the final round using archived inputs and a fresh output directory")
    parser.add_argument("--plan", action="store_true", help="Validate the replay inputs and print settings without using Tinker")
    args = parser.parse_args()
    if args.plan and not args.replay_dir:
        parser.error("--plan requires --replay-dir")
    if args.replay_dir and (not args.large_balanced or args.resume_snapshot):
        parser.error("--replay-dir is for a fresh --large-balanced run")
    if args.resume_snapshot and not args.large_balanced:
        parser.error("Snapshot recovery requires --large-balanced")
    budget = 20
    training_options = []
    parent_eval = Path("experiments/full_mix_results/step-158.json")
    parent_label = "Mix 158"
    if args.from_balanced_final or args.large_balanced:
        root, out = Path("runs/balanced_round2"), Path("experiments/balanced_round2_results")
        groups, title, parent_label = 288, "Fresh balanced continuation", "Balanced 72"
        prior = read(Path("experiments/balanced_mix_results/selection.json"))["latest"]
        parent_eval = Path("experiments/balanced_mix_results/step-72.json")
        if args.large_balanced:
            root, out = Path("runs/balanced_round3"), Path("experiments/balanced_round3_results")
            groups, title, parent_label = 2016, "Large balanced continuation", "Fresh balanced 72"
            previous = read(Path("experiments/balanced_round2_results/selection.json"))
            prior = previous["latest"]
            parent_eval = Path("experiments/balanced_round2_results/step-72.json")
            budget = 100 - previous["training_usd"] - previous["evaluation_usd"]
            # Reserve $28 for all 42 scheduled three-benchmark evaluations.
            training_options = ["--training-budget-usd", str(budget-28), "--candidate-ttl", "259200"]
        if prior["step"] != 72 or prior["sampler"] != read(parent_eval)["checkpoint_path"]:
            raise ValueError("Expected the evaluated step-72 parent")
        start = {"state_path":prior["state"], "checkpoint_path":prior["sampler"]}
    elif args.balanced:
        from experiments.prepare_balanced_mix import BALANCED_ROOT, BALANCED_OUT
        root, out, groups, title = BALANCED_ROOT, BALANCED_OUT, 288, "Balanced continuation"
    else:
        root, out, groups, title = ROOT, OUT, 192, "Weighted continuation"
    if not (args.from_balanced_final or args.large_balanced):
        start = read(Path("runs/full_mix/mixed/checkpoint_info.json"))
    cohort = out
    if args.replay_dir:
        training_options.extend(["--snapshot-eval-budget", "28"])
        root = args.replay_dir
        out = root/"results"
        if root.exists():
            parser.error("Choose a new --replay-dir")
    if args.resume_snapshot:
        training_options.append("--resume-snapshot")
    load_dotenv()
    if sys.platform == "darwin":
        os.environ["MBPP_PYTHON_ROOT"] = sys.base_prefix
        os.environ["PATH"] = str(Path("experiments/macos-bin").resolve()) + os.pathsep + os.environ["PATH"]
    if not args.plan and not tested_code("def inc(x): return x+1", ["assert inc(1)==2"]):
        raise RuntimeError("Isolated code verifier unavailable")
    run = root/"continuation"
    if not (run/"checkpoint_info.json").exists():
        subprocess.run([sys.executable,"-u","-m","experiments.math_grpo","plan" if args.plan else "train","--full-pool",
                        "--mixed","--shuffle-three-tasks","--instruction-partial","--instruction-data",str(INSTRUCTION),
                        *([] if args.replay_dir else ["--code-data",str(CODE)]),"--ordered-mix",str(cohort),"--truncation-penalty","0.1",
                        "--seed",str(SEED),"--state",start["state_path"],"--sampler",start["checkpoint_path"],
                        "--save-every","12","--save-paired",*training_options,"--output",str(run)],check=True)
    if args.plan:
        return
    summary = read(run/"summary.json")
    if summary["groups"] != groups and not args.large_balanced:
        raise RuntimeError("Training did not process the intended cohort")
    groups = summary["groups"]
    end = read(run/"checkpoint_info.json")
    latest = dict(step=summary["updates"],state=end["state_path"],sampler=end["checkpoint_path"])
    rest = tinker.RestClient()
    retain(rest, latest)
    pairs = {p["step"]:p for p in read(run/"intermediate_samplers.json")}
    pairs[latest["step"]] = latest
    parent = read(parent_eval)
    history = []
    for step, pair in sorted(pairs.items()):
        result = dict(checkpoint_path=pair["sampler"],base_model=MODEL,settings=parent["settings"])
        for task in BENCHMARKS:
            section = evaluate(root/"evaluated"/str(step)/(task+".json"),task,pair["sampler"],
                               root=root,budget=budget,training_usd=segment_cost(summary))
            result[task] = {k:section[k] for k in ("metrics","samples")}
        path = out/f"step-{step}.json"
        metrics = scores(path,result,pair["sampler"])
        write_json(path,result)
        history.append(dict(**pair,**metrics,mean=sum(metrics.values())/len(metrics)))
    best = max(history,key=lambda x:x["mean"])
    if best["step"] != latest["step"]:
        retain(rest,best)
    write_json(out/"selection.json", dict(best=best, latest=history[-1], history=history,
               training_usd=segment_cost(summary), evaluation_usd=sum(read(p)["cost_usd"]
               for p in (root/"evaluated").glob("*/*.json"))))
    # Other pairs were created with a one-day TTL and expire automatically.
    if args.replay_dir:
        return
    log = Path("EXPERIMENTS.md")
    doc = log.read_text()
    pos = doc.index("\n\n", doc.index("| Run and public evaluation"))
    lines = []
    for row in history:
        step = row["step"]
        if step in (best["step"],latest["step"]):
            label = "best mean" if step == best["step"] else "final"
            if step == best["step"] == latest["step"]:
                label = "best mean and final"
            fields = " | ".join(f"{100*row[k]:.2f}" for k in (*BENCHMARKS,"mean"))
            lines.append(f"| [{title}, {label}]({out}/step-{step}.json) | {parent_label} | {groups} | {step}/{latest['step']} | — | {fields} |")
    if f"| [{title}," not in doc:
        log.write_text(doc[:pos]+"\n"+"\n".join(lines)+doc[pos:])


if __name__ == "__main__":
    main()
