"""Run and evaluate one shuffled epoch over the three previously trained cohorts."""
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluation.eval_all import MAX_TOKENS
from experiments.distill_multitask import tested_code
from experiments.evaluate_constraint_grpo import PARENT, evaluate, segment_cost
from experiments.math_grpo import cohorts
from finetune.data import MODEL, RENDERER, prepared_rows, write_json
from finetune.verify_eval import scores

ROOT = Path("runs/full_mix")
OUT = Path("experiments/full_mix_results")
CODE = Path("runs/grpo_matched/data")
INSTRUCTION = Path("experiments/constraint_grpo_results")
STATE = "tinker://49b1f835-f01a-5c06-b505-6e6710180fcf:train:0/weights/finish-math-27183"
SEED = 27185


def read(path):
    return json.loads(path.read_text())


def main():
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
    def score(step,task):
        return evaluate(ROOT/"evaluated"/str(step)/(task+".json"),task,candidates[step],
                        root=ROOT,budget=25,training_usd=cost)
    history = []
    for step in sorted(candidates):
        result = score(step,"ifeval")
        history.append(dict(step=step,checkpoint_path=candidates[step],ifeval=result["metrics"]["google/IFEval/final_acc"]))
    best = max(history,key=lambda r:r["ifeval"])
    final = history[-1]
    winner = best["step"]
    result = dict(checkpoint_path=candidates[winner],base_model=MODEL,
                  settings=dict(renderer_name=RENDERER,temperature=0.,top_p=1.,max_tokens=MAX_TOKENS,limit=None))
    for task in MAX_TOKENS:
        section = score(winner,task)
        result[task] = {k:section[k] for k in ("metrics","samples")}
    metrics = scores(run,result,candidates[winner])
    write_json(OUT/"best-trained.json",result)
    write_json(OUT/"final-ifeval.json",score(last,"ifeval"))
    base = read(Path("experiments/constraint_grpo_results/parent-ifeval.json"))
    assert base["checkpoint_path"] == PARENT
    write_json(OUT/"history.json",dict(parent=base["metrics"]["google/IFEval/final_acc"],history=history,
               groups=summary["groups"],training_usd=cost,
               evaluation_usd=sum(read(p)["cost_usd"] for p in (ROOT/"evaluated").glob("*/*.json"))))
    log = Path("EXPERIMENTS.md")
    text = log.read_text()
    if "](experiments/full_mix_results/best-trained.json)" not in text:
        vals = list(metrics.values())
        fields = " | ".join(f"{100*v:.2f}" for v in [*vals,sum(vals)/3])
        rows = f"| [Three-task mix, best trained]({OUT}/best-trained.json) | Parent | {summary['groups']} | IFEval best trained {winner}/{last} | — | {fields} |\n"
        if last != winner:
            rows += f"| [Three-task mix, final]({OUT}/final-ifeval.json) | Parent | {summary['groups']} | Final {last}/{last} | — | {100*final['ifeval']:.2f} | — | — | — |\n"
        table_start = text.index("| Run and public evaluation", text.index("## Current GRPO results"))
        table_end = text.index("\n\n", table_start)
        log.write_text(text[:table_end] + "\n" + rows.rstrip("\n") + text[table_end:])


if __name__ == "__main__":
    main()
