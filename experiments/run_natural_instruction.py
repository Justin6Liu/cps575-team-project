"""Calibrate and evaluate the content gate before training the two natural-instruction arms."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.natural_instruction import OUT
from experiments.natural_instruction_judge import content_pass, grade
from finetune.data import prepared_rows, read_jsonl, write_json

ROOT = Path("runs/natural_instruction")


def main():
    probe = prepared_rows(OUT, "probe.jsonl")
    responses = {r["id"]: r["text"] for r in read_jsonl(ROOT / "probe-responses.jsonl")}
    if len(responses) != 8 * len(probe):
        raise ValueError("Incomplete common probe sample")
    with ThreadPoolExecutor(8) as pool:
        # Every probe category is represented. Unrelated references are negative controls.
        pos = list(pool.map(content_pass, probe[:8], [r["reference"] for r in probe[:8]]))
        neg = list(pool.map(content_pass, probe[:8], [r["reference"] for r in probe[8:16]]))
        write_json(ROOT/"calibration.json",dict(positive=pos,negative=neg))
        if sum(pos)<7 or sum(neg)>1:
            raise ValueError("Content judge failed calibration; inspect before spending on training")
        totals = dict(binary_groups=0,partial_groups=0,extra_groups=0,draws=0)
        for r in probe:
            r["partial_weight"]=0.2
            vals=list(pool.map(grade,[r]*8,[responses[f"{r['id']}/{i}"] for i in range(8)]))
            binary={int(v[0]) for v in vals}
            partial={1. if v[0] else v[1] for v in vals}
            totals["binary_groups"]+=len(binary)>1
            totals["partial_groups"]+=len(partial)>1
            totals["extra_groups"]+=len(binary)==1 and len(partial)>1
            totals["draws"]+=len(vals)
    write_json(ROOT/"probe_scores.json",totals)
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
