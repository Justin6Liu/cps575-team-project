"""Run the two matched short-function GRPO arms from the shared project parent."""
import gzip
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

from finetune.data import file_sha256, prepared_rows, write_json, write_jsonl

ARCHIVE = Path(__file__).resolve().parent / "kodcode_short"
ROOT = Path("runs/kodcode_grpo")
DATA = ROOT / "data"


def prepare():
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    payload = gzip.decompress((ARCHIVE / "pool.jsonl.gz").read_bytes())
    if hashlib.sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError("KodCode pool differs from the screened archive")
    rows = []
    rng = random.Random(27185)
    for line in payload.splitlines():
        row = json.loads(line)
        tests = list(row["tests"])
        rng.shuffle(tests)
        prompt = row["prompt"] + "\n\nExample calls:\n" + "\n".join(tests[:2])
        rows.append(dict(id="kodcode:" + row["id"], dataset=manifest["dataset"], task="code",
                         split="train", tests=tests, prompt=prompt + "\nReturn a standard-library Python implementation."))
    rng.shuffle(rows)
    dev = prepared_rows(Path("runs/grpo_matched/data"), "dev.jsonl")
    for name, items in [("train.jsonl",rows),("dev.jsonl",dev)]:
        write_jsonl(DATA / name, items)
    write_json(DATA/"manifest.json",dict(seed=27185,source=manifest,
               files={name:file_sha256(DATA/name) for name in ("train.jsonl","dev.jsonl")}))


def main():
    prepare()
    for name, extra in [("kodcode-binary", []), ("kodcode-partial", ["--code-partial-weight", "0.2"])]:
        run = ROOT / name
        if not (run / "checkpoint_info.json").exists():
            with (ROOT / (name+".train.log")).open("a") as log:
                subprocess.run([sys.executable, "-u", "-m", "experiments.math_grpo", "train",
                                "--code-data", str(DATA), "--full-pool", "--eval-every", "2",
                                "--output", str(run), *extra], stdout=log, stderr=subprocess.STDOUT, check=True)
        if not (run / "best_full_eval.json").exists():
            with (ROOT / (name+".eval.log")).open("a") as log:
                subprocess.run([sys.executable, "-m", "experiments.evaluate_run", str(run), "--best-on-dev"],
                               stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
