"""Freeze a stratified AllenAI training cohort and score its native constraints."""
import argparse
import ast
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
from instruction_following_eval.evaluation import ensure_nltk_resource, test_instruction_following
from instruction_following_eval.instructions_registry import INSTRUCTION_DICT, INSTRUCTION_CONFLICTS

from experiments.prepare_continuation import shingles
from finetune.data import file_sha256, prompt_key, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts
from datasets import load_dataset

OUT = Path("experiments/constraint_grpo_results")
SOURCE = "allenai/IF_multi_constraints_upto5"
REV = "2e3a77407b7fce69f95b248d64a884e3ae1c2423"
initialize_checker = lru_cache(maxsize=1)(ensure_nltk_resource)


def reward(row, text, partial):
    initialize_checker()
    example = dict(key=row["id"], prompt=row["prompt"], instruction_id_list=row["instruction_ids"],
                   kwargs=dict(enumerate(row["parameters"])))
    def flags(strict):
        return test_instruction_following(example, text, strict=strict).follow_instruction_list
    strict = flags(True)
    full = all(strict)
    if full or not partial:
        return full, 0.
    loose = flags(False)
    return False, (sum(strict)/len(strict) + all(loose) + sum(loose)/len(loose))/4


def prepare(path, output=OUT, *, prior=(), counts=(108, 64, 20), seed=27185):
    revisions = json.loads(Path("experiments/plans/pool_manifest.json").read_text())["revisions"]
    blocked = load_benchmark_prompts(revisions)
    public = load_dataset("google/IFEval", revision=revisions["google/IFEval"], split="train")
    families = {i for row in public for i in row["instruction_id_list"]}
    held = [shingles(row["prompt"]) for row in public]
    seen = set()
    prior_ids = {r["id"] for r in prior}
    held.extend(shingles(r["prompt"]) for r in prior)
    candidates = []
    rng = random.Random(seed)
    for raw in pq.read_table(path).to_pylist():
        if raw["key"] in prior_ids or not raw["key"].startswith("personahub_"):
            continue
        spec = ast.literal_eval(raw["ground_truth"])[0]
        ids = spec["instruction_id"]
        if not 1 <= len(ids) <= 3 or not set(ids) <= families:
            continue
        if any(b in INSTRUCTION_CONFLICTS.get(a, ()) for j,a in enumerate(ids) for k,b in enumerate(ids) if j != k):
            continue
        q = raw["messages"][0]["content"].strip()
        suffix = " ".join(raw["constraint"].split("\t")).strip()
        if not suffix or not q.endswith(suffix) or len(q)>1600:
            continue
        base = q[:-len(suffix)].strip()
        key = prompt_key(base)
        if not key or key in seen or blocked.overlaps(base) or blocked.overlaps(q):
            continue
        params = [v or {} for v in spec["kwargs"]]
        def arguments(seed):
            random.seed(seed)
            values = []
            for name, kw in zip(ids,params,strict=True):
                obj = INSTRUCTION_DICT[name](name)
                obj.build_description(**kw)
                values.append(obj.get_instruction_args())
            return values
        if arguments(11) != arguments(29):
            continue
        seen.add(key)
        candidates.append((base,dict(id=raw["key"],dataset=SOURCE,split="train",task="instruction",
                                     prompt=q,instruction_ids=ids,parameters=params)))
    rng.shuffle(candidates)
    rows = []
    covered = set()
    for depth, count in enumerate(counts, start=1):
        pool = [(q,r) for q,r in candidates if len(r["instruction_ids"])==depth]
        for _ in range(count):
            while pool:
                index = max(range(len(pool)),key=lambda j: len(set(pool[j][1]["instruction_ids"])-covered))
                base,row = pool.pop(index)
                grams = shingles(base)
                if grams and not any(len(grams & g)>=.75*max(1,min(len(grams),len(g))) for g in held):
                    break
            else:
                raise ValueError("Insufficient training candidates")
            held.append(grams)
            covered.update(row["instruction_ids"])
            rows.append(row)
    assert covered == families and len({r["id"] for r in rows})==sum(counts)
    rng.shuffle(rows)
    for row in rows:
        reward(row,"Example response.",True)
    write_jsonl(output/"train.jsonl",rows)
    write_jsonl(output/"dev.jsonl",[])
    write_json(output/"manifest.json",dict(dataset=SOURCE,revision=REV,source_sha256=file_sha256(path),
        seed=seed, depths=Counter(len(r["instruction_ids"]) for r in rows),
        families=sorted(covered),files={n:file_sha256(output/n) for n in ["train.jsonl","dev.jsonl"]}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet",type=Path)
    prepare(parser.parse_args().parquet)
