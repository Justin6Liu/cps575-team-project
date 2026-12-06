"""Screen short Magpie-prefill Python functions from the KodCode training split."""
import ast
import json
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from experiments.distill_multitask import tested_code
from experiments.prepare_continuation import shingles
from experiments.repair_code import overlaps
from finetune.data import file_sha256, prompt_key, write_json, write_jsonl
from finetune.prepare_data import load_benchmark_prompts

DATASET = "KodCode/KodCode-Light-RL-10K"
REV = "dcf78a8bbba9a613b596ce993c4921a38687dfcc"
OUT = Path("runs/kodcode_short")


def key(name):
    return name.casefold().replace("_", "")


def assertion_key(test):
    node = ast.parse(test).body[0]
    if not isinstance(node, ast.Assert):
        return ""
    for call in ast.walk(node.test):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
            call.func.id = "function"
    return ast.dump(node.test)


def candidate(r):
    solution = ast.parse(r["solution"])
    funcs = [n for n in solution.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1:
        return None
    name = funcs[0].name
    tests = []
    for node in ast.parse(r["test"]).body:
        if (isinstance(node, ast.ImportFrom) and node.module == "solution"
                and all(a.name == name and not a.asname for a in node.names)):
            continue
        if (not isinstance(node,ast.FunctionDef) or not node.name.startswith("test_")
                or node.args.args or node.decorator_list):
            return None
        for stmt in node.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value,str):
                continue
            if not isinstance(stmt, ast.Assert) or not any(
                isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id==name
                for c in ast.walk(stmt.test)
            ):
                return None
            tests.append(ast.unparse(stmt))
    if len(set(tests)) < 4:
        return None
    return name, list(dict.fromkeys(tests))


def main():
    revs=json.loads(Path("experiments/plans/pool_manifest.json").read_text())["revisions"]
    blocked=load_benchmark_prompts(revs)
    names, signatures, grams=set(),set(),[]
    mbpp="google-research-datasets/mbpp"
    for config,field in [("full","text"),("sanitized","prompt")]:
        for split in load_dataset(mbpp,config,revision=revs[mbpp]).values():
            for r in split:
                grams.append(shingles(r[field]))
                try:
                    names.update(key(n.name) for n in ast.parse(r["code"]).body if isinstance(n,ast.FunctionDef))
                except SyntaxError:
                    pass
                for test in r["test_list"]:
                    try: signatures.add(assertion_key(test))
                    except (SyntaxError,IndexError): pass
    seen=set()
    for path in Path("runs/grpo_matched/data").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            grams.append(shingles(r["prompt"].split("\n\nExample calls:")[0]))
            for t in r["tests"]:
                names.update(key(n.func.id) for n in ast.walk(ast.parse(t)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name))
    counts=Counter()
    rows=[]
    for r in load_dataset(DATASET,revision=REV,split="train"):
        counts["total"]+=1
        q=r["question"].strip()
        if len(q)>250: continue
        counts["short"]+=1
        if r["subset"]!="Prefill" or not re.fullmatch(r"""\[\s*['"]magpie_prefill_\d+['"]\s*\]""",str(r["metadata"].get("seed_ids",""))):
            continue
        counts["prefill"]+=1
        try: item=candidate(r)
        except (SyntaxError,ValueError): continue
        if not item:continue
        name,tests=item
        counts["four_asserts"]+=1
        if key(name) in names or prompt_key(q) in seen or blocked.overlaps(q) or overlaps(shingles(q),grams): continue
        if any(assertion_key(t) in signatures for t in tests):continue
        if not tested_code(r["solution"],tests):continue
        rows.append(dict(id=r["question_id"],prompt=q,function=name,tests=tests,reference=r["solution"]))
        seen.add(prompt_key(q));names.add(key(name));grams.append(shingles(q))
    write_jsonl(OUT/"pool.jsonl",rows)
    counts["kept"]=len(rows)
    write_json(OUT/"manifest.json",dict(dataset=DATASET,revision=REV,split="train",counts=counts,
        sha256=file_sha256(OUT/"pool.jsonl")))
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
