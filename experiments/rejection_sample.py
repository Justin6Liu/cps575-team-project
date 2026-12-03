"""Select the shortest verified student rollout for each fresh training prompt."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.renderer_utils import strip_thinking
from experiments.distill_multitask import verified_answer
from finetune.data import (
    MODEL,
    RENDERER,
    file_sha256,
    pair,
    prepared_rows,
    read_jsonl,
    write_json,
    write_jsonl,
)

CAPS = {"instruction": 768, "code": 900, "math": 1400}
COUNTS = {"instruction": 160, "code": 224, "math": 224}


def independent_samples(sampler, prompt, params, count):
    # Tinker reuses a fixed seed within one multi-sample call. Give each draw a distinct seed.
    return [
        sampler.sample(
            prompt=prompt,
            num_samples=1,
            sampling_params=params.model_copy(update={"seed": params.seed + i}),
        )
        for i in range(count)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "plans", "math", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    parent = json.loads((args.parent / "checkpoint_info.json").read_text())
    if parent["base_model"] != MODEL or parent["renderer_name"] != RENDERER:
        raise ValueError("Unexpected checkpoint configuration")
    excluded = set(parent["trained_example_ids"])
    candidates = prepared_rows(args.plans, "prompts.jsonl") + prepared_rows(
        args.math, "prompts.jsonl"
    )
    rng = random.Random(8113)
    chosen = []
    for task, count in COUNTS.items():
        pool = [
            r
            for r in candidates
            if r["task"] == task and r["id"] not in excluded and r["split"] == "train"
        ]
        chosen.extend(rng.sample(pool, count))
    rng.shuffle(chosen)
    model = parent["checkpoint_path"]
    settings = {
        "sampler": model,
        "seed": 8113,
        "sample_seeds": "one fixed distinct seed per draw",
        "caps": CAPS,
        "temperature": 0.85,
        "group": 3,
        "sources": {str(p): file_sha256(p / "prompts.jsonl") for p in (args.plans, args.math)},
    }
    config = args.output / "settings.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError("Existing run used different settings")
    write_json(config, settings)
    audit = args.output / "selections.jsonl"
    selections = read_jsonl(audit) if audit.exists() else []
    if [s["id"] for s in selections] != [r["id"] for r in chosen[: len(selections)]]:
        raise ValueError("Existing selections have a different order")
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(MODEL))
    sampler = tinker.ServiceClient().create_sampling_client(model_path=model).result()
    for start in range(len(selections), len(chosen), 32):
        jobs = []
        for index, row in enumerate(chosen[start : start + 32], start):
            prompt = renderer.build_generation_prompt([{"role": "user", "content": row["prompt"]}])
            params = tinker.SamplingParams(
                max_tokens=CAPS[row["task"]],
                temperature=0.85,
                top_p=1,
                stop=renderer.get_stop_sequences(),
                seed=8113 + 3 * index,
            )
            jobs.append(
                (
                    row,
                    prompt.length,
                    independent_samples(sampler, prompt, params, 3),
                )
            )
        for row, inputs, futures in jobs:
            seqs = [f.result().sequences[0] for f in futures]
            good = []
            for seq in seqs:
                if seq.stop_reason == "length":
                    continue
                msg, _ = renderer.parse_response(seq.tokens)
                result = verified_answer(
                    row, strip_thinking(renderers.get_text_content(msg)).strip()
                )
                if result:
                    good.append((len(seq.tokens), result))
            best = min(good, key=lambda entry: entry[0])[1] if good else None
            selections.append(
                {
                    "id": row["id"],
                    "task": row["task"],
                    "selected": best,
                    "passed": len(good),
                    "input_tokens": 3 * inputs,
                    "distinct_outputs": len({tuple(s.tokens) for s in seqs}),
                    "output_tokens": sum(len(s.tokens) for s in seqs),
                }
            )
        write_jsonl(audit, selections)
        print(
            f"{len(selections)}/{len(chosen)} problems; verified",
            dict(Counter(s["task"] for s in selections if s["selected"])),
            flush=True,
        )
    rows = [
        {
            "id": r["id"],
            "dataset": r["dataset"],
            "split": "train",
            "task": r["task"],
            "messages": pair(r["prompt"], s["selected"]),
        }
        for r, s in zip(chosen, selections, strict=True)
        if s["selected"]
    ]
    path = args.output / "sft.jsonl"
    write_jsonl(path, rows)
    write_json(
        args.output / "manifest.json",
        {
            **settings,
            "revisions": json.loads((args.plans / "manifest.json").read_text())["revisions"],
            "attempted": COUNTS,
            "accepted": Counter(r["task"] for r in rows),
            "input_tokens": sum(s["input_tokens"] for s in selections),
            "output_tokens": sum(s["output_tokens"] for s in selections),
            "files": {path.name: file_sha256(path)},
        },
    )


if __name__ == "__main__":
    main()
