"""Use group-centered outcome rewards on screened instruction, math and Python training prompts."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.renderer_utils import strip_thinking
from experiments.distill_multitask import verified_answer
from experiments.rejection_sample import independent_samples
from finetune.data import MODEL, RENDERER, file_sha256, prepared_rows, write_json

CAPS = {"math": 1536, "instruction": 768, "code": 768}


def train(args):
    p = json.loads((args.parent / "checkpoint_info.json").read_text())
    if p["base_model"] != MODEL or p["renderer_name"] != RENDERER:
        raise ValueError("Unexpected base model or renderer")
    if (args.output / "steps.jsonl").exists():
        raise ValueError("Use a fresh run directory")
    rows = prepared_rows(args.plans, "prompts.jsonl") + prepared_rows(args.math, "prompts.jsonl")
    if any(r["split"] != "train" for r in rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct training prompts")
    rng = random.Random(args.seed)
    pools = {task: [r for r in rows if r["task"] == task] for task in CAPS}
    for pool in pools.values():
        rng.shuffle(pool)
        if len(pool) < args.per_task * args.steps:
            raise ValueError("Training pool too small")
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(MODEL))
    client = tinker.ServiceClient().create_training_client_from_state(p["state_path"]).result()
    adam = tinker.AdamParams(learning_rate=args.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    args.output.mkdir(parents=True, exist_ok=True)
    usage = Counter()
    ids = []
    updates = 0
    for step in range(args.steps):
        snapshot = client.save_weights_and_get_sampling_client().result()
        jobs = []
        for task, cap in CAPS.items():
            for row in pools[task][step * args.per_task : (step + 1) * args.per_task]:
                prompt = renderer.build_generation_prompt(
                    [{"role": "user", "content": row["prompt"]}]
                )
                params = tinker.SamplingParams(
                    temperature=1,
                    top_p=1,
                    max_tokens=cap,
                    stop=renderer.get_stop_sequences(),
                    seed=rng.randrange(2**30),
                )
                jobs.append(
                    (
                        row,
                        prompt,
                        independent_samples(snapshot, prompt, params, args.group),
                    )
                )
        datums = []
        rewards = {task: [] for task in CAPS}
        for row, prompt, futures in jobs:
            seqs = [f.result().sequences[0] for f in futures]
            outcomes = []
            for seq in seqs:
                message, _ = renderer.parse_response(seq.tokens)
                answer = strip_thinking(renderers.get_text_content(message)).strip()
                # The target is a verified final answer that fits within the training budget.
                passed = seq.stop_reason != "length" and bool(verified_answer(row, answer))
                outcomes.append(float(passed))
                usage["student_output"] += len(seq.tokens)
            usage["student_input"] += len(seqs) * prompt.length
            rewards[row["task"]].extend(outcomes)
            avg = float(np.mean(outcomes))
            if avg in (0.0, 1.0):
                continue
            ids.append(row["id"])
            for seq, reward in zip(seqs, outcomes, strict=True):
                if not seq.tokens or seq.logprobs is None or len(seq.logprobs) != len(seq.tokens):
                    raise ValueError("Invalid rollout alignment")
                prefix = prompt.length - 1
                model_input = prompt.append(tinker.types.EncodedTextChunk(tokens=seq.tokens[:-1]))
                # Give each rollout equal total weight, independent of response length.
                # Scale to a common token count to retain a typical gradient scale.
                advantage = (reward - avg) * 256 / len(seq.tokens)
                datums.append(
                    tinker.Datum(
                        model_input=model_input,
                        loss_fn_inputs={
                            "target_tokens": np.array([0] * prefix + seq.tokens, dtype=np.int64),
                            "logprobs": np.array([0.0] * prefix + seq.logprobs, dtype=np.float32),
                            "advantages": np.array(
                                [0.0] * prefix + [advantage] * len(seq.tokens), dtype=np.float32
                            ),
                        },
                    )
                )
                usage["student_train"] += model_input.length
        if datums:
            client.forward_backward(datums, loss_fn="importance_sampling").result()
            client.optim_step(adam).result()
            updates += 1
        report = {
            "batch": step + 1,
            "updates": updates,
            "informative_groups": len(datums) // args.group,
            "pass_rate": {k: float(np.mean(v)) for k, v in rewards.items()},
            "cumulative_tokens": dict(usage),
        }
        with (args.output / "steps.jsonl").open("a") as f:
            f.write(json.dumps(report) + "\n")
        print(report, flush=True)
    if not updates:
        raise ValueError("No mixed outcome groups or optimizer updates")
    state = client.save_state(name=args.name, ttl_seconds=None).result().path
    sampler = client.save_weights_for_sampler(name=args.name, ttl_seconds=None).result().path
    write_json(
        args.output / "checkpoint_info.json",
        {
            "stage": "group_centered_rl",
            "base_model": MODEL,
            "renderer_name": RENDERER,
            "resumed_from": p["state_path"],
            "state_path": state,
            "checkpoint_path": sampler,
            "published": False,
            "training": {
                "steps": updates,
                "requested_batches": args.steps,
                "group_size": args.group,
                "per_task": args.per_task,
                "seed": args.seed,
                "learning_rate": args.learning_rate,
                "lora_rank": p["training"]["lora_rank"],
                "optimizer_reset": True,
                "caps": CAPS,
            },
            "trained_example_ids": ids,
            "token_usage": usage,
            "source_hashes": {
                str(path): file_sha256(path / "prompts.jsonl") for path in (args.plans, args.math)
            },
        },
    )
    print("Sampling checkpoint", sampler, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("parent", "plans", "math", "output"):
        parser.add_argument("--" + n, type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--per-task", type=int, default=6)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.00002)
    parser.add_argument("--seed", type=int, default=3119)
    train(parser.parse_args())
