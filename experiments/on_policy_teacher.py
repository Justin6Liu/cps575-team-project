"""Update a 9B student using 397B token-level feedback on its own training rollouts."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from experiments.distill_multitask import RENDERER as TEACHER_RENDERER
from experiments.distill_multitask import TEACHER
from finetune.data import MODEL, RENDERER, file_sha256, prepared_rows, validate_source, write_json

TASKS = ("instruction", "math", "code")
CAPS = {"instruction": 768, "math": 1280, "code": 768}


def content_length(tokens, tokenizer, stops):
    # Teacher and student format turns differently. Omit the student's role delimiter.
    end = len(tokens)
    while end and tokens[end - 1] in tokenizer.all_special_ids:
        end -= 1
    tail = tokenizer.decode(tokens[:end], skip_special_tokens=False)
    for stop in stops:
        if isinstance(stop, str) and tail.endswith(stop):
            boundary = len(tail) - len(stop)
            while end and len(tail) > boundary:
                end -= 1
                tail = tokenizer.decode(tokens[:end], skip_special_tokens=False)
            break
    return end


def train(args):
    parent = json.loads((args.parent / "checkpoint_info.json").read_text())
    if parent["base_model"] != MODEL or parent["renderer_name"] != RENDERER:
        raise ValueError("Expected the course base model and renderer")
    metadata = args.output / "checkpoint_info.json"
    if metadata.exists() or (args.output / "steps.jsonl").exists():
        raise ValueError("Use a fresh run directory")
    tokenizer = get_tokenizer(MODEL)
    teacher_tokenizer = get_tokenizer(TEACHER)
    if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("Token-wise distillation requires identical token IDs")
    student_renderer = renderers.get_renderer(RENDERER, tokenizer)
    teacher_renderer = renderers.get_renderer(TEACHER_RENDERER, teacher_tokenizer)
    stops = student_renderer.get_stop_sequences()
    rows = prepared_rows(args.data, "sft.jsonl")
    for row in rows:
        validate_source(row)
    rng = random.Random(args.seed)
    pools = {task: [r for r in rows if r["task"] == task] for task in TASKS}
    for task, pool in pools.items():
        rng.shuffle(pool)
        if len(pool) < args.steps * args.per_task:
            raise ValueError(f"Insufficient distinct {task} prompts")
    service = tinker.ServiceClient()
    client = service.create_training_client_from_state(parent["state_path"]).result()
    teacher = service.create_sampling_client(base_model=TEACHER).result()
    adam = tinker.AdamParams(learning_rate=args.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    args.output.mkdir(parents=True, exist_ok=True)
    usage = Counter()
    train_ids = []
    for step in range(args.steps):
        sampler = client.save_weights_and_get_sampling_client().result()
        jobs = []
        for task in TASKS:
            for row in pools[task][step * args.per_task : (step + 1) * args.per_task]:
                messages = row["messages"][:-1]
                prompt = student_renderer.build_generation_prompt(messages)
                teacher_prompt = teacher_renderer.build_generation_prompt(messages)
                params = tinker.SamplingParams(
                    temperature=1.0,
                    top_p=1.0,
                    max_tokens=CAPS[task],
                    stop=stops,
                    seed=rng.randrange(2**30),
                )
                future = sampler.sample(prompt=prompt, num_samples=1, sampling_params=params)
                jobs.append((row["id"], prompt, teacher_prompt, future))
        scores = []
        for ident, prompt, teacher_prompt, future in jobs:
            seq = future.result().sequences[0]
            end = content_length(seq.tokens, tokenizer, stops)
            usage["student_input"] += prompt.length
            usage["student_output"] += len(seq.tokens)
            if end < 2:
                continue
            tokens = seq.tokens[:end]
            if seq.logprobs is None or len(seq.logprobs) < end:
                raise ValueError("Missing student token probabilities")
            full = teacher_prompt.append(tinker.types.EncodedTextChunk(tokens=tokens))
            score = teacher.compute_logprobs(full, prompt_logprobs_last_n=end)
            usage["teacher_scored_input"] += full.length
            scores.append((ident, prompt, tokens, np.array(seq.logprobs[:end]), score))
        datums = []
        divergences = []
        for ident, prompt, tokens, sampled, score in scores:
            teacher_lp = np.array(score.result()[-len(tokens) :], dtype=float)
            if not np.isfinite(teacher_lp).all() or not np.isfinite(sampled).all():
                raise ValueError("Nonfinite token log probability")
            delta = teacher_lp - sampled
            divergences.extend(-delta[1:])
            advantage = np.clip(delta, -5.0, 5.0)
            advantage[0] = 0.0  # Native chat prefixes have different whitespace conventions.
            prefix = prompt.length - 1
            model_input = prompt.append(tinker.types.EncodedTextChunk(tokens=tokens[:-1]))
            datums.append(
                tinker.Datum(
                    model_input=model_input,
                    loss_fn_inputs={
                        "target_tokens": np.array([0] * prefix + tokens, dtype=np.int64),
                        "logprobs": np.pad(sampled, (prefix, 0)).astype(np.float32),
                        "advantages": np.pad(advantage, (prefix, 0)).astype(np.float32),
                    },
                )
            )
            usage["student_train"] += model_input.length
            train_ids.append(ident)
        if not datums:
            raise ValueError("No scoreable student rollouts")
        client.forward_backward(datums, loss_fn="importance_sampling").result()
        client.optim_step(adam).result()
        report = {
            "step": step + 1,
            "rollouts": len(datums),
            "sampled_mean_logp_gap": float(np.mean(divergences)),
            "cumulative_tokens": dict(usage),
        }
        with (args.output / "steps.jsonl").open("a") as log:
            log.write(json.dumps(report) + "\n")
        print(report, flush=True)
    state = client.save_state(name=args.name, ttl_seconds=None).result().path
    sampler = client.save_weights_for_sampler(name=args.name, ttl_seconds=None).result().path
    write_json(
        metadata,
        {
            "stage": "on_policy_distillation",
            "base_model": MODEL,
            "renderer_name": RENDERER,
            "state_path": state,
            "checkpoint_path": sampler,
            "published": False,
            "resumed_from": parent["state_path"],
            "teacher": TEACHER,
            "teacher_renderer": TEACHER_RENDERER,
            "data_sha256": file_sha256(args.data / "sft.jsonl"),
            "trained_example_ids": train_ids,
            "token_usage": usage,
            "training": {
                "lora_rank": parent["training"]["lora_rank"],
                "steps": args.steps,
                "per_task": args.per_task,
                "learning_rate": args.learning_rate,
                "seed": args.seed,
                "caps": CAPS,
                "temperature": 1.0,
                "advantage_clip": 5.0,
                "optimizer_reset": True,
            },
        },
    )
    print("Sampling checkpoint", sampler, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--per-task", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.00004)
    parser.add_argument("--seed", type=int, default=1304)
    train(parser.parse_args())
