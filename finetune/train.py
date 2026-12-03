"""Train the multi-task SFT baseline or continue it on verified teacher solutions."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

from finetune.data import (
    MODEL, RENDERER, file_sha256, positive_int, prepared_rows, read_jsonl,
    validate_source, write_json,
)
from finetune.generate_teacher import verify_target


def extension_rows(args, sft, baseline):
    pool_path = args.data_dir / "distill_pool.jsonl"
    pool = {row["id"]: row for row in prepared_rows(args.data_dir, pool_path.name)}
    manifest = json.loads((args.teacher_dir / "teacher_manifest.json").read_text())
    targets_path = args.teacher_dir / "teacher_targets.jsonl"
    if manifest["pool_sha256"] != file_sha256(pool_path):
        raise ValueError("Teacher targets were generated from a different distillation pool")
    if manifest["targets_sha256"] != file_sha256(targets_path):
        raise ValueError("Teacher targets do not match their manifest")
    targets = read_jsonl(targets_path)
    if not targets or len(targets) != len({row["id"] for row in targets}):
        raise ValueError("Teacher targets are empty or contain duplicate IDs")
    sft_ids = {row["id"] for row in sft}
    for row in targets:
        validate_source(row)
        original = pool.get(row["id"])
        if not original or row["id"] in sft_ids or row["task"] != "math":
            raise ValueError(f"Target is outside the reserved math pool: {row['id']}")
        target, _ = verify_target(row["messages"][-1]["content"], original["answer"])
        if (
            target is None or row["messages"][:-1] != original["messages"][:-1]
            or row["teacher_model"] != manifest["teacher_model"]
        ):
            raise ValueError(f"Invalid or unverified teacher target: {row['id']}")

    rng = random.Random(args.seed)
    replay = []
    per_task = round(len(targets) * args.replay_ratio / (2 * (1 - args.replay_ratio)))
    trained_ids = set(baseline["trained_example_ids"])
    for task in ("instruction", "code"):
        candidates = [row for row in sft if row["task"] == task and row["id"] in trained_ids]
        replay.extend(rng.sample(candidates, min(per_task, len(candidates))))
    return targets + replay, manifest


def build_datums(rows, renderer, max_length):
    datums, kept, dropped, token_counts = [], [], Counter(), Counter()
    for row in rows:
        validate_source(row)
        datum = conversation_to_datum(
            row["messages"], renderer, max_length=None,
            train_on_what=renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES,
        )
        weights = datum.loss_fn_inputs["weights"].tolist()
        if datum.model_input.length > max_length or not any(weights):
            dropped[row["task"]] += 1
            continue
        datums.append(datum)
        kept.append(row)
        token_counts[row["task"]] += sum(weight > 0 for weight in weights)
    return datums, kept, dropped, token_counts


def train(args):
    sft = prepared_rows(args.data_dir, "sft.jsonl")
    sft_sha = file_sha256(args.data_dir / "sft.jsonl")
    baseline, teacher = None, None
    if args.resume_from:
        baseline = json.loads(args.resume_from.read_text())
        if (
            baseline["stage"] != "sft" or baseline["base_model"] != MODEL
            or baseline["renderer_name"] != RENDERER or baseline["sft_sha256"] != sft_sha
            or not baseline.get("state_path")
        ):
            raise ValueError("Resume from an SFT run on the same prepared dataset and renderer")
        rows, teacher = extension_rows(args, sft, baseline)
    else:
        rows = sft

    parent = baseline
    if args.warm_start:
        parent = json.loads(args.warm_start.read_text())
        if parent["base_model"] != MODEL or parent["renderer_name"] != RENDERER or not parent.get("state_path"):
            raise ValueError("Warm start requires matching model, renderer and training state")

    output = args.output_dir / "checkpoint_info.json"
    if output.exists() and not args.dry_run:
        raise ValueError(f"{output} already exists; use a new run directory")
    if len(rows) != len({row["id"] for row in rows}):
        raise ValueError("Duplicate IDs in the training dataset")
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(MODEL))
    datums, kept, dropped, token_counts = build_datums(rows, renderer, args.max_length)
    counts = Counter(row["task"] for row in kept)
    if not datums or (baseline and not counts["math"]) or (not baseline and len(counts) != 3):
        raise ValueError(f"Insufficient usable examples after token filtering: {dict(counts)}")
    task_loss_scales = {}
    if args.balance_task_loss:
        # Keep the total loss weight fixed while giving each task an equal token budget.
        average = sum(token_counts.values()) / len(token_counts)
        task_loss_scales = {task: average / tokens for task, tokens in token_counts.items()}
        for row, datum in zip(kept, datums, strict=True):
            weights = np.asarray(datum.loss_fn_inputs["weights"].tolist(), dtype=np.float32)
            datum.loss_fn_inputs["weights"] = tinker.TensorData.from_numpy(
                weights * task_loss_scales[row["task"]]
            )
        print(f"Task loss multipliers: {task_loss_scales}", flush=True)
    print(f"Prepared {len(datums)} examples: {dict(counts)}; dropped: {dict(dropped)}", flush=True)
    print(f"Assistant target tokens: {dict(token_counts)}", flush=True)
    if args.dry_run:
        return

    service = tinker.ServiceClient()
    if parent:
        client = service.create_training_client_from_state(parent["state_path"]).result()
        rank = parent["training"]["lora_rank"]
    else:
        client = service.create_lora_training_client(base_model=MODEL, rank=args.rank, seed=args.seed).result()
        rank = args.rank
    adam = tinker.AdamParams(learning_rate=args.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    rng = random.Random(args.seed)
    order = list(range(len(datums)))
    steps, seen_examples = 0, set()
    training_exposures = Counter()
    training_tokens = 0
    for _ in range(args.epochs):
        rng.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            if args.max_steps is not None and steps >= args.max_steps:
                break
            indexes = order[start:start + args.batch_size]
            batch = [datums[index] for index in indexes]
            result = client.forward_backward(batch, loss_fn="cross_entropy").result()
            if len(result.loss_fn_outputs) != len(batch):
                raise RuntimeError("Tinker returned an unexpected number of loss outputs")
            weights = [np.asarray(d.loss_fn_inputs["weights"].tolist()) for d in batch]
            logprobs = [np.asarray(item["logprobs"].tolist()) for item in result.loss_fn_outputs]
            loss = -sum(np.dot(w[w > 0], p[w > 0]) for w, p in zip(weights, logprobs))
            loss /= sum(w.sum() for w in weights)
            if not math.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {steps + 1}")
            client.optim_step(adam).result()
            steps += 1
            training_tokens += sum(datum.model_input.length for datum in batch)
            seen_examples.update(kept[index]["id"] for index in indexes)
            training_exposures.update(kept[index]["task"] for index in indexes)
            if steps == 1 or steps % 10 == 0 or steps == args.max_steps:
                print(f"Step {steps} | loss {loss:.4f}", flush=True)
        if args.max_steps is not None and steps >= args.max_steps:
            break

    ttl_seconds = args.checkpoint_ttl_hours * 3600 if args.checkpoint_ttl_hours else None
    state = client.save_state(name=args.name, ttl_seconds=ttl_seconds).result().path
    sampler = client.save_weights_for_sampler(name=args.name, ttl_seconds=ttl_seconds).result().path
    stage = "distillation" if baseline else "sft"
    info = {
        "stage": "continuation" if args.warm_start else stage, "base_model": MODEL,
        "renderer_name": RENDERER, "state_path": state, "checkpoint_path": sampler,
        "resumed_from": parent["state_path"] if parent else None,
        "published": False, "checkpoint_ttl_seconds": ttl_seconds,
        "sft_sha256": sft_sha, "teacher": teacher,
        "trained_example_ids": sorted(seen_examples),
        "counts": counts, "dropped": dropped, "assistant_target_tokens": token_counts,
        "training_example_exposures": training_exposures, "training_input_tokens": training_tokens,
        "training": {
            "steps": steps, "epochs_requested": args.epochs, "max_steps": args.max_steps,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "lora_rank": rank, "max_length": args.max_length, "seed": args.seed,
            "replay_ratio_requested": args.replay_ratio if baseline else None,
            "optimizer_reset": bool(parent), "task_loss_scales": task_loss_scales,
        },
    }
    write_json(output, info)
    print(f"Sampling checkpoint: {sampler}\nTraining state: {state}\nRun metadata: {output}", flush=True)
    if args.publish:
        tinker.RestClient().publish_checkpoint_from_tinker_path(sampler).result()
        info["published"] = True
        write_json(output, info)
        print("Published sampling checkpoint", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume-from", type=Path, help="SFT run's checkpoint_info.json for teacher distillation")
    source.add_argument("--warm-start", type=Path, help="Checkpoint metadata for supervised training on a new mixture")
    parser.add_argument("--teacher-dir", type=Path)
    parser.add_argument("--replay-ratio", type=float, default=0.3)
    parser.add_argument("--rank", type=positive_int, default=32)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--epochs", type=positive_int, default=1)
    parser.add_argument("--max-steps", type=positive_int)
    parser.add_argument("--max-length", type=positive_int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--publish", action="store_true")
    storage.add_argument("--checkpoint-ttl-hours", type=positive_int,
                         help="Automatically expire a private experimental sampler and training state")
    parser.add_argument("--balance-task-loss", action="store_true",
                        help="Rescale assistant-token loss so each task has equal total weight")
    parser.add_argument("--dry-run", action="store_true", help="Build datums without a Tinker run")
    args = parser.parse_args()
    if bool(args.resume_from) != bool(args.teacher_dir):
        parser.error("--resume-from and --teacher-dir must be used together")
    if not 0 <= args.replay_ratio < 1:
        parser.error("--replay-ratio must be in [0, 1)")
    if args.learning_rate is None:
        args.learning_rate = 5e-5 if args.resume_from or args.warm_start else 1e-4
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
