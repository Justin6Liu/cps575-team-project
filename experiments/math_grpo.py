"""Probe, train and evaluate GRPO with verifiable math or Python rewards."""

import argparse
import asyncio
import gzip
import hashlib
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import tinker
import torch
from inspect_evals.math.utils import extract_answer
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.math_scorer import math_equivalence
from evaluation.renderer_utils import strip_thinking
from experiments.distill_multitask import passed_code_tests, tested_code, verified_answer
from experiments.instruction_grpo import reward as instruction_reward
from experiments.prepare_continuation import shingles
from experiments.rejection_sample import independent_samples
from finetune.data import (MODEL, RENDERER, file_sha256, positive_int, prepared_rows, prompt_key,
                           validate_source, write_json)
from finetune.prepare_data import python_solution

ARCHIVES = Path(__file__).resolve().parent
PARENT = ARCHIVES / "repair/math/retention.json"


def archived_rows(path):
    with gzip.open(ARCHIVES / path, "rb") as stream:
        raw = stream.read()
    return [json.loads(line) for line in raw.splitlines() if line], hashlib.sha256(raw).hexdigest()


def cohorts(seed):
    rows, sha = archived_rows("reference/sft.jsonl.gz")
    manifest = json.loads((ARCHIVES / "reference/data_manifest.json").read_text())
    if sha != manifest["files"]["sft.jsonl"]:
        raise ValueError("Archived reference data do not match the run manifest")
    split = json.loads((ARCHIVES / "repair/split.json").read_text())
    dev_ids = set(split["development_ids"])
    excluded = set(dev_ids)
    for path in ("repair/math/sft.jsonl.gz", "rejection/sft.jsonl.gz",
                 "math_teacher/new_teacher_targets.jsonl.gz"):
        used, _ = archived_rows(path)
        excluded.update(row["id"] for row in used if row["task"] == "math")
    dev, train = [], []
    for row in rows:
        if row["task"] != "math":
            continue
        validate_source(row)
        prompt, target = (msg["content"] for msg in row["messages"])
        answer = extract_answer(target)
        if not answer:
            raise ValueError(f"Missing archived answer for {row['id']}")
        item = {"id": row["id"], "prompt": prompt, "answer": answer}
        if row["id"] in dev_ids:
            dev.append(item)
        elif row["id"] not in excluded:
            train.append(item)
    if len(dev) != split["development"]["math"]:
        raise ValueError("Missing archived math development problems")
    # Exclude alternate versions of development problems as well as matching IDs.
    dev_grams = [shingles(row["prompt"].rsplit("\n\n", 1)[0]) for row in dev]
    seen = {prompt_key(row["prompt"]) for row in dev}
    unique = []
    for row in train:
        key = prompt_key(row["prompt"])
        grams = shingles(row["prompt"].rsplit("\n\n", 1)[0])
        if key in seen or any(len(grams & other) >= 0.65 * max(1, min(len(grams), len(other)))
                              for other in dev_grams):
            continue
        unique.append(row)
        seen.add(key)
    random.Random(seed).shuffle(unique)
    return unique, dev, sha


def code_cohorts(directory):
    train, dev = (prepared_rows(directory, name) for name in ("train.jsonl", "dev.jsonl"))
    ids = set()
    for row in train + dev:
        validate_source(row)
        if row["task"] != "code" or len(row["tests"]) < 4 or row["id"] in ids:
            raise ValueError("Expected unique code training-source rows with at least four assertions")
        ids.add(row["id"])
    return train, dev, file_sha256(directory / "manifest.json")


class Rollout(NamedTuple):
    reply: tinker.SampledSequence
    correct: bool
    has_answer: bool
    partial_reward: float = 0.0
    math_task: bool = True
    content_ok: bool | None = None


def code_reward(answer, tests, partial_weight):
    if not answer:
        return False, 0.0
    if tested_code(answer, tests):
        return True, 0.0
    return False, (partial_weight * passed_code_tests(answer, tests) / len(tests)
                   if partial_weight else 0.0)


async def grade_rollouts(jobs, renderer, task="math", partial_weight=0.0):
    async def grade(row, reply):
        message, _ = renderer.parse_response(reply.tokens)
        text = strip_thinking(renderers.get_text_content(message))
        if row.get("task", task) == "instruction":
            if "instruction_ids" in row:
                from experiments.constraint_grpo import reward
                correct, partial = reward(row, text, bool(row["partial_weight"]))
                content_ok = None
            elif "rules" in row and "reference" in row:
                from experiments.natural_instruction import rule_reward
                correct, partial = rule_reward(row, text, row["partial_weight"])
                content_ok = None
            elif "gold" in row:
                correct, partial, content_ok = instruction_reward(row, text, row["partial_weight"])
            else:
                correct, partial, content_ok = bool(verified_answer(row, text)), 0., None
            return Rollout(reply, correct, bool(text), partial, False, content_ok)
        if row.get("task", task) == "code":
            answer = python_solution(text)
            correct, partial = await asyncio.to_thread(code_reward, answer, row["tests"], partial_weight)
            return Rollout(reply, correct, bool(answer), partial, False)
        else:
            answer = extract_answer(text)
            correct = bool(answer) and (await math_equivalence(answer, row["answer"]))[0]
        return Rollout(reply, correct, bool(answer))

    groups = []
    for row, prompt, replies in jobs:
        group = (await asyncio.gather(*(grade(row, reply) for reply in replies)) if row.get("task", task) == "code" or "rules" in row
                 else [await grade(row, reply) for reply in replies])
        groups.append((row["id"], prompt, group))
    return groups


def sample_batch(rows, sampler, renderer, rng, max_tokens, group_size, temperature, task="math",
                 partial_weight=0.0, instruction_rng=None):
    pending = []
    for row in rows:
        prompt = renderer.build_generation_prompt([{"role": "user", "content": row["prompt"]}])
        draw_rng = instruction_rng if instruction_rng is not None and row.get("task") == "instruction" else rng
        params = tinker.SamplingParams(
            temperature=temperature, top_p=1.0, max_tokens=min(1024,max_tokens) if row.get("task") == "instruction" else max_tokens,
            stop=renderer.get_stop_sequences(), seed=draw_rng.randrange(2**30),
        )
        pending.append((row, prompt, independent_samples(sampler, prompt, params, group_size)))
    jobs = [(row, prompt, [future.result().sequences[0] for future in futures])
            for row, prompt, futures in pending]
    return asyncio.run(grade_rollouts(jobs, renderer, task, partial_weight))


def outcome_rewards(group, truncation_penalty):
    has_success = any(r.correct for r in group)
    return np.asarray([
        1.0 if r.correct else (
            -truncation_penalty if r.math_task and has_success and r.reply.stop_reason == "length" and not r.has_answer
            else r.partial_reward
        )
        for r in group
    ])


def summarize(groups, truncation_penalty=0.0):
    stats = Counter(groups=len(groups), mixed_groups=0, informative_groups=0, partial_credit=0,
                    draws=0, correct=0, length=0,
                    length_without_answer=0, penalized=0, input_tokens=0, output_tokens=0)
    for _, prompt, group in groups:
        rewards = outcome_rewards(group, truncation_penalty)
        stats["mixed_groups"] += len({r.correct for r in group}) > 1
        if not any(r.correct for r in group) and np.ptp(rewards) > 0:
            stats["extra_informative_all_failed"] += 1
        stats["informative_groups"] += int(np.ptp(rewards) > 0)
        stats["penalized"] += int(np.count_nonzero(rewards < 0))
        stats["partial_credit"] += sum(r.partial_reward > 0 for r in group)
        stats["draws"] += len(group)
        stats["input_tokens"] += len(group) * prompt.length
        for rollout in group:
            reply, correct, has_answer = rollout.reply, rollout.correct, rollout.has_answer
            if rollout.content_ok is not None:
                stats["content_correct"] += rollout.content_ok
            stats["correct"] += correct
            stats["length"] += reply.stop_reason == "length"
            stats["length_without_answer"] += reply.stop_reason == "length" and not has_answer
            stats["output_tokens"] += len(reply.tokens)
    return stats


def training_batch(groups, reference, truncation_penalty=0.0):
    datums, pending = [], []
    reference_tokens = 0
    for _, prompt, group in groups:
        rewards = outcome_rewards(group, truncation_penalty)
        advantages = ((rewards - rewards.mean()) / rewards.std() if np.ptp(rewards) > 0
                      else np.zeros_like(rewards))
        for rollout, advantage in zip(group, advantages, strict=True):
            reply = rollout.reply
            size = len(reply.tokens)
            if not size or reply.logprobs is None or len(reply.logprobs) != size:
                raise ValueError("Missing or misaligned rollout log probabilities")
            if not all(math.isfinite(value) for value in reply.logprobs):
                raise ValueError("Nonfinite rollout log probabilities")
            tokens = prompt.to_ints() + reply.tokens
            full = tinker.ModelInput.from_ints(tokens)
            pending.append((reply.logprobs, float(advantage), reference.compute_logprobs(
                full, prompt_logprobs_last_n=size,
            )))
            datums.append(tinker.Datum(
                model_input=tinker.ModelInput.from_ints(tokens[:-1]),
                loss_fn_inputs={"target_tokens": np.asarray(tokens[1:], dtype=np.int64)},
            ))
            reference_tokens += len(tokens)
    targets = []
    for old, advantage, future in pending:
        ref = future.result()[-len(old):]
        if len(ref) != len(old) or any(value is None or not math.isfinite(value) for value in ref):
            raise ValueError("Missing or nonfinite reference log probabilities")
        targets.append((torch.tensor(old), torch.tensor(ref), advantage))
    return datums, targets, reference_tokens


def grpo_loss(logprobs, targets, clip_eps, kl_beta):
    losses, divergences, clips = [], [], []
    for current, (old, reference, advantage) in zip(logprobs, targets, strict=True):
        current = current[-old.numel():].float()
        ratio = (current - old).exp()
        clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
        policy = torch.minimum(ratio * advantage, clipped_ratio * advantage)
        log_ref_ratio = reference - current
        kl = log_ref_ratio.expm1() - log_ref_ratio
        losses.append((-policy + kl_beta * kl).mean())
        divergences.append(kl.detach().mean())
        clips.append(((policy < ratio * advantage).float()).detach().mean())
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite GRPO loss")
    return loss, {"grpo_loss": loss.item(), "reference_kl": torch.stack(divergences).mean().item(),
                  "clip_fraction": torch.stack(clips).mean().item()}


def development_score(rows, sampler, renderer, args, task):
    if task == "mixed":
        scores = {}
        for domain in sorted({r.get("task", "math") for r in rows}):
            subset = [r for r in rows if r.get("task", "math") == domain]
            scores[domain] = development_score(subset, sampler, renderer, args, domain)
        # Integer numerator of the equally weighted mean, shared denominator across steps.
        denominator = math.lcm(*(v["draws"] for v in scores.values()))
        numerator = sum(v["correct"] * (denominator // v["draws"]) for v in scores.values())
        return {"tasks": scores, "macro_accuracy": numerator / (len(scores) * denominator),
                "rank_score": numerator, "correct": sum(v["correct"] for v in scores.values()),
                "length_without_answer": sum(v["length_without_answer"] for v in scores.values())}
    rng = random.Random(args.seed)
    totals = Counter()
    for start in range(0, len(rows), args.batch_size):
        batch = sample_batch(rows[start:start + args.batch_size], sampler, renderer, rng,
                             args.max_tokens, 1, 0.0, task)
        totals.update(summarize(batch))
    if totals["draws"] != len(rows):
        raise RuntimeError("Incomplete development evaluation")
    return dict(totals)


def checkpoint_rank(candidate):
    return candidate.get("rank_score", candidate["correct"]), -candidate["length_without_answer"], -candidate["step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "probe", "train", "dev"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sampler", help="Override starting sampler or select a sampler for dev")
    parser.add_argument("--state", help="Override starting training state paired with --sampler")
    parser.add_argument("--continue-from", type=Path, help="Prior GRPO run directory; train on all remaining prompts")
    parser.add_argument("--instruction-budget-usd", "--training-budget-usd", type=float,
                        help="Stop before an instruction batch could exceed this training budget")
    parser.add_argument("--save-every", type=positive_int, help="Save an intermediate sampler every N updates")
    parser.add_argument("--save-at-step", type=positive_int, action="append", default=[],
                        help="Save an intermediate sampler at this cumulative update number at a batch boundary")
    parser.add_argument("--eval-every", type=positive_int,
                        help="Evaluate the frozen dev set every N updates and retain its best checkpoint")
    parser.add_argument("--code-data", type=Path, help="Use verified Python train/dev cohorts instead of math")
    parser.add_argument("--full-pool", action="store_true", help="Use the whole training pool, including probe rows")
    parser.add_argument("--mixed", action="store_true", help="Shuffle math and code together for binary GRPO")
    parser.add_argument("--probe-count", type=positive_int, default=32)
    parser.add_argument("--train-count", type=positive_int, default=96)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--group-size", type=positive_int, default=8)
    parser.add_argument("--max-tokens", type=positive_int, default=4096)
    parser.add_argument("--updates-per-batch", type=positive_int, default=2)
    parser.add_argument("--seed", type=int, default=27185)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--truncation-penalty", type=float, default=0.0,
                        help="Penalty magnitude for capped replies without an answer in groups with a success")
    parser.add_argument("--code-partial-weight", type=float, default=0.0,
                        help="Partial credit multiplier for code that fails the full test suite")
    parser.add_argument("--instruction-data", type=Path)
    parser.add_argument("--shuffle-three-tasks", action="store_true", help="Combine the three full training pools before shuffling and batching")
    parser.add_argument("--instruction-partial", action="store_true")
    parser.add_argument("--instruction-dev-only", action="store_true", help="Three-domain selection for the math/code control")
    parser.add_argument("--ordered-mix", type=Path, help="Manifest-verified, prebatched three-task training pool")
    parser.add_argument("--save-paired", action="store_true", help="Also save training states at intermediate evaluation steps")
    parser.add_argument("--candidate-ttl", type=positive_int, default=86400,
                        help="Temporary checkpoint lifetime in seconds while evaluations run")
    parser.add_argument("--resume-snapshot", action="store_true",
                        help="Recover ordered training from its last paired snapshot at a logged batch boundary")
    parser.add_argument("--snapshot-eval-budget", type=float, help="Evaluate paired snapshots as they are saved within this total evaluation allowance")
    args = parser.parse_args()
    if args.snapshot_eval_budget is not None and not (args.snapshot_eval_budget > 0 and args.save_paired and args.save_every):
        parser.error("Snapshot evaluation requires paired periodic saves and a positive allowance")
    if args.resume_snapshot and not (args.mode == "train" and args.ordered_mix and args.save_paired):
        parser.error("Snapshot recovery requires paired ordered training")
    if args.ordered_mix and not (args.shuffle_three_tasks and args.full_pool):
        parser.error("--ordered-mix requires the full three-task mixture")
    if args.shuffle_three_tasks and not (args.mixed and args.instruction_data and not args.instruction_dev_only):
        parser.error("--shuffle-three-tasks requires three training pools")
    if (args.instruction_partial or args.instruction_dev_only) and not args.instruction_data:
        parser.error("Instruction options require --instruction-data")
    if args.instruction_data and args.code_data and not args.mixed:
        parser.error("Use standalone instruction training or a fresh mixed run")
    if args.instruction_dev_only and not args.mixed:
        parser.error("Development-only instruction scoring requires mixed training")
    if args.instruction_budget_usd is not None and (
        args.mode not in ("train", "plan") or not args.instruction_data or args.instruction_budget_usd <= 0
    ):
        parser.error("An instruction training budget requires a positive cap and an instruction-containing run")
    if args.group_size < 2 or not 0 < args.clip_eps < 1 or not 0 < args.kl_beta < math.inf:
        parser.error("GRPO requires a group of at least two and positive clipping and KL settings")
    if not 0 < args.learning_rate < math.inf:
        parser.error("Learning rate must be positive and finite")
    if not 0 <= args.truncation_penalty < 1:
        parser.error("Truncation penalty must be in [0, 1)")
    if not 0 <= args.code_partial_weight < 1 or (args.code_partial_weight and not args.code_data):
        parser.error("Partial credit must be in [0, 1) and requires --code-data")
    if args.mode != "plan" and not args.output:
        parser.error("--output is required for probe, train and dev")
    if args.mode == "train" and bool(args.state) != bool(args.sampler):
        parser.error("Override --state and --sampler together so KL uses the matching checkpoint")
    if args.continue_from and (args.mode not in ("train", "plan") or args.state or args.sampler):
        parser.error("--continue-from uses the prior run's settings and state")
    if args.code_data and (args.continue_from or (args.truncation_penalty and not (args.mixed and args.instruction_data))):
        parser.error("The code pilot uses fresh training with unit-test rewards")
    if args.eval_every and (args.mode not in ("train", "plan") or args.eval_every % args.updates_per_batch):
        parser.error("--eval-every is for training and must be a multiple of --updates-per-batch")

    archive = json.loads(PARENT.read_text())
    sampler_path = args.sampler or archive["checkpoint_path"]
    starting_sampler_path = sampler_path
    state_path = args.state or archive["reviewed_paths"][1]
    task = "code" if args.code_data else "math"
    archived_only = args.ordered_mix and not args.code_data
    if archived_only:
        if args.mode not in ("plan", "train") or args.eval_every or args.continue_from:
            parser.error("An archived-only mixture supports training and planning without development selection")
        task, train, dev, sha = "mixed", [], [], ""
        args.probe_count = 0
    else:
        train, dev, sha = code_cohorts(args.code_data) if args.code_data else cohorts(args.seed)
    if args.full_pool and not archived_only:
        if args.continue_from or args.mode == "probe":
            parser.error("--full-pool requires a fresh training run, plan, or development evaluation")
        if not args.code_data:
            # Reproduce the historical pilot followed by its disjoint continuation.
            offset, end = args.probe_count, args.probe_count + args.train_count
            train = train[offset:end] + train[:offset] + train[end:]
        if args.mixed:
            if not args.code_data or args.code_partial_weight or (args.truncation_penalty and not args.instruction_data):
                parser.error("Mixed training requires code data and binary rewards")
            math_train, math_dev, math_hash = cohorts(args.seed)
            train = math_train + train
            random.Random(args.seed).shuffle(train)
            dev = math_dev + dev
            sha = hashlib.sha256((math_hash + sha).encode()).hexdigest()
            task = "mixed"
        args.probe_count, args.train_count = 0, len(train)
    elif args.mixed and not args.full_pool:
        parser.error("--mixed requires --full-pool")
    extra_rows = []
    if args.instruction_data and not archived_only:
        icohort = prepared_rows(args.instruction_data, "probe.jsonl" if args.mode == "probe" else "train.jsonl")
        idev = prepared_rows(args.instruction_data, "dev.jsonl")
        for r in icohort + idev:
            validate_source(r)
        for r in icohort:
            r["partial_weight"] = 0.2 if args.instruction_partial else 0.
        ihash = file_sha256(args.instruction_data / "manifest.json")
        if args.mixed:
            extra_rows = [] if args.instruction_dev_only else icohort
            if args.shuffle_three_tasks:
                train = train + extra_rows
                extra_rows = []
                if len({row["id"] for row in train}) != len(train):
                    raise ValueError("Duplicate prompt IDs across training pools")
                random.Random(args.seed).shuffle(train)
                args.train_count = len(train)
            dev += idev
            sha = hashlib.sha256((sha + ihash).encode()).hexdigest()
        else:
            task, train, dev, sha = "instruction", icohort, idev, ihash
            args.probe_count = len(train) if args.mode == "probe" else 0
            args.train_count = len(train) - args.probe_count
    if args.ordered_mix:
        train = prepared_rows(args.ordered_mix, "train.jsonl")
        for row in train:
            validate_source(row)
        args.train_count = len(train)
        sha = file_sha256(args.ordered_mix / "manifest.json")
    if args.eval_every and not dev:
        parser.error("--eval-every requires a nonempty development cohort")
    total = args.probe_count + args.train_count
    if total > len(train):
        parser.error(f"Requested {total} distinct training prompts but only {len(train)} available")
    settings = {
        "sampler": sampler_path, "state": state_path, "renderer": RENDERER, "task": task,
        "code_data": str(args.code_data) if args.code_data else None,
        "source_sha256": sha, "eligible_training_prompts": len(train), "dev_count": len(dev),
        "seed": args.seed, "probe_count": args.probe_count, "train_count": args.train_count,
        "max_tokens": args.max_tokens, "temperature": 0.0 if args.mode == "dev" else 1.0,
        "top_p": 1.0,
        "group_size": args.group_size, "batch_size": args.batch_size, "kl_beta": args.kl_beta,
        "clip_eps": args.clip_eps, "learning_rate": args.learning_rate,
        "truncation_penalty": args.truncation_penalty,
        "code_partial_weight": args.code_partial_weight,
        "updates_per_batch": args.updates_per_batch,
        "eval_every": args.eval_every,
        "max_probe_output_tokens": args.probe_count * args.group_size * args.max_tokens,
        "max_train_output_tokens": args.train_count * args.group_size * args.max_tokens,
    }
    if args.instruction_data:
        settings.update(instruction_data=str(args.instruction_data), instruction_partial=args.instruction_partial,
                        extra_instruction_prompts=len(extra_rows), instruction_token_cap=1024)
        if args.mixed:
            settings["train_count"] += len(extra_rows)
            settings["eligible_training_prompts"] += len(extra_rows)
            settings["max_train_output_tokens"] += len(extra_rows) * args.group_size * min(1024,args.max_tokens)
        else:
            settings["max_train_output_tokens"] = args.train_count * args.group_size * min(1024,args.max_tokens)
            settings["max_probe_output_tokens"] = args.probe_count * args.group_size * min(1024,args.max_tokens)
    rows = {"probe": train[:args.probe_count], "train": train[args.probe_count:total], "dev": dev}
    previous_steps = 0
    if args.continue_from:
        prior = json.loads((args.continue_from / "checkpoint_info.json").read_text())
        earlier = json.loads((args.continue_from / "settings.json").read_text())
        for key in ("source_sha256", "seed", "max_tokens", "group_size", "batch_size", "kl_beta",
                    "clip_eps", "learning_rate", "updates_per_batch", "renderer", "truncation_penalty"):
            if earlier.get(key, 0.0) != settings[key]:
                parser.error(f"Prior run used different {key}; keep it fixed for continuation")
        processed = prior["token_usage"]["groups"]
        if args.instruction_data and earlier.get("instruction_partial") != args.instruction_partial:
            parser.error("Instruction reward must match the previous segment")
        seen = set(earlier["prompt_ids"][:processed]) | set(prior.get("previous_prompt_ids", []))
        if len(seen) >= len(train) or not seen.issubset({row["id"] for row in train}):
            parser.error("Prior prompt list leaves no valid new training cohort")
        rows["train"] = [row for row in train if row["id"] not in seen]
        sampler_path, state_path = earlier["sampler"], prior["state_path"]
        starting_sampler_path = prior["checkpoint_path"]
        previous_steps = prior["training"]["steps"]
        settings.update(sampler=sampler_path, state=state_path, previous_steps=previous_steps,
                        previous_prompt_ids=sorted(seen), train_count=len(rows["train"]),
                        max_train_output_tokens=len(rows["train"]) * args.group_size * args.max_tokens)
    if any(step <= previous_steps or (step - previous_steps) % args.updates_per_batch
           for step in args.save_at_step):
        parser.error("--save-at-step must be a future update on a batch boundary")
    if args.mode == "plan":
        print(json.dumps(settings, indent=2))
        return
    selected = rows[args.mode]
    if args.output.exists() and not args.resume_snapshot:
        parser.error(f"Output directory already exists: {args.output}")
    batches = [selected[i:i+args.batch_size] for i in range(0,len(selected),args.batch_size)]
    if extra_rows and args.mode == "train":
        for j, batch in enumerate(batches):
            batch.extend(extra_rows[j*len(extra_rows)//len(batches):(j+1)*len(extra_rows)//len(batches)])
    saved_settings = {**settings, "prompt_ids": [r["id"] for batch in batches for r in batch]}
    reports, snapshots = [], []
    if args.resume_snapshot:
        def load_record(name):
            return json.loads((args.output / name).read_text())
        if load_record("settings.json") != saved_settings or (args.output/"summary.json").exists():
            raise ValueError("Cannot resume with changed settings or after training completed")
        reports = [json.loads(line) for line in (args.output/"steps.jsonl").read_text().splitlines()]
        snapshots = load_record("intermediate_samplers.json")
        if (not reports or not snapshots or reports[-1]["updates"] != snapshots[-1]["step"]
                or any(r["batch"] != i or r["groups"] != len(batches[i-1])
                       for i,r in enumerate(reports,1))):
            raise ValueError("Latest paired snapshot must match the last complete batch")
        state_path = snapshots[-1]["state"]
    service = tinker.ServiceClient()
    initial_sampler = service.create_sampling_client(model_path=sampler_path).result()
    if initial_sampler.get_base_model() != MODEL:
        raise SystemExit(f"The sampler must use {MODEL}")
    client = adam = None
    if args.mode == "train":
        try:
            restore = (service.create_training_client_from_state_with_optimizer if args.continue_from or args.resume_snapshot
                       else service.create_training_client_from_state)
            client = restore(
                state_path, weights_access_token=os.getenv("TINKER_WEIGHTS_ACCESS_TOKEN") or None,
            ).result()
        except (tinker.NotFoundError, tinker.RequestFailedError) as exc:
            if not isinstance(exc, tinker.NotFoundError) and "Path not found" not in str(exc):
                raise
            raise SystemExit("Tinker could not load the training state with this account. "
                             "Use an account with access to the paired state and sampler.") from exc
        adam = tinker.AdamParams(learning_rate=args.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(MODEL))
    rng = random.Random(args.seed)
    for _ in settings.get("previous_prompt_ids", []):
        rng.randrange(2**30)
    if not args.resume_snapshot:
        args.output.mkdir(parents=True)
        write_json(args.output / "settings.json", saved_settings)
    totals, updates, trained_ids = Counter(), previous_steps, []
    for report, batch_rows in zip(reports, batches):
        totals.update({k:v for k,v in report.items() if k not in ("batch","updates","optimizer_metrics")})
        updates = report["updates"]
        for row in batch_rows:
            rng.randrange(2**30)
            if report["informative_groups"]:
                trained_ids.append(row["id"])
    outcomes = []
    dev_history = []
    best = None

    def evaluate_checkpoint(sampler, existing_paths=None):
        nonlocal best
        candidate = {"step": updates, **development_score(dev, sampler, renderer, args, task)}
        if best is None or checkpoint_rank(candidate) > checkpoint_rank(best):
            if existing_paths is None:
                tag = f"{args.output.name}-best-{updates}"
                existing_paths = (client.save_state(name=tag, ttl_seconds=args.candidate_ttl).result().path,
                                  client.save_weights_for_sampler(name=tag, ttl_seconds=args.candidate_ttl).result().path)
            best = {**candidate, "state_path": existing_paths[0], "checkpoint_path": existing_paths[1]}
            write_json(args.output / "best_checkpoint.json", best)
        dev_history.append(candidate)
        write_json(args.output / "dev_history.json", dev_history)
        print(json.dumps({"development": candidate, "best_step": best["step"]}), flush=True)

    if args.eval_every:
        baseline = (initial_sampler if not args.continue_from else
                    service.create_sampling_client(model_path=starting_sampler_path).result())
        evaluate_checkpoint(baseline, (state_path, starting_sampler_path))
    instruction_rng = random.Random(args.seed + 1) if extra_rows else None
    for batch_index, batch_rows in enumerate(batches[len(reports):],start=len(reports)):
        start = batch_index * args.batch_size
        if args.instruction_budget_usd is not None:
            # Uncached 9B prices per million tokens, including sampling-client reference logprobs.
            used = (0.30 * (totals["input_tokens"] + totals["reference_input_tokens"])
                    + 0.807 * totals["output_tokens"] + 1.463 * totals["training_input_tokens"])
            prompt_tokens = args.group_size * sum(renderer.build_generation_prompt(
                [{"role": "user", "content": row["prompt"]}]).length for row in batch_rows)
            generated = args.group_size * sum(
                min(1024, args.max_tokens) if r.get("task") == "instruction" else args.max_tokens
                for r in batch_rows
            )
            maximum = (0.30 * prompt_tokens + 0.807 * generated
                       + (prompt_tokens + generated) * (0.30 + args.updates_per_batch * 1.463))
            if used + maximum > 1e6 * args.instruction_budget_usd:
                print("Stopped at the instruction training budget", flush=True)
                break
        sampler = client.save_weights_and_get_sampling_client().result() if client else initial_sampler
        batch = sample_batch(batch_rows, sampler, renderer, rng,
                             args.max_tokens, 1 if args.mode == "dev" else args.group_size,
                             settings["temperature"], task,
                             args.code_partial_weight if args.mode != "dev" else 0.0, instruction_rng)
        penalty = args.truncation_penalty if client else 0.0
        stats = summarize(batch, penalty)
        metrics = []
        if client and stats["informative_groups"]:
            datums, targets, stats["reference_input_tokens"] = training_batch(batch, initial_sampler, penalty)
            trained_ids.extend(ident for ident, _, _ in batch)
            stats["training_input_tokens"] = sum(d.model_input.length for d in datums) * args.updates_per_batch

            def loss_fn(_datums, logprobs):
                return grpo_loss(logprobs, targets, args.clip_eps, args.kl_beta)

            for _ in range(args.updates_per_batch):
                result = client.forward_backward_custom(datums, loss_fn).result()
                client.optim_step(adam).result()
                metrics.append(result.metrics)
                updates += 1
            schedule_step = updates if args.instruction_data else updates - previous_steps
            scheduled = args.save_every and schedule_step % args.save_every == 0
            if (scheduled or updates in args.save_at_step) and start + args.batch_size < len(selected):
                if args.resume_snapshot:
                    from experiments.prune_scored_mix import prune
                    prune(args.output.parent, snapshots, tinker.RestClient())
                sampler = client.save_weights_for_sampler(
                    name=f"{args.output.name}-step-{updates}", ttl_seconds=args.candidate_ttl,
                ).result().path
                record = {"step": updates, "sampler": sampler}
                if args.save_paired:
                    record["state"] = client.save_state(name=f"{args.output.name}-step-{updates}",
                                                        ttl_seconds=args.candidate_ttl).result().path
                snapshots.append(record)
                write_json(args.output / "intermediate_samplers.json", snapshots)
                if args.snapshot_eval_budget is not None:
                    from experiments.evaluate_constraint_grpo import evaluate
                    from experiments.prune_scored_mix import prune
                    from finetune.verify_eval import BENCHMARKS
                    root = args.output.parent
                    for benchmark in BENCHMARKS:
                        try:
                            evaluate(root/"evaluated"/str(updates)/(benchmark+".json"), benchmark,
                                     sampler, root=root, budget=args.snapshot_eval_budget, training_usd=0)
                        except RuntimeError as exc:
                            if "Remaining budget cannot cover" not in str(exc):
                                raise
                            break  # The final sweep can use any unspent training allowance.
                    prune(root, snapshots, tinker.RestClient())
        totals.update(stats)
        report = {"batch": start // args.batch_size + 1, "updates": updates,
                  **stats, "optimizer_metrics": metrics}
        with (args.output / "steps.jsonl").open("a") as log:
            log.write(json.dumps(report) + "\n")
        if args.mode == "dev":
            for ident, _, [(reply, correct, has_answer, _, _, _)] in batch:
                outcomes.append({"id": ident, "correct": correct, "scorable_answer": has_answer,
                                 "stop_reason": reply.stop_reason, "tokens": len(reply.tokens)})
        print(json.dumps(report), flush=True)
        if (args.eval_every and updates > dev_history[-1]["step"]
                and ((updates - previous_steps) % args.eval_every == 0
                     or start + args.batch_size >= len(selected))):
            evaluate_checkpoint(client.save_weights_and_get_sampling_client().result())
    write_json(args.output / "summary.json", {**totals, "updates": updates,
               "updates_this_run": updates - previous_steps, "outcomes": outcomes})
    if client:
        if updates == previous_steps:
            raise SystemExit("No updates: the sampled groups did not contain mixed rewards")
        tag = args.output.name
        if best and best["step"] == updates:
            state, sampler = best["state_path"], best["checkpoint_path"]
        else:
            state = client.save_state(name=tag, ttl_seconds=args.candidate_ttl).result().path
            sampler = client.save_weights_for_sampler(name=tag, ttl_seconds=args.candidate_ttl).result().path
        write_json(args.output / "checkpoint_info.json", {
            "stage": f"{task}_grpo", "base_model": MODEL, "renderer_name": RENDERER,
            "state_path": state, "checkpoint_path": sampler, "resumed_from": state_path,
            "published": False, "checkpoint_ttl_seconds": args.candidate_ttl,
            "training": {**settings, "steps": updates, "lora_rank": client.get_info().lora_rank,
                         "optimizer_reset": not args.continue_from}, "trained_example_ids": trained_ids,
            "previous_prompt_ids": settings.get("previous_prompt_ids", []),
            "token_usage": totals,
            **({"best_on_dev": best} if best else {}),
        })
        print("GRPO sampler:", sampler, flush=True)


if __name__ == "__main__":
    main()
