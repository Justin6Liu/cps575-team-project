"""Contrast verified correct and incorrect completions on the same training prompts."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import tinker
import torch
from tinker_cookbook import renderers
from tinker_cookbook.preference.train_dpo import compute_dpo_loss
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.renderer_utils import strip_thinking
from experiments.distill_multitask import verified_answer
from experiments.rejection_sample import CAPS, independent_samples
from finetune.data import (
    MODEL,
    RENDERER,
    file_sha256,
    prepared_rows,
    read_jsonl,
    write_json,
    write_jsonl,
)


def build_pairs(args, parent, renderer, sampler):
    cfg = json.loads((args.selections / "settings.json").read_text())
    rows = {}
    for directory in (args.math, args.plans):
        if cfg["sources"][str(directory)] != file_sha256(directory / "prompts.jsonl"):
            raise ValueError("Source pool hash mismatch")
        rows.update((r["id"], r) for r in prepared_rows(directory, "prompts.jsonl"))
    if cfg["sampler"] != parent["checkpoint_path"]:
        raise ValueError("Selection prompts belong to a different parent")
    previous = read_jsonl(args.selections / "selections.jsonl")
    selected = [(i, rows[s["id"]]) for i, s in enumerate(previous) if 0 < s["passed"] < 3]
    out = args.output / "pairs.jsonl"
    pairs = read_jsonl(out) if out.exists() else []
    if [r["id"] for r in pairs] != [r["id"] for _, r in selected[: len(pairs)]]:
        raise ValueError("Existing preference records differ from the training cohort")
    for start in range(len(pairs), len(selected), 32):
        pending = []
        for i, row in selected[start : start + 32]:
            prompt = renderer.build_generation_prompt([{"role": "user", "content": row["prompt"]}])
            params = tinker.SamplingParams(
                max_tokens=CAPS[row["task"]],
                temperature=cfg["temperature"],
                top_p=1,
                stop=renderer.get_stop_sequences(),
                seed=cfg["seed"] + 3 * i,
            )
            pending.append((row, prompt, independent_samples(sampler, prompt, params, 3)))
        for row, prompt, futures in pending:
            good, bad = [], []
            outputs = [f.result().sequences[0] for f in futures]
            for seq in outputs:
                if not seq.tokens or seq.stop_reason == "length":
                    continue
                msg, _ = renderer.parse_response(seq.tokens)
                final = strip_thinking(renderers.get_text_content(msg)).strip()
                (good if verified_answer(row, final) else bad).append(seq.tokens)
            entry = {
                "id": row["id"],
                "task": row["task"],
                "input_tokens": len(outputs) * prompt.length,
                "output_tokens": sum(len(s.tokens) for s in outputs),
            }
            if good and bad:
                win, lose = min(
                    ((a, b) for a in good for b in bad),
                    key=lambda pair: abs(len(pair[0]) - len(pair[1])),
                )
                entry.update(prompt=prompt.to_ints(), chosen=win, rejected=lose)
            pairs.append(entry)
        write_jsonl(out, pairs)
        print(
            f"{len(pairs)}/{len(selected)} prompts, {sum('chosen' in p for p in pairs)} pairs",
            flush=True,
        )
    return [p for p in pairs if "chosen" in p]


def update(client, sampler, batch, beta):
    data, sizes, requests = [], [], []
    for row in batch:
        prompt = row["prompt"]
        for key in ("chosen", "rejected"):
            reply = row[key]
            ids = prompt + reply
            data.append(
                tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(ids[:-1]),
                    loss_fn_inputs={
                        "target_tokens": np.array(ids[1:], dtype=np.int64),
                        "weights": np.array(
                            [0.0] * (len(prompt) - 1) + [1.0] * len(reply), dtype=np.float32
                        ),
                    },
                )
            )
            sizes.append(len(reply))
            requests.append(
                sampler.compute_logprobs(
                    tinker.ModelInput.from_ints(ids), prompt_logprobs_last_n=len(reply)
                )
            )
    ref = []
    for request, size in zip(requests, sizes, strict=True):
        tail = request.result()[-size:]
        if len(tail) != size or any(value is None for value in tail):
            raise ValueError("Reference probability alignment mismatch")
        ref.append(torch.tensor(tail, dtype=torch.float32).sum())

    def loss_fn(datums, all_logprobs):
        summed = [seq[-size:].float().sum() for seq, size in zip(all_logprobs, sizes, strict=True)]
        return compute_dpo_loss(summed[::2], summed[1::2], ref[::2], ref[1::2], beta)

    result = client.forward_backward_custom(data, loss_fn).result()
    return result.metrics, sum(d.model_input.length for d in data)


def main(args):
    parent = json.loads((args.parent / "checkpoint_info.json").read_text())
    if parent["base_model"] != MODEL or parent["renderer_name"] != RENDERER:
        raise ValueError("Unexpected parent")
    if (args.output / "checkpoint_info.json").exists():
        raise ValueError("Checkpoint already exists")
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(MODEL))
    service = tinker.ServiceClient()
    sampler = service.create_sampling_client(model_path=parent["checkpoint_path"]).result()
    pairs = build_pairs(args, parent, renderer, sampler)
    if not pairs:
        raise ValueError("No independently verified preference pairs")
    random.Random(6701).shuffle(pairs)
    client = service.create_training_client_from_state(parent["state_path"]).result()
    adam = tinker.AdamParams(learning_rate=0.000008, beta1=0.9, beta2=0.95, eps=1e-8)
    history, used = [], 0
    for start in range(0, len(pairs), 8):
        metrics, size = update(client, sampler, pairs[start : start + 8], 0.1)
        client.optim_step(adam).result()
        used += size
        history.append({"step": len(history) + 1, "training_input_tokens": size, **metrics})
        write_jsonl(args.output / "steps.jsonl", history)
        print(history[-1], flush=True)
    name = "verified-preference"
    state = client.save_state(name=name, ttl_seconds=None).result().path
    weights = client.save_weights_for_sampler(name=name, ttl_seconds=None).result().path
    write_json(
        args.output / "checkpoint_info.json",
        {
            "stage": "dpo",
            "base_model": MODEL,
            "renderer_name": RENDERER,
            "state_path": state,
            "checkpoint_path": weights,
            "resumed_from": parent["state_path"],
            "published": False,
            "training": {
                "steps": len(history),
                "batch_pairs": 8,
                "beta": 0.1,
                "learning_rate": 0.000008,
                "seed": 6701,
                "lora_rank": parent["training"]["lora_rank"],
                "optimizer_reset": True,
            },
            "training_input_tokens": used,
            "counts": Counter(p["task"] for p in pairs),
            "trained_example_ids": [p["id"] for p in pairs],
            "pairs_sha256": file_sha256(args.output / "pairs.jsonl"),
            "selection_sha256": file_sha256(args.selections / "selections.jsonl"),
        },
    )
    print("Private sampler", weights, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "selections", "plans", "math", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
