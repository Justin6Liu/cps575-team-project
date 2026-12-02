"""Generate and verify offline math targets from a specified Tinker teacher."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from finetune.data import (
    ANSWER_LINE, file_sha256, math_completion, numeric_answer, positive_int, prepared_rows,
    read_jsonl, validate_source, write_json, write_jsonl,
)


def verify_target(response, expected):
    """Require a worked solution and a final numeric line matching GSM8K's reference."""
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return None, "unclosed_thinking"
    text = text.strip()
    lines = text.splitlines()
    match = ANSWER_LINE.fullmatch(lines[-1]) if lines else None
    if not match:
        return None, "missing_final_answer"
    actual = numeric_answer(match[1])
    if actual is None:
        return None, "unparseable_final_answer"
    reference = numeric_answer(expected)
    if reference is None:
        raise ValueError(f"Invalid GSM8K reference answer: {expected!r}")
    if actual != reference:
        return None, "wrong_final_answer"
    reasoning = "\n".join(lines[:-1]).strip()
    if not reasoning or ANSWER_LINE.search(reasoning):
        return None, "missing_or_multiple_answers"
    return math_completion(reasoning, expected), "accepted"


def generate(args):
    pool_file = args.data_dir / "distill_pool.jsonl"
    pool = prepared_rows(args.data_dir, pool_file.name)
    if not pool or args.limit > len(pool):
        raise ValueError(f"Requested {args.limit} teacher prompts from a pool of {len(pool)}")
    by_id = {}
    for row in pool:
        validate_source(row)
        if row["task"] != "math" or row["id"] in by_id:
            raise ValueError(f"Unexpected or duplicate distillation prompt: {row['id']}")
        by_id[row["id"]] = row

    renderer_name = args.teacher_renderer or model_info.get_recommended_renderer_name(args.teacher_model)
    settings = {
        "teacher_model": args.teacher_model, "teacher_renderer": renderer_name,
        "temperature": 0.0, "max_tokens": args.max_tokens, "pool_sha256": file_sha256(pool_file),
        "prompt": "student user prompt with an extra request for a visible worked solution",
    }
    settings_file = args.output_dir / "teacher_settings.json"
    audit_file = args.output_dir / "teacher_attempts.jsonl"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise ValueError("Teacher settings or data changed; use a new output directory")
    cached = read_jsonl(audit_file) if audit_file.exists() else []
    if cached and not settings_file.exists():
        raise ValueError(f"Missing teacher settings for existing audit {audit_file}")
    requested = pool[:args.limit]
    if [row["id"] for row in cached] != [row["id"] for row in pool[:len(cached)]]:
        raise ValueError("Cached attempts do not match the prepared prompt order")
    write_json(settings_file, settings)
    pending = requested[len(cached):]
    if pending:
        renderer = renderers.get_renderer(renderer_name, get_tokenizer(args.teacher_model))
        client = tinker.ServiceClient().create_sampling_client(base_model=args.teacher_model).result()
        params = tinker.SamplingParams(
            max_tokens=args.max_tokens, temperature=0.0, stop=renderer.get_stop_sequences()
        )
        for start in range(0, len(pending), args.concurrency):
            jobs = []
            for row in pending[start:start + args.concurrency]:
                prompt = row["messages"][0]["content"] + "\nInclude the worked solution in your final response."
                future = client.sample(
                    prompt=renderer.build_generation_prompt([{"role": "user", "content": prompt}]),
                    num_samples=1, sampling_params=params,
                )
                jobs.append((row, future))
            for row, future in jobs:
                sequence = future.result().sequences[0]
                message, _ = renderer.parse_response(sequence.tokens)
                cached.append({
                    "id": row["id"], "response": renderers.get_text_content(message),
                    "stop_reason": sequence.stop_reason, "tokens": len(sequence.tokens),
                })
            write_jsonl(audit_file, cached)
            print(f"Generated {len(cached)}/{args.limit} teacher responses", flush=True)

    accepted, counts = [], Counter()
    for attempt in cached[:args.limit]:
        row = by_id[attempt["id"]]
        if attempt["stop_reason"] == "length" or attempt["tokens"] >= args.max_tokens:
            target, status = None, "truncated"
        else:
            target, status = verify_target(attempt["response"], row["answer"])
        counts[status] += 1
        if target is not None:
            accepted.append({
                **row, "teacher_model": args.teacher_model,
                "messages": [row["messages"][0], {"role": "assistant", "content": target}],
            })
    target_path = args.output_dir / "teacher_targets.jsonl"
    write_jsonl(target_path, accepted)
    write_json(args.output_dir / "teacher_manifest.json", {
        **settings, "attempted": args.limit, "outcomes": counts,
        "targets_sha256": file_sha256(target_path),
    })
    print(f"Teacher verification: {dict(counts)}", flush=True)
    if not accepted:
        raise SystemExit("No verified targets. Review teacher_attempts.jsonl before training.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--teacher-renderer")
    parser.add_argument("--limit", type=positive_int, default=50)
    parser.add_argument("--max-tokens", type=positive_int, default=1024)
    parser.add_argument("--concurrency", type=positive_int, default=8)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
