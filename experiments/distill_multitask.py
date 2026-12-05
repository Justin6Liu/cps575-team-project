"""Generate, verify and cache training targets from a larger Tinker teacher."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import tinker
from math_verify import parse, verify
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.renderer_utils import strip_thinking
from finetune.data import (
    ANSWER_LINE,
    file_sha256,
    pair,
    prepared_rows,
    read_jsonl,
    write_json,
    write_jsonl,
)
from finetune.prepare_data import python_solution

TEACHER = "Qwen/Qwen3.5-397B-A17B"
RENDERER = "qwen3_5_disable_thinking"
CAPS = {"math": 2048, "code": 1200, "instruction": 900}


def meets_format(kind, answer):
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    paragraphs = re.split(r"\n\s*\n", answer.strip())
    words = re.findall(r"\b[\w'-]+\b", answer)
    if kind == "json":
        try:
            obj = json.loads(answer)
        except ValueError:
            return False
        return (
            isinstance(obj, dict)
            and set(obj) == {"summary", "details"}
            and isinstance(obj["summary"], str)
            and bool(obj["summary"].strip())
            and isinstance(obj["details"], list)
            and len(obj["details"]) == 3
            and all(isinstance(s, str) and s.strip() for s in obj["details"])
        )
    if kind == "bullets":
        return len(lines) == 4 and all(
            s.startswith("- ") and 5 <= len(s[2:].split()) <= 25 for s in lines
        )
    if kind == "sections":
        return (
            lines[0:1] == ["## Overview"]
            and [s for s in lines if s.startswith("#")] == ["## Overview", "## Details"]
            and lines.index("## Details") > 1
            and lines[-1] != "## Details"
        )
    if kind == "lower":
        return answer == answer.lower() and 35 <= len(words) <= 80 and "!" not in answer
    if kind == "numbered":
        return len(paragraphs) == 3 and all(
            s.startswith(f"{i}. ") for i, s in enumerate(paragraphs, 1)
        )
    if kind == "ending":
        return len(paragraphs) == 2 and answer.endswith("in practice.")
    if kind == "single":
        return (
            len(paragraphs) == 1
            and 45 <= len(words) <= 75
            and "," not in answer
            and not any(s.startswith(("- ", "* ")) for s in lines)
        )
    if kind == "table":
        cells = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
        return (
            len(cells) == 5
            and cells[0] == ["Point", "Explanation"]
            and len(cells[1]) == 2
            and all(re.fullmatch(r":?-{3,}:?", c) for c in cells[1])
            and all(len(r) == 2 and all(r) for r in cells[2:])
        )
    raise ValueError(f"Unknown format {kind}")


def _run_isolated_code(code, driver, *test_args):
    if sys.platform != "darwin":
        raise RuntimeError("Regenerating verified code targets requires the isolated macOS runner")
    executable = Path(__file__).parent / "macos-bin/python"
    with tempfile.TemporaryDirectory() as directory:
        try:
            return subprocess.run(
                [str(executable.resolve()), "-c", driver, code, *test_args],
                cwd=directory,
                env={"MBPP_PYTHON_ROOT": sys.base_prefix, "TMPDIR": tempfile.gettempdir()},
                check=False,
                capture_output=True,
                timeout=4,
            )
        except subprocess.TimeoutExpired:
            return None


def tested_code(text, tests):
    code = python_solution(text)
    if not code:
        return None
    driver = (
        "import sys\n"
        "ns = {'__name__': 'candidate'}\n"
        "exec(compile(sys.argv[1], '<solution>', 'exec'), ns)\n"
        "exec(compile(sys.argv[2], '<tests>', 'exec'), ns)\n"
        "print('ALL_TRAINING_TESTS_COMPLETED')"
    )
    result = _run_isolated_code(code, driver, "\n".join(tests))
    return (
        f"```python\n{code}\n```"
        if result is not None and result.returncode == 0
        and result.stdout.splitlines()[-1:] == [b"ALL_TRAINING_TESTS_COMPLETED"]
        else None
    )


def passed_code_tests(code, tests):
    """Count independent source assertions for partial credit in the code pilot."""
    driver = (
        "import sys\n"
        "solution = compile(sys.argv[1], '<solution>', 'exec')\n"
        "passed = 0\n"
        "for test in sys.argv[2:]:\n"
        "    ns = {'__name__': 'candidate'}\n"
        "    try:\n"
        "        exec(solution, ns)\n"
        "        exec(compile(test, '<test>', 'exec'), ns)\n"
        "    except Exception:\n"
        "        continue\n"
        "    passed += 1\n"
        "print('TRAINING_TESTS_PASSED', passed)"
    )
    result = _run_isolated_code(code, driver, *tests)
    if result is None or result.returncode or not result.stdout.splitlines():
        return 0
    prefix, _, count = result.stdout.splitlines()[-1].partition(b" ")
    if prefix != b"TRAINING_TESTS_PASSED" or not count.isdigit():
        return 0
    passed = int(count)
    return passed if passed <= len(tests) else 0


def verified_answer(row, answer):
    if not answer or (
        "target_word_limit" in row and len(answer.split()) > row["target_word_limit"]
    ):
        return None
    if row["task"] == "instruction":
        return (
            answer
            if meets_format(row["format"], answer) and row.get("forbid_mark", "\0") not in answer
            else None
        )
    if row["task"] == "code":
        return tested_code(answer, row["tests"])
    lines = answer.splitlines()
    final = ANSWER_LINE.fullmatch(lines[-1])
    if not final or not "\n".join(lines[:-1]).strip():
        return None
    actual = final[1].strip().strip("$").strip()
    expected = row["answer"].strip()
    if actual == expected:
        return answer
    try:
        correct = verify(parse(f"${expected}$"), parse(f"${actual}$"))
    except (ValueError, ArithmeticError, TypeError, TimeoutError):
        correct = False
    return answer if correct else None


def target(row, response):
    text = strip_thinking(response).strip()
    if not row.get("brief_plan"):
        return verified_answer(row, text)
    parts = re.fullmatch(r"PLAN[ \t]*\n(.*?)\nFINAL[ \t]*\n(.+)", text, flags=re.DOTALL)
    if not parts or not 1 <= len(parts[1].split()) <= 65:
        return None
    answer = verified_answer(row, parts[2].strip())
    if answer is None:
        return None
    return f"<think>{parts[1].strip()}</think>\n\n{answer}"


def run(args):
    rows = prepared_rows(args.pool, "prompts.jsonl")
    support = prepared_rows(args.pool, "support.jsonl")
    settings = {
        "teacher": TEACHER,
        "renderer": RENDERER,
        "temperature": 0,
        "max_tokens": CAPS,
        "pool_sha256": file_sha256(args.pool / "prompts.jsonl"),
    }
    settings_file = args.output / "teacher_settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise ValueError("Teacher configuration changed; use a new output directory")
    write_json(settings_file, settings)
    audit = args.output / "attempts.jsonl"
    attempts = read_jsonl(audit) if audit.exists() else []
    if [r["id"] for r in attempts] != [r["id"] for r in rows[: len(attempts)]]:
        raise ValueError("Cached prompts do not match this pool")
    requested = rows[: args.limit]
    pending = requested[len(attempts) :]
    if pending:
        renderer = renderers.get_renderer(RENDERER, get_tokenizer(TEACHER))
        sampler = tinker.ServiceClient().create_sampling_client(base_model=TEACHER).result()
        for start in range(0, len(pending), args.concurrency):
            jobs = []
            for row in pending[start : start + args.concurrency]:
                prompt = renderer.build_generation_prompt(
                    [{"role": "user", "content": row.get("teacher_prompt", row["prompt"])}]
                )
                params = tinker.SamplingParams(
                    max_tokens=CAPS[row["task"]], temperature=0, stop=renderer.get_stop_sequences()
                )
                jobs.append(
                    (
                        row,
                        prompt.length,
                        sampler.sample(prompt=prompt, num_samples=1, sampling_params=params),
                    )
                )
            for row, size, future in jobs:
                seq = future.result().sequences[0]
                message, _ = renderer.parse_response(seq.tokens)
                text = renderers.get_text_content(message)
                accepted = None if seq.stop_reason == "length" else target(row, text)
                attempts.append(
                    {
                        "id": row["id"],
                        "task": row["task"],
                        "response": text,
                        "target": accepted,
                        "stop_reason": seq.stop_reason,
                        "input_tokens": size,
                        "output_tokens": len(seq.tokens),
                    }
                )
            write_jsonl(audit, attempts)
            print(
                f"{len(attempts)}/{len(requested)} sampled; accepted",
                dict(Counter(a["task"] for a in attempts if a["target"])),
                flush=True,
            )
    if len(requested) < len(rows):
        return
    accepted = []
    for row, item in zip(rows, attempts, strict=True):
        if item["target"]:
            accepted.append(
                {
                    "id": row["id"],
                    "dataset": row["dataset"],
                    "split": "train",
                    "task": row["task"],
                    "teacher": TEACHER,
                    "messages": pair(row["prompt"], item["target"]),
                }
            )
    if len({r["id"] for r in accepted + support}) != len(accepted) + len(support):
        raise ValueError("Duplicate IDs in mixed training data")
    out = args.output / "sft.jsonl"
    write_jsonl(out, accepted + support)
    write_json(
        args.output / "manifest.json",
        {
            **settings,
            "revisions": json.loads((args.pool / "manifest.json").read_text())["revisions"],
            "attempted": Counter(a["task"] for a in attempts),
            "accepted": Counter(r["task"] for r in accepted),
            "support": Counter(r["task"] for r in support),
            "support_sha256": file_sha256(args.pool / "support.jsonl"),
            "input_tokens": sum(a["input_tokens"] for a in attempts),
            "output_tokens": sum(a["output_tokens"] for a in attempts),
            "files": {"sft.jsonl": file_sha256(out)},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=32)
    run(p.parse_args())
