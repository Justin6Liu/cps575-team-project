"""Shared example formats and file helpers."""

import hashlib
import json
import re
import tempfile
import unicodedata
from fractions import Fraction
from pathlib import Path

MODEL = "Qwen/Qwen3.5-9B-Base"
RENDERER = "role_colon"
SOURCES = {
    "instruction": "allenai/tulu-3-sft-mixture",
    "math": "openai/gsm8k",
    "code": "nvidia/OpenCodeInstruct",
}
ADDITIONAL_TRAINING_SOURCES = {
    "code": {"KodCode/KodCode-Light-RL-10K"},
    "math": {"DigitalLearningGmbH/MATH-lighteval"},
    "instruction": {"HuggingFaceH4/no_robots", "allenai/IF_sft_data_verified", "allenai/IF_multi_constraints_upto5"},
}
MATH_INSTRUCTION = "Show your work briefly and put the final number on its own line as ANSWER: <number>."
NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+|/[0-9]+)?")
ANSWER_LINE = re.compile(r"(?im)^\s*ANSWER:[ \t]*([^\r\n]+)[ \t]*$")


def numeric_answer(value):
    value = value.strip().replace("−", "-")
    if NUMBER.fullmatch(value):
        try:
            return Fraction(value.replace(",", ""))
        except (ValueError, ZeroDivisionError):
            pass
    return None


def math_completion(reasoning, answer):
    return f"{reasoning.strip()}\n\nANSWER: {answer.strip()}".strip()


def pair(prompt, response):
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]


def prompt_key(prompt):
    normalized = unicodedata.normalize("NFKC", prompt).casefold()
    return re.sub(r"[\W_]+", "", normalized)


def user_prompts(row):
    return [message["content"] for message in row["messages"] if message["role"] == "user"]


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_text(path, parts):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(parts)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_jsonl(path, rows):
    write_text(path, (json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def write_json(path, value):
    write_text(path, [json.dumps(value, ensure_ascii=False, indent=2) + "\n"])


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepared_rows(directory, filename):
    manifest_path = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text())
    except FileNotFoundError:
        raise SystemExit(
            f"Missing {manifest_path}. Run finetune.prepare_data with --output-dir {directory} first."
        ) from None
    path = directory / filename
    if file_sha256(path) != manifest["files"][filename]:
        raise ValueError(f"{path} does not match the preparation manifest")
    return read_jsonl(path)


def validate_source(row):
    task = row["task"]
    allowed = {SOURCES[task], *ADDITIONAL_TRAINING_SOURCES.get(task, ())} if task in SOURCES else set()
    if row["split"] != "train" or row["dataset"] not in allowed:
        raise ValueError(f"Unexpected training data provenance for {row['id']}")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise ValueError("expected a positive integer")
    return value
