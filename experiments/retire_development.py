"""Release a named, private, expiring run after its exact development result is committed."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import tinker

from finetune.data import file_sha256, write_json


def retire(directory):
    meta = json.loads((directory / "checkpoint_info.json").read_text())
    path = meta["checkpoint_path"]
    name = path.rsplit("/", 1)[1]
    key = hashlib.sha256(path.encode()).hexdigest()[:16]
    local = Path("runs/repair/development") / key / "scores.json"
    archive = Path("experiments/repair/development") / (name + ".json")
    output = Path("experiments/repair/retention") / (name + ".json")
    data = json.loads(local.read_text())
    split = json.loads(Path("experiments/repair/split.json").read_text())
    if (not meta.get("checkpoint_ttl_seconds") or meta["published"]
            or data["checkpoint"] != path or data["development_sha256"] != split["split_hashes"]["dev"]
            or [r["id"] for r in data["items"]] != split["development_ids"]
            or archive.read_bytes() != local.read_bytes()
            or archive.read_bytes() != subprocess.check_output(["git", "show", f"HEAD:{archive}"])):
        raise ValueError("Expected an expiring private sampler with its exact, committed development scores")
    if output.exists():
        if json.loads(output.read_text())["checkpoint"] != path:
            raise ValueError("Retention record belongs to another run")
        return
    paths = {path, meta["state_path"]}
    ids = {tinker.types.ParsedCheckpointTinkerPath.from_tinker_path(p).training_run_id for p in paths}
    if len(paths) != 2 or len(ids) != 1:
        raise ValueError("Invalid run metadata")
    api = tinker.RestClient()
    run_id = ids.pop()
    records = api.list_checkpoints(run_id).result().checkpoints
    if (any(r.public or r.expires_at is None for r in records)
            or {r.tinker_path for r in records} - paths):
        raise ValueError("Unexpected permanent, public, or unrelated artifacts")
    for record in records:
        api.delete_checkpoint_from_tinker_path(record.tinker_path).result()
    if api.list_checkpoints(run_id).result().checkpoints:
        raise RuntimeError("Private artifacts still present")
    write_json(output, {"checkpoint": path, "action": "retired after development evaluation",
                        "paths": sorted(paths), "development_sha256": file_sha256(archive)})
    print("Released", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="+")
    for directory in parser.parse_args().run:
        retire(directory)
