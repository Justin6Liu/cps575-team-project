"""Publish an evaluated sampler and confirm that the service lists it without an expiry."""

import argparse
import json
from pathlib import Path

import tinker

from finetune.data import write_json
from finetune.verify_eval import scores


def publish(run):
    metadata_path = run / "checkpoint_info.json"
    info = json.loads(metadata_path.read_text())
    sampler = info["checkpoint_path"]
    result_path = run / "full_eval.json"
    scores(result_path, json.loads(result_path.read_text()), sampler)
    rest = tinker.RestClient()
    run_id = tinker.types.ParsedCheckpointTinkerPath.from_tinker_path(sampler).training_run_id

    def lookup():
        records = rest.list_checkpoints(run_id).result().checkpoints
        return next(c for c in records if c.tinker_path == sampler and c.checkpoint_type == "sampler")

    record = lookup()
    if record.expires_at is not None:
        raise ValueError(f"Checkpoint has an expiry: {record.expires_at}")
    if not record.public:
        rest.publish_checkpoint_from_tinker_path(sampler).result()
        record = lookup()
    if not record.public or record.expires_at is not None:
        raise RuntimeError("Tinker did not confirm a public sampler with no expiry")
    info["published"] = True
    write_json(metadata_path, info)
    print(f"{sampler} public={record.public} expires_at={record.expires_at}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    publish(parser.parse_args().run)
