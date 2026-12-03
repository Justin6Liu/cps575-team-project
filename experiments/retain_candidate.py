"""Keep an improved private candidate or retire its expiring, archived weights."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import mean

import tinker

from finetune.data import file_sha256, write_json
from finetune.verify_eval import scores


def measured(path):
    result = json.loads(path.read_text())
    return result, scores(path, result, result["checkpoint_path"])


def review(run, archive, incumbent):
    metadata = json.loads((run / "checkpoint_info.json").read_text())
    output = archive.parent / "retention.json"
    if output.exists():
        previous = json.loads(output.read_text())
        if previous["checkpoint_path"] != metadata["checkpoint_path"]:
            raise ValueError("Archive belongs to a different sampler")
        print(previous["action"], archive, flush=True)
        return
    result, metrics = measured(archive)
    baseline, baseline_scores = measured(incumbent)
    pinned, _ = measured(Path("submission.json"))
    local = run / "full_eval.json"
    if (
        not metadata.get("checkpoint_ttl_seconds")
        or metadata.get("published")
        or result["checkpoint_path"] != metadata["checkpoint_path"]
        or result["checkpoint_path"] in {baseline["checkpoint_path"], pinned["checkpoint_path"]}
        or result["settings"] != baseline["settings"]
        or local.read_bytes() != archive.read_bytes()
        or archive.read_bytes() != subprocess.check_output(["git", "show", f"HEAD:{archive}"])
    ):
        raise ValueError(
            "Expected a completed, private, expiring candidate with an exact committed archive"
        )
    rest = tinker.RestClient()
    paths = {metadata["checkpoint_path"], metadata["state_path"]}
    run_id = tinker.types.ParsedCheckpointTinkerPath.from_tinker_path(
        metadata["checkpoint_path"]
    ).training_run_id

    def records():
        return {r.tinker_path: r for r in rest.list_checkpoints(run_id).result().checkpoints}

    live = records()
    if (
        set(live) - paths
        or any(r.public for r in live.values())
        or {
            tinker.types.ParsedCheckpointTinkerPath.from_tinker_path(p).training_run_id
            for p in paths
        }
        != {run_id}
    ):
        raise ValueError("Unexpected public checkpoint, run ID or extra artifacts")
    best = mean(metrics.values()) > mean(baseline_scores.values())
    if best:
        if set(live) != paths:
            raise RuntimeError("An improved checkpoint is missing an artifact")
        for path in sorted(paths):
            if live[path].expires_at is not None:
                rest.set_checkpoint_ttl_from_tinker_path(path, ttl_seconds=None).result()
        after = records()
        if set(after) != paths or any(r.public or r.expires_at is not None for r in after.values()):
            raise RuntimeError("Permanent private retention was not confirmed")
        action = "retained privately without expiry"
    else:
        if any(r.expires_at is None for r in live.values()):
            raise ValueError("The candidate contains a permanent checkpoint")
        for path in sorted(live):
            rest.delete_checkpoint_from_tinker_path(path).result()
        if records():
            raise RuntimeError("Tinker still lists the archived candidate")
        action = "retired private candidate"
    inventory = rest.list_user_checkpoints(limit=100).result()
    totals = {}
    if len(inventory.checkpoints) == inventory.cursor.total_count:
        totals = {
            "account_checkpoint_count": len(inventory.checkpoints),
            "account_checkpoint_bytes": sum(r.size_bytes for r in inventory.checkpoints),
        }
    write_json(
        output,
        {
            "action": action,
            "checkpoint_path": metadata["checkpoint_path"],
            "archive_sha256": file_sha256(archive),
            "scores": metrics,
            "mean": mean(metrics.values()),
            "comparison_mean": mean(baseline_scores.values()),
            "reviewed_paths": sorted(paths),
            **totals,
        },
    )
    print(action, archive, f"{mean(metrics.values()):.4%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "archive", "incumbent"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    review(args.run, args.archive, args.incumbent)
