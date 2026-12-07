"""Release temporary pairs only after their complete evaluation is saved."""
from pathlib import Path

import tinker
from experiments.run_full_mix import read
from finetune.verify_eval import BENCHMARKS


def prune(root: Path, snapshots, rest):
    eligible = []
    for pair in snapshots:
        metrics = []
        for task, (count, metric) in BENCHMARKS.items():
            path = root/"evaluated"/str(pair["step"])/(task+".json")
            if not path.exists():
                break
            data = read(path)
            if data["checkpoint_path"] != pair["sampler"] or len(data["samples"]) != count:
                raise ValueError(f"Invalid evaluation cache: {path}")
            metrics.append(data["metrics"][metric])
        if len(metrics) == len(BENCHMARKS):
            eligible.append((sum(metrics)/len(metrics),pair))
    if not eligible:
        return
    best = max(eligible,key=lambda item:item[0])[1]
    live = {}
    for _, pair in eligible:
        if pair in (best,snapshots[-1]):
            continue
        for key in ("state","sampler"):
            path = pair[key]
            run = tinker.types.ParsedCheckpointTinkerPath.from_tinker_path(path).training_run_id
            if run not in live:
                live[run] = {r.tinker_path:r for r in rest.list_checkpoints(run).result().checkpoints}
            record = live[run].get(path)
            if record and not record.public and record.expires_at is not None:
                rest.delete_checkpoint_from_tinker_path(path).result()
                print("Released scored temporary checkpoint",path,flush=True)
