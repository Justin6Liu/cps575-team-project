# Multi-task SFT and offline math distillation

Run these commands from the worktree root after completing the [uv and API key setup](README.md#1-set-up-the-environment). The grading and submission requirements are in [PROJECT.md](PROJECT.md).

## Prepare data

Start with a small real-data pilot:

```bash
uv run --env-file .env python -m finetune.prepare_data --output-dir runs/pilot/data \
  --instruction 40 --math 30 --code 30 --reserve 30 &&
uv run --env-file .env python -m finetune.train --data-dir runs/pilot/data \
  --output-dir runs/pilot/sft --name pilot-sft --dry-run
```

The preparation defaults are 400 instruction, 300 math, 300 code, and 150 reserved
GSM8K prompts. Use a fresh run directory when scaling or changing counts. The
training counts are configurable and exclude the reserved pool. The training
streams use the train split of each source and a seeded shuffle buffer. The data
manifest records dataset revisions, counts, filtering outcomes, and file hashes.
Pass `--revisions-from` with a previous manifest to reuse its pinned revisions.

- **Instruction** uses single-turn user–assistant examples from selected Tülu 3
  instruction subsets. The manifest records the raw subset names that contributed.
- **Math** uses GSM8K's `main` configuration. Targets retain the worked solution
  and end with an explicit numeric `ANSWER:` line. A disjoint subset of GSM8K's
  training split is set aside for teacher generation.
- **Code** uses OpenCodeInstruct examples with a reported test score of 1.0 and a
  syntactically valid Python function in the target. Preparation parses the code
  without executing it.
- **Overlap screening** uses benchmark text solely to exclude candidate
  training prompts. It compares normalized prompts, lines, and longer embedded
  matches with IFEval, MATH-500, and MBPP (including both MBPP configurations and
  their prompt splits). It also filters duplicate training prompts. Inspect
  selected data and provenance for paraphrased overlap before committing to a full run.

## Train and save the SFT baseline

For a quick real-data wiring check run the command below with `--max-steps 3` in a
separate output directory. For the baseline, omit the step cap to train one
shuffled epoch by default. Use `--publish` for the course comparison checkpoint.

```bash
uv run --env-file .env python -m finetune.train --data-dir runs/pilot/data \
  --output-dir runs/pilot/sft --name pilot-sft --publish
```

The trainer uses `role_colon` with loss on assistant tokens. It excludes examples
that exceed the token limit rather than training on truncated targets. It saves a
resumable training state and a sampling checkpoint without a TTL, and logs their
paths, the actual targets and tasks used, and the training settings. Inspect
`checkpoint_info.json` for details of the run and publication status.

## Generate teacher targets and continue training

Set `TEACHER_MODEL` to your team's chosen Tinker model ID. Start with 10–30
responses, review the accepted and rejected outputs in `teacher_attempts.jsonl`,
then generate more with the same settings when the pilot looks good. Increase the
reserved data count when preparing a larger run.

```bash
uv run --env-file .env python -m finetune.generate_teacher --data-dir runs/pilot/data \
  --output-dir runs/pilot/teacher --teacher-model "${TEACHER_MODEL:?Set TEACHER_MODEL}" \
  --limit 30

uv run --env-file .env python -m finetune.train --data-dir runs/pilot/data \
  --output-dir runs/pilot/distillation --name pilot-distillation \
  --resume-from runs/pilot/sft/checkpoint_info.json \
  --teacher-dir runs/pilot/teacher --publish
```

Teacher generation uses the teacher's own renderer by default. It keeps visible
worked solutions that end with a numeric `ANSWER:` line matching the original
GSM8K answer. It rejects truncated outputs. Cached attempts are reused if you
rerun with the same settings and pool. Use a new teacher output directory when
changing the teacher, renderer, output length, or pool. The numeric verifier
checks the final answer, so review a sample of accepted intermediate reasoning.

Distillation loads the SFT weights into a new Tinker training run with a fresh
optimizer. By default it targets roughly 30% instruction and Python replay by
example count, subject to the number of available examples. The student still
uses `role_colon`. The training side rechecks the teacher file hashes, reserved
prompt IDs, prompt text, and numeric answers before continuing. Use `--dry-run`
to build tokenized examples without starting a Tinker training job.

## Evaluate both checkpoints

Once you have your two course comparison checkpoints, point `RUN` at their run
directory. Use these full evaluations for the course comparison. During early
wiring checks, use `--limit 5` and separate output filenames.

```bash
RUN=runs/pilot
SFT_CHECKPOINT=$(uv run python -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint_path"])' "$RUN/sft/checkpoint_info.json")
EXT_CHECKPOINT=$(uv run python -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint_path"])' "$RUN/distillation/checkpoint_info.json")

uv run --env-file .env python -m evaluation.eval_all --checkpoint_path "$SFT_CHECKPOINT" \
  --output_path "$RUN/sft_results.json"
uv run --env-file .env python -m evaluation.eval_all --checkpoint_path "$EXT_CHECKPOINT" \
  --output_path "$RUN/extension_results.json"

uv run --env-file .env python -m finetune.verify_eval --sft-results "$RUN/sft_results.json" \
  --extension-results "$RUN/extension_results.json" \
  --sft-run "$RUN/sft/checkpoint_info.json" \
  --extension-run "$RUN/distillation/checkpoint_info.json"
```

Keep both full evaluation JSONs and checkpoint paths in the code submission.
Choose one checkpoint for grading and copy its full JSON to `submission.json`.
Use the run metadata, data manifest, and teacher manifest to reproduce the run
and report the configuration. Track actual Tinker spend separately. The training
loop reuses patterns from `evaluation/train_and_publish.py` and Tinker Cookbook's
`conversation_to_datum`. Evaluation uses the supplied course scripts.
