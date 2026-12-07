# Multi-task SFT and offline math distillation

Run these commands from the worktree root after completing the [uv and API key setup](README.md#1-set-up-the-environment). The grading and submission requirements are in [PROJECT.md](PROJECT.md).

The commands below document the SFT, distillation and early GRPO experiments. To replay the submitted three-task GRPO model, follow the [final training and evaluation instructions](EXPERIMENTS.md#reproduce-the-final-run).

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
The root [submission.json](submission.json) contains the selected step-492 GRPO evaluation. Keep new pilot outputs in their run directory.
Use the run metadata, data manifest, and teacher manifest to reproduce the run
and report the configuration. Track actual Tinker spend separately. The training
loop reuses patterns from `evaluation/train_and_publish.py` and Tinker Cookbook's
`conversation_to_datum`. Evaluation uses the supplied course scripts.

## Math-only GRPO pilot

The pilot starts from `finish-math-27183` and uses its sampler as the fixed KL
reference. The script reconstructs the screened math training questions and 48
frozen math development questions from the archived reference targets. Their
final answers were verified when those targets were generated. Probe, training
and development IDs are disjoint. The reward uses the course scorer's answer
equivalence checks with a binary reward and no separate length penalty.

```sh
uv run --locked python -m experiments.math_grpo plan
uv run --locked --env-file .env python -m experiments.math_grpo probe \
  --output runs/math_grpo/probe
uv run --locked --env-file .env python -m experiments.math_grpo train \
  --output runs/math_grpo/student
```

`plan` is offline. `probe` samples 256 completions over 32 questions and reports
mixed-reward groups, correct answers, truncations and token counts, with a
ceiling of 1,048,576 sampled completion tokens. Examine `probe/summary.json` to
decide whether to train. The training stage uses a separate 96 questions and at
most 3,145,728 sampled completion tokens. Reference scoring and optimizer passes
add processing beyond the sampled completion counts. Each run logs per-batch
stats in `steps.jsonl`. Use a fresh output directory for each invocation.

The public sampler is enough for `probe` and `dev`. `train` also needs read
access to the corresponding `weights/finish-math-27183` checkpoint. Use a
Tinker project key that has that access, or set `TINKER_WEIGHTS_ACCESS_TOKEN`
in the ignored `.env` if the checkpoint owner supplies a token. If using a copy
with a new path, pass the matching `--state` and `--sampler` explicitly.
Experimental checkpoints are saved privately for 24 hours.

```sh
uv run --locked --env-file .env python -m experiments.math_grpo dev \
  --output runs/math_grpo/dev-parent
uv run --locked --env-file .env python -m experiments.math_grpo dev \
  --sampler "$(.venv/bin/python -c 'import json; print(json.load(open("runs/math_grpo/student/checkpoint_info.json"))["checkpoint_path"])')" \
  --output runs/math_grpo/dev-student
uv run --locked --env-file .env python -m experiments.evaluate_run runs/math_grpo/student
```

Compare the two math development summaries first. The full course evaluation
also checks IFEval and MBPP for regressions against the initial checkpoint.

To finish covering the eligible math pool, resume from the first pilot with its
optimizer state and keep the original checkpoint as the KL reference. This
samples only prompts absent from the pilot's training run, including prompts
previously used in the sampling-only probe. The 48 development questions remain
held out. Intermediate samplers and the final checkpoint expire after 24 hours.

```sh
uv run --locked python -m experiments.math_grpo plan \
  --continue-from runs/math_grpo/student
uv run --locked --env-file .env python -m experiments.math_grpo train \
  --continue-from runs/math_grpo/student --save-every 16 \
  --output runs/math_grpo/student-full
```

For the matched 249-question truncation-penalty arm, resume its 24-step pilot
and keep the same penalty. This takes the same remaining prompts in the same
order as the binary continuation. The update schedule skips batches with
constant rewards, so the total number of actual updates may differ. Step 62
is saved if reached before the final batch for a same-update comparison.

```sh
uv run --locked --env-file .env python -m experiments.math_grpo train \
  --continue-from runs/math_grpo/student-penalty --truncation-penalty 0.1 \
  --save-every 16 --save-at-step 62 --output runs/math_grpo/student-penalty-full
```

## Code-only GRPO pilot

Prepare the pinned OpenCodeInstruct training rows with the isolated macOS
runner. The preparation command checks every source reference against its
assertions, screens benchmark overlap, and splits code families before use.
The first 16 training rows are used for the sampling-only probe, the next 48
for updates, and the separate 32 development rows for evaluation.

```sh
uv run --locked --env-file .env python -m experiments.prepare_code_grpo \
  --output runs/code_grpo/data
uv run --locked --env-file .env python -m experiments.math_grpo probe \
  --sampler "$PARENT_SAMPLER" --code-data runs/code_grpo/data \
  --probe-count 16 --train-count 48 --output runs/code_grpo/probe
uv run --locked --env-file .env python -m experiments.math_grpo train \
  --sampler "$PARENT_SAMPLER" --state "$PARENT_STATE" \
  --code-data runs/code_grpo/data --probe-count 16 --train-count 48 \
  --output runs/code_grpo/student
```

Use the matching sampler and state paths from `student-penalty/checkpoint_info.json`
for the math penalty model. The prompt shows two sample assertions. The reward
is 1 when the extracted function passes every source assertion in the isolated
runner and 0 otherwise. Compare the same `--code-data` development set in `dev`
mode and use `experiments.evaluate_run` for the three course benchmarks.

For the matched partial-credit run, repeat `train` from the same parent and
add `--code-partial-weight 0.2`, with a separate output directory. Full-suite
passes still earn 1. For failures, rerun each source assertion with a fresh
function namespace inside the isolated runner and multiply the passing
fraction by 0.2. This can provide relative rewards among responses that all
fail the full suite. Development and public evaluation still require every
test to pass.

## Development-set selection in the single-task GRPO pilots

Add `--eval-every 8` to a GRPO training command to evaluate the frozen math or
Python development cohort at the start of the run, every eight updates, and
after the final update. Evaluation uses one greedy response per question and
the usual correctness scorer. Compare the number correct first, then prefer
fewer capped responses without an answer. A tie keeps the earlier checkpoint.

`best_checkpoint.json` points to the development winner's sampler and training
state. `dev_history.json` records each comparison. `checkpoint_info.json`
continues to point to the final model for resuming training, even when an
earlier model wins. The starting checkpoint is eligible. Newly saved Tinker
checkpoints use the existing 24-hour retention period. The development score
measures the run's target task. Evaluate the chosen sampler on all three course
benchmarks before treating it as a final submission candidate.
