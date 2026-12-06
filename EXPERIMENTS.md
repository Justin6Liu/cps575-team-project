# Performance experiment log

The [performance review](PERFORMANCE_REVIEW.md) diagnoses the 81.43% checkpoint. The [follow-up experiments](experiments/repair/README.md) test its three training proposals and record development results, source decisions and reproduction commands.

## Upload-ready checkpoint

Upload the [81.64% submission.json](submissions/private-81.64/submission.json) to Gradescope. Tinker confirmed that its sampler, `tinker://5f49db22-075f-5261-8578-c54f3907a6c5:train:0/sampler_weights/finish-math-27183`, is public with no expiry. The directory name dates from the private evaluation. The JSON matches the full evaluation committed in `5fbb45e`.

The [81.43% submission](submissions/private-81.43/submission.json) and the [81.37% submission](submission.json) also point to published, non-expiring samplers.

## Current GRPO results

Parent denotes `finish-math-27183`. Prompt counts refer to the full training cohort for each run. Steps show the publicly evaluated checkpoint and the last training step. The math pilot continuations report cumulative prompts and steps across both stages. Dev is the number correct at the evaluated step. Public scores are percentages, and the mean weights the three benchmarks equally.

| Run and public evaluation | Training start | Prompts | Evaluated / final step | Dev | IFEval | MATH-500 | MBPP | Mean |
|---|---|---:|---|---|---:|---:|---:|---:|
| [Published baseline](experiments/repair/math/results.json) | — | — | Baseline 0 | Math 36/48, code 20/32 | 83.25 | 85.00 | 76.65 | 81.64 |
| [Three-task mix, best trained](experiments/full_mix_results/best-trained.json) | Parent | 633 | IFEval best trained 152/158 | — | 85.07 | 84.20 | 77.43 | 82.24 |
| [Three-task mix, final](experiments/full_mix_results/final-ifeval.json) | Parent | 633 | Final 158/158 | — | 82.75 | — | — | — |
| [AllenAI parent rerun](experiments/constraint_grpo_results/parent-ifeval.json) | Parent | — | Baseline 0 | — | 83.25 | — | — | — |
| [AllenAI strict binary best](experiments/constraint_grpo_results/binary-best.json) | Parent | 192 | IFEval best 0/48 | — | 83.25 | 85.00 | 76.65 | 81.64 |
| [AllenAI strict binary final](experiments/constraint_grpo_results/binary-final-ifeval.json) | Parent | 192 | Final 48/48 | — | 82.20 | — | — | — |
| [AllenAI partial best](experiments/constraint_grpo_results/partial-best.json) | Parent | 192 | IFEval best 48/48 | — | 83.34 | 84.00 | 76.26 | 81.20 |
| [Natural instruction baseline, binary rerun](experiments/natural_instruction_results/binary-best_full_eval.json) · [partial rerun](experiments/natural_instruction_results/partial-best_full_eval.json) | Parent | 192 | Dev best 0/48 | 34/48 | 83.18 | 85.00 | 76.65 | 81.61 |
| [Natural instruction binary](experiments/natural_instruction_results/binary-final_full_eval.json) | Parent | 192 | Final 48/48 | 31/48 | 83.12 | 85.20 | 76.26 | 81.53 |
| [Natural instruction partial](experiments/natural_instruction_results/partial-final_full_eval.json) | Parent | 192 | Final 48/48 | 31/48 | 83.06 | 83.40 | 75.49 | 80.65 |
| [Word operations binary](experiments/instruction_grpo_results/instruction-binary.json) | Parent | 192 | Dev best 18/44 | 41/48 | 81.74 | 85.20 | 76.26 | 81.07 |
| [Word operations partial](experiments/instruction_grpo_results/instruction-partial.json) | Parent | 192 | Dev best 12/44 | 40/48 | 82.70 | 84.60 | 75.88 | 81.06 |
| [Math binary](experiments/grpo_matched_results/math-binary.json) | Parent | 249 | Dev best 48/62 | 42/48 | 83.49 | 84.40 | 76.26 | 81.39 |
| [Math truncation penalty](experiments/grpo_matched_results/math-penalty.json) | Parent | 249 | Dev best 36/62 | 42/48 | 79.22 | 85.60 | 75.88 | 80.23 |
| [Code binary](experiments/grpo_matched_results/code-binary.json) | Parent | 192 | Dev best 24/48 | 22/32 | 82.39 | 83.40 | 77.43 | 81.08 |
| [Code partial](experiments/grpo_matched_results/code-partial.json) | Parent | 192 | Dev best 20/48 | 22/32 | 81.34 | 84.00 | 76.65 | 80.67 |
| [Math + code binary](experiments/grpo_matched_results/mixed-binary.json) | Parent | 249 + 192 | Dev best 52/112 | Math 43/48, code 24/32 | 82.00 | 86.00 | 76.65 | 81.55 |
| [Math binary pilot](experiments/math_grpo_results/binary-96.json) | Parent | 96 | Fixed 24/24 | 39/48 | 82.07 | 84.00 | 77.43 | 81.17 |
| [Math binary continuation](experiments/math_grpo_results/binary-249.json) | Math binary pilot, step 24 | 249 | Fixed 62/62 | 38/48 | 81.51 | 84.20 | 77.04 | 80.92 |
| [Math penalty pilot](experiments/math_grpo_results/gated-cap-96.json) | Parent | 96 | Fixed 24/24 | 41/48 | 82.41 | 86.00 | 75.88 | 81.43 |
| [Math penalty continuation](experiments/math_grpo_results/gated-cap-249.json) | Math penalty pilot, step 24 | 249 | Fixed 62/62 | 40/48 | 80.45 | 85.60 | 76.26 | 80.77 |
| [Code binary pilot](experiments/code_grpo_results/code-48.json) | Math penalty pilot, step 24 | 48 | Fixed 12/12 | 22/32 | 81.34 | 84.00 | 76.26 | 80.54 |
| [Code partial pilot](experiments/code_grpo_results/partial-48.json) | Math penalty pilot, step 24 | 48 | Fixed 12/12 | 25/32 | 81.58 | 85.00 | 75.10 | 80.56 |

Add each completed GRPO evaluation to this table and commit its result artifact. Include the starting checkpoint, source and reward, training prompt count, checkpoint selection rule, evaluated and final steps, and public scores.

The mixed run gained five MATH-500 solves (425 to 430) and held MBPP at 197/257. IFEval fell from 83.25% to 82.00%, leaving the mean 0.08 percentage points below the parent using unrounded scores. Code-only binary training gained two MBPP solves. Each arm used one seed.

### Instruction-only GRPO

Both arms trained on the same 192 word-operation prompts derived from No Robots passages and reached 44 optimizer updates. Public scores use the strict development winner from each arm.

Both started at 34/48 on instruction development. Binary finished at 34/48 and partial finished at 37/48.

Binary won the prespecified development comparison by one prompt. Both public IFEval scores fell below the parent's 83.25%. Both three-task arms logged two updates before Tinker closed their clients at the free checkpoint storage limit. The three-domain-selected two-task control had not started at that point.

### Natural instruction comparison

The paired runs use 192 original No Robots requests, 24 each from open QA, closed QA, extraction, classification, brainstorming, summarization, rewriting and generation. Each request retains its human reference. Eleven training prompts reproduce a matched AllenAI verified version with fully recognized format constraints. For the other 181 prompts, the preparation script appends checkable requirements to the original request. There are 64 requests at each depth from one to three. Category and depth balancing are experimental choices. The 32 separate probe questions have 256 saved student responses. Both arms use the same frozen 48 development requests and select every two optimizer updates.

The paired runs use deterministic format rewards. Passing all listed checks earns 1. Otherwise binary earns 0 and partial earns 0.2 times the fraction passed. The lowercase checker measures letter case; it does not independently identify the language. On the same 256 sampled responses, 199 passed all checks and 46 received partial credit. Both rewards had within-question variation on 15/32 questions. Partial credit distinguished different failures on two of these questions. A review of two format-passing responses per category found a quote-extraction answer that repeated the template without extracting any quotes, and a breaking-news rewrite that introduced unrelated events. These scores measure the added constraints. Each arm uses the original 48 development requests to select its sampler before the public evaluation. [Probe results](experiments/natural_instruction_results/rule-probe.json) · [Paired runner](experiments/run_natural_instruction.py)

Both arms started from `finish-math-27183`, sampled eight answers per prompt, and completed 48 updates. Development selection retained step 0 in both runs. The two step-0 public evaluations loaded the same sampler. The step-48 evaluations loaded the binary and partial training outputs separately.

Relative to the step-0 rerun, final IFEval moved by −0.05 points for binary and −0.11 for partial, computed before rounding. Of the 192 training prompts, 67 binary groups and 68 partial groups had variation in rollout reward. Among checkpoints after step 0, binary reached at most 33/48 on development and partial reached 32/48. Public scores are available at steps 0 and 48 only. [Binary dev history](experiments/natural_instruction_results/binary-dev_history.json) · [Partial dev history](experiments/natural_instruction_results/partial-dev_history.json)

### Short Python training candidates

Across 10,000 KodCode-Light-RL-10K train rows, 2,464 prompts were at most 250 characters long. Among these, 1,160 had explicit Magpie-prefill provenance and 962 had a single top-level function and at least four distinct assertions in supported tests. The screen checked benchmark prompt overlap, MBPP function names, assertion structures and prompt shingles, previous code train/dev families, and reference execution in the isolated runner. It retained 419 candidates with median prompt length 147 characters. The matched KodCode GRPO runs use all 419 rows in the same seeded order, two visible assertions per prompt and the frozen 32-question OpenCodeInstruct development set. Both start from finish-math-27183. The partial arm awards 0.2 times the passing fraction for incomplete solutions. Selection runs every two updates. [Run commands](experiments/run_kodcode_grpo.py) Similar algorithms can occur under different names or wording. [Candidate pool](experiments/kodcode_short/pool.jsonl.gz) · [Screening manifest](experiments/kodcode_short/manifest.json)

The KodCode binary log records its step-0 OpenCodeInstruct development score of 20/32. The 419-prompt pool is prepared. No updated KodCode checkpoint has a recorded public evaluation. On December 5 the AllenAI instruction comparison froze 192 PersonaHub-sourced train prompts spanning 25 rule families (108 single, 64 double, 20 triple). Both launches stopped before sampling when Tinker returned `Path not found` for the shared parent training state. Both arms subsequently loaded the copied parent successfully using sampler run `224d0f1f-0c12-55db-b8c1-7c7a32ea08b5` and training-state run `49b1f835-f01a-5c06-b505-6e6710180fcf`. Public IFEval selection includes step zero, eight-update intervals and the final sampler. The approved experiment budget increased from $10 to $15 after observing the first batches. Each arm has a $6.10 training allowance across both segments at uncached prices. Continuation restores the optimizer, skips prompts already sampled, and keeps the original KL reference and eight-update evaluation grid. [Frozen manifest](experiments/constraint_grpo_results/manifest.json) · [Reward and preparation](experiments/constraint_grpo.py)


### Instruction-following diagnosis and next comparison

On the same 541 IFEval prompts, the mixed checkpoint lost 25 strict passes and gained 15. Single-instruction prompts accounted for nine of the ten net losses (274 to 265 of 305). Multi-instruction prompts moved from 157 to 156 of 236. Loose prompt passes also fell, from 441 to 433. These paired counts locate the regression without identifying which instruction types caused it. [Parent evaluation](experiments/repair/math/results.json) · [Mixed evaluation](experiments/grpo_matched_results/mixed-binary.json)

First score the parent and available mixed checkpoints on the frozen 48-prompt instruction development set. At the next run, record all three development scores at each checkpoint and select by the equally weighted mean of task accuracies. The current mixed selector only observes math and code. The prior instruction-repair run improved on this small development set but regressed on IFEval, so also report held-out results by instruction family and confirm the selected model on all three course benchmarks. [Earlier instruction repair](experiments/repair/README.md)

If selection alone leaves a regression, compare matched runs with and without a small supervised replay loss on verified training-source instruction responses. Keep the math/code prompts, order, rollout budget, optimizer updates and selection rule fixed. Include varied single-constraint requests in replay and keep development requests and public IFEval prompts out of training. This is a proposed comparison.

### Full three-task GRPO configuration

One seeded shuffle combines the 192 AllenAI constraint prompts, 249 competition math prompts and 192 OpenCodeInstruct prompts from the single-task runs. Each prompt appears once. Instruction uses the partial strict/loose reward, math uses answer equivalence with the gated 0.1 truncation penalty, and code uses the all-tests-pass reward. The run starts from the copied `finish-math-27183` training state, with its paired sampler as the fixed KL reference. Batches contain up to eight prompts with eight rollouts each and two updates per informative batch. The $25 allocation covers training and public evaluation. Selection compares full IFEval every eight updates and at the final step, reuses the parent's 83.25% score, and evaluates the strongest trained candidate on MATH-500 and MBPP. [Runner](experiments/run_full_mix.py)

### Matched GRPO configuration

All five arms start independently from `finish-math-27183` (81.64% public mean).
The math arms use the historical 96 + 153 prompt order in one run. The code
pool adds 128 verified OpenCodeInstruct tasks to the pilot's 64, shuffles all
192 with seed 27185, and preserves the original 32 development rows. Both code
arms scored 20/32 at step zero. The mixed arm globally shuffles 249 math and
192 code prompts with the same seed.

| Run | Reward | Development selection |
|---|---|---|
| math-binary | Correct answer | Math, 48 problems |
| math-penalty | Correct answer plus gated 0.1 truncation penalty | Math, 48 problems |
| code-binary | Pass all tests | Python, 32 problems |
| code-partial | Pass all tests or 0.2 times the passing fraction | Python, 32 problems |
| mixed-binary | Binary reward for each task | Equal-weight mean of math and Python accuracy |

Each batch samples eight responses per question for up to eight questions,
with two updates per informative batch. Selection includes step zero and
every second update. Ties favor fewer capped responses without an answer,
then the earlier step. Each run records the selected weights in
`best_checkpoint.json`, the latest weights in `checkpoint_info.json`, and the
selected model's three public scores in `best_full_eval.json` under
`runs/grpo_matched/<run>/`. Runs have different update budgets across tasks.

[Training and evaluation commands](experiments/run_matched_grpo.sh) ·
[Expanded pool manifest](experiments/grpo_matched_results/data-manifest.json)

[Development histories and selected weights](experiments/grpo_matched_results/development.json) · [Earlier math pilots](experiments/math_grpo_results) · [Earlier code pilots](experiments/code_grpo_results)

### Earlier GRPO pilots at fixed steps

The math pilots started from `finish-math-27183`. For each reward, the 249-prompt result continues its 96-prompt run with 153 additional prompts. The code pilots started from the math penalty checkpoint at step 24 (81.43% mean). Each code arm trained on 48 of the 64 prepared OpenCodeInstruct prompts. Steps in the table are cumulative within each math run and counted from the code start for each code arm.

## Earlier supervised, distillation and reward experiments

The mean gives each benchmark equal weight. All scores are percentages. Each linked JSON contains the evaluated sampler path, full settings and per-sample scores.

| Checkpoint | IFEval | MATH-500 | MBPP | Mean |
|---|---:|---:|---:|---:|
| [Pilot SFT](results/sft_results.json) | 72.05 | 61.00 | 74.71 | 69.25 |
| [Submitted pilot](results/extension_results.json) | 78.52 | 78.00 | 74.71 | 77.08 |
| [Scaled SFT](experiments/scale1/sft_results.json) | 79.78 | 69.20 | 74.32 | 74.43 |
| [35B math distillation](experiments/scale1/extension_results.json) | 79.76 | 81.20 | 75.49 | 78.82 |
| [Competition-math SFT](experiments/scale2/results.json) | 79.41 | 58.20 | 74.71 | 70.77 |
| [397B multitask after competition SFT](experiments/large_teacher/from_scale2_results.json) | 78.70 | 63.20 | 74.71 | 72.20 |
| [397B multitask from 35B distillation](experiments/large_teacher/direct_results.json) | 77.37 | 61.60 | 74.71 | 71.23 |
| [397B worked math, 41 updates](experiments/math_teacher/results.json) | 81.79 | 84.00 | 75.49 | 80.42 |
| [397B worked math, 12 updates](experiments/math_teacher/short_results.json) | 80.11 | 85.80 | 78.21 | 81.37 |
| [397B on-policy feedback](experiments/on_policy/results.json) | 76.13 | 84.60 | 77.43 | 79.39 |
| [Concise math](experiments/concise/results.json) | 82.98 | 84.00 | 74.32 | 80.43 |
| [Verified plans](experiments/plans/results.json) | 78.94 | 84.00 | 76.65 | 79.86 |
| [Verified plans, equal task loss](experiments/plans/balanced_results.json) | 79.78 | 79.00 | 75.49 | 78.09 |
| [Concise math from 12-update parent](experiments/concise/short_parent_results.json) | 81.77 | 82.60 | 75.49 | 79.95 |
| [Joint short continuation](experiments/joint/results.json) | 73.51 | 82.60 | 76.26 | 77.46 |
| [397B worked math, 20 updates](experiments/math_teacher/twenty_results.json) | 78.98 | 81.20 | 75.49 | 78.55 |
| [Group-centered outcome rewards](experiments/reward/results.json) | 80.53 | 82.60 | 75.88 | 79.67 |
| [Verified student completions](experiments/rejection/results.json) | 82.64 | 85.40 | 76.26 | 81.43 |
| [Reference-guided 397B teacher](experiments/reference/results.json) | 79.07 | 83.60 | 77.04 | 79.90 |
| [Verified preference pairs](experiments/preference/results.json) | 79.99 | 83.20 | 77.04 | 80.08 |
| [Larger verified mixture](experiments/verified_mix/results.json) | 80.69 | 84.00 | 74.71 | 79.80 |
| [Teacher recovery on capped math](experiments/repair/math/results.json) | 83.25 | 85.00 | 76.65 | 81.64 |
| [Human answers with composed constraints](experiments/repair/instruction/results.json) | 80.49 | 85.00 | 76.65 | 80.72 |

## December 3, 2026

The target is a mean above 82% across the full public IFEval, MATH-500 and MBPP scores. The screenshot confirms the pilot submission passed. The three raw scores were 78.52%, 78.00% and 74.71%, giving a mean of 77.08%. The course also evaluates a hidden set. The public mean measures progress on the released tasks.

### Scale the multitask run

The previous pilot used 100 SFT examples. This experiment increases both coverage and the proportion of Python examples. It starts from the required Qwen/Qwen3.5-9B-Base because the current account received HTTP 404 when looking up the pilot training run. The pilot sampler path and full scores are preserved in results/extension_results.json. The environment starts at Git commit 98a633a.

Prepare data from the worktree root. The script records source revisions, training split counts, overlap-screen statistics and hashes in runs/scale1/data/manifest.json. The 180 reserved math prompts are separate from the SFT set.

```sh
uv run --locked python -u -m finetune.prepare_data --output-dir runs/scale1/data \
  --instruction 600 --math 350 --code 550 --reserve 180 --seed 575 --shuffle-buffer 64
```

The plan is one SFT epoch, followed by a separately evaluated continuation on verified math teacher responses and instruction/code replay. Both stages use the course renderer. The data-preparation commands use public Hugging Face data. Training and sampling use the team's Tinker key. The course's rough cost estimates are $12 per 25,000 SFT examples and $0.60 per full evaluation. Actual charges depend on token counts.

The data manifest is tracked at [experiments/scale1/data_manifest.json](experiments/scale1/data_manifest.json). Add `--revisions-from experiments/scale1/data_manifest.json` to reproduce the source snapshots. All 600 instruction examples came from Tülu's PersonaHub instruction-following subset. Three instruction examples exceeded 2,048 tokens. The trainer retained 597 instruction, 350 math and 550 Python examples, with 186,030, 46,955 and 107,595 supervised tokens respectively.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/scale1/data --output-dir runs/scale1/sft --name scale1-sft \
  --batch-size 16 --learning-rate 0.00008 --seed 575
uv run --locked --env-file .env python -u -m finetune.generate_teacher \
  --data-dir runs/scale1/data --output-dir runs/scale1/teacher \
  --teacher-model Qwen/Qwen3.6-35B-A3B --max-tokens 3072 --limit 180 --concurrency 24
```

The SFT batch size gives 94 updates at rank 32. Teacher sampling can run while SFT trains because it only needs the reserved pool. For evaluation on this Mac, the course's MBPP scorer invokes a standard-library Python subprocess. Prepend `experiments/macos-bin` to that subprocess's PATH to restrict file and network access and clear inherited credentials. This keeps prompts, decoding settings, test cases and scoring in the course evaluator.

### Evaluator preflight

A one-sample run of the public pilot reproduced the math and Python checks. IFEval failed before generation because Inspect called Dataset.to_list(), which returned 834 serialized strings for the constraint dictionaries. Row iteration over the same pinned Google dataset decoded all 834 dictionaries across 541 prompts. The IFEval loader now passes those rows to the upstream record conversion function, generator, instruction scorer and metric. A two-prompt retry reproduced all four per-prompt scoring fields of the pilot for IDs 1000 and 1001. The full runs also check the complete ID sets against the pilot and reject Inspect sample errors.

To run the full grader with these checks, use the following command with the relevant training directory. It writes full_eval.json only after all checks pass.

```sh
uv run --locked --env-file .env python -m experiments.evaluate_run runs/scale1/sft
```

The teacher returned 180 responses. Verification accepted 167 (92.8%), rejected seven token-limit truncations, five incorrect final answers and one unparseable final answer. The verifier checks the final number and the presence of worked steps. It does not establish that every intermediate step is valid. The exact accepted targets and their hash are in [experiments/scale1/teacher](experiments/scale1/teacher). Use this directory with --teacher-dir to replay training with the same targets.

Teacher generation used 18,230 prefill tokens and 243,071 sampled tokens, approximately $0.33 at the posted uncached rate. These figures exclude storage and project-wide charges. [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

The continuation uses a fresh optimizer, learning rate 3e-5, batch size 12 and 40% replay. With 167 verified targets, replay draws 56 previously trained instruction examples and 56 Python examples. The lower learning rate and replay are intended to preserve both skills during the additional math updates.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/scale1/data --output-dir runs/scale1/distill --name scale1-distill \
  --resume-from runs/scale1/sft/checkpoint_info.json --teacher-dir experiments/scale1/teacher \
  --batch-size 12 --learning-rate 0.00003 --replay-ratio 0.4 --seed 575
uv run --locked --env-file .env python -m experiments.evaluate_run runs/scale1/distill
```

### Fresh continuation mixture

The larger SFT baseline finished at 79.78% IFEval, 69.20% MATH-500 and 74.32% MBPP (mean 74.43%). Its 94 updates processed 504,482 input tokens, approximately $0.74 in training. This baseline remains available for the matched distillation comparison.

To test whether harder worked solutions and explicit function signatures help, prepare a second mixture. The source for competition math is DigitalLearningGmbH/MATH-lighteval, revision 0530c78699ea5e8eb5530600900e1f328b48acad, train split only. Select 128 examples from each of seven subjects. Exclude Asymptote diagrams and require a boxed reference answer, then append that answer on its own line. Screen against the released benchmarks and the full competition-math test split, including a five-token overlap test that normalizes numeric constants. Screening rejected four exact or embedded and 108 near matches. All training solutions come from the training split.

The Python subset requires a syntactically valid solution with one public function and standard-library imports. Half of its prompts include the reference function's signature. The new pool also contributes 600 instruction examples. The input limit removed two instruction records, leaving 2,094 examples. Source revisions, hashes and subject counts are recorded in [the scale2 manifests](experiments/scale2).

```sh
uv run --locked python -m finetune.prepare_data --output-dir runs/scale2/pool \
  --instruction 1300 --math 40 --code 1400 --reserve 1 --seed 951 --shuffle-buffer 512 \
  --revisions-from experiments/scale1/data_manifest.json
uv run --locked python -m experiments.prepare_continuation --pool runs/scale2/pool \
  --previous runs/scale1/data --output-dir runs/scale2/data
```

The 40 GSM8K examples and one reserved prompt are incidental to the generic pool preparation. The final continuation mixture uses only the new competition-math examples for math.

Both scale1 evaluations completed with matching IDs and zero sample errors. The distillation model scored 79.76% IFEval, 81.20% MATH-500 and 75.49% MBPP, averaging 78.82%. The 12.00-point math gain is relative to the matched scale1 SFT baseline. The full JSONs are [SFT](experiments/scale1/sft_results.json) and [distillation](experiments/scale1/extension_results.json). The distilled mean improved 1.74 points over the earlier submitted pilot and fell short of 82%. We therefore started the fresh continuation from its weights.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/scale2/data --output-dir runs/scale2/continuation --name scale2-multitask \
  --warm-start runs/scale1/distill/checkpoint_info.json --learning-rate 0.00004 \
  --batch-size 16 --seed 951
uv run --locked --env-file .env python -m experiments.evaluate_run runs/scale2/continuation
```

Scale1 compute is approximately $2.16, including $0.74 SFT training, $0.33 teacher generation, $0.11 distillation training and $0.98 across the two full evaluations. These estimates use measured token counts and uncached prefill rates, exclude storage, and round the three-sample preflight and two-prompt retry to less than one cent. [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

### Distill three skills from a 397B teacher

The earlier 35B teacher supplied only GSM8K targets. This experiment uses Qwen/Qwen3.5-397B-A17B as a teacher across all three tasks. It retains the required 9B base for the student. The teacher runs on Tinker with the qwen3_5_disable_thinking renderer and temperature zero. The student always uses role_colon. The per-response caps are 900 tokens for instructions, 1,200 for Python, and 2,048 for math.

| Skill | Training prompts shown to teacher | Acceptance check |
|---|---:|---|
| Instruction following | 256 single-turn Brainstorm or Open QA prompts from the No Robots training split with one of eight added output formats | Check the requested structure, casing, word range or other explicit constraints. This checks formatting only. |
| Python | 256 new OpenCodeInstruct training prompts with two visible example assertions each | Run the teacher function against all supplied training-source assertions in the isolated Python interpreter. At least two additional assertions are withheld from the teacher. |
| Math | 192 previously screened competition training prompts from scale2 | Require a worked response and an ANSWER line that matches the reference exactly or via math_verify. |

The accompanying supervised mixture contains 1,024 examples from AllenAI's verified instruction training set, 640 additional test-conditioned Python examples with a provider score of 1, and 256 original competition training solutions. The instruction examples come from PersonaHub, PersonaMath or No Robots source IDs. All new prompts undergo benchmark-overlap screening. The pinned source revisions and hashes are in [the pool manifest](experiments/large_teacher/pool_manifest.json). [AllenAI verified instruction data](https://huggingface.co/datasets/allenai/IF_sft_data_verified)

```sh
uv run --locked python -m experiments.prepare_big_teacher \
  --scale1 runs/scale1/data --scale2 runs/scale2/data --output runs/large_teacher/pool
uv run --locked --env-file .env python -m experiments.distill_multitask \
  --pool runs/large_teacher/pool --output runs/large_teacher/data --limit 48 --concurrency 24
uv run --locked --env-file .env python -m experiments.distill_multitask \
  --pool runs/large_teacher/pool --output runs/large_teacher/data --concurrency 48
```

The 48-prompt pilot accepted 47 targets, including 20 Python functions that passed the withheld checks, 16 constrained responses and 11 math solutions. The larger job reuses the cached pilot responses. Inspect attempts.jsonl in the output directory for individual prompts' IDs, teacher responses, acceptance outcomes and usage. Rechecking the training code on a Mac uses the same isolated runner as MBPP.

The full teacher job accepted 652 of 704 responses, with 251/256 instruction, 240/256 Python and 161/192 math. It used 104,270 input and 256,303 output tokens, approximately $2.09 at uncached rates. The accepted synthetic targets are archived separately from the public source data. After preparing the pool, these commands reproduce the exact student corpus without a teacher call. The corpus SHA-256 is cd522783d3bbdccbce70155db338b584cfc9ce0854ea9b6c717ff86f34cdafcb. [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

```sh
mkdir -p runs/large_teacher/replay
gzip -dc experiments/large_teacher/teacher_targets.jsonl.gz > runs/large_teacher/replay/sft.jsonl
cat runs/large_teacher/pool/support.jsonl >> runs/large_teacher/replay/sft.jsonl
cp experiments/large_teacher/data_manifest.json runs/large_teacher/replay/manifest.json
```

To reproduce the run, use runs/large_teacher/data from generation or replace it with runs/large_teacher/replay in the command below. Student training validates the file hash before tokenization. The checkpoint starts from scale2 with a fresh optimizer.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/large_teacher/data --output-dir runs/large_teacher/student \
  --name distilled-397b-multitask --warm-start runs/scale2/continuation/checkpoint_info.json \
  --learning-rate 0.00005 --batch-size 24 --seed 1303
uv run --locked --env-file .env python -m experiments.evaluate_run runs/large_teacher/student
```

After the 2,048-token input limit, the student retained 1,232 instruction examples, 880 Python examples and 416 math examples. The filter dropped 43 long instruction responses and one long math response. The retained data supplied 586,767 instruction, 147,946 Python and 180,823 math assistant tokens, over 106 optimizer updates.

The scale2 checkpoint scored 79.41% IFEval, 58.20% MATH-500 and 74.71% MBPP, averaging 70.77%. Its full results are [here](experiments/scale2/results.json). In the 500 math samples, the number of wrong extracted answers rose from 82 (scale1 distill) to 180. Missing answer lines rose from 12 to 29, and median generated length fell from 402 to 139.5 tokens. This comparison documents the regression. Several training choices changed together, so it does not identify a single cause.

We also start the same 397B-target training from the stronger scale1 distilled weights. This isolates the effect of choosing between these two parent checkpoints for the same student training recipe. The two runs share data, target hashes, replay, data order, fresh optimizer, learning rate, rank and batch size.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/large_teacher/data --output-dir runs/large_teacher/direct \
  --name direct-397b-multitask --warm-start runs/scale1/distill/checkpoint_info.json \
  --learning-rate 0.00005 --batch-size 24 --seed 1303
uv run --locked --env-file .env python -m experiments.evaluate_run runs/large_teacher/direct
```

Only the final selected sampler is authorized for publication. A read-only Tinker lookup confirmed the new scale1 SFT and distillation comparison samplers are private and have no expiry. The course asks for published supporting checkpoints for the separate CPS 575 comparison submission. Their owners can decide on that separately.

### Prepare a math-focused 397B-teacher continuation

The scale2 math regression justified preparing a short alternative stage. Reserve 320 screened competition training problems outside the first 192 teacher prompts and 160 GSM8K training problems outside the original scale1 SFT and reserved pools. The teacher receives an additional request for a checkable worked solution. The student sees the underlying problem and answer-format instruction. Use 112 verified instruction and 112 verified Python targets from the three-task teacher as replay. All 480 new answers go through the same final-answer verification, with a 2,048-token cap. The dataset hashes are in [the pool manifest](experiments/math_teacher/pool_manifest.json).

```sh
uv run --locked python -m experiments.prepare_math_teacher \
  --scale1 runs/scale1/data --scale2 runs/scale2/data --previous-teacher runs/large_teacher/pool \
  --teacher-data runs/large_teacher/data --output runs/math_teacher/pool
uv run --locked --env-file .env python -m experiments.distill_multitask \
  --pool runs/math_teacher/pool --output runs/math_teacher/data --concurrency 48
```

The math-focused teacher returned 421 accepted solutions out of 480. Reconstruct the exact data without another teacher call by decompressing experiments/math_teacher/new_teacher_targets.jsonl.gz, appending runs/math_teacher/pool/support.jsonl, and copying experiments/math_teacher/data_manifest.json as manifest.json in the same directory. This sequence was checked against the training file's SHA-256.

Of the 59 rejected recovery answers, 55 hit the generation cap and four failed answer verification. The accepted responses had a median of 733 output tokens. Generation consumed 56,698 prefill tokens and 459,835 sampled tokens, about $3.54 before storage. Tokenization retained 420 math examples and all 224 instruction/Python replay examples, including 342,213 supervised math tokens. [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

The first three-task 397B student, starting from scale2, scored 78.70% IFEval, 63.20% MATH-500 and 74.71% MBPP (mean 72.20%). The [full result](experiments/large_teacher/from_scale2_results.json) recovered five points of math relative to its immediate parent. It stayed below the previous 78.82% best mean. This is why we kept a separate experiment starting directly from the stronger weights.

The math-focused stage starts from the direct 397B student. This parent preserves the branch that bypassed the short competition-solution stage. The training and evaluation commands were:

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/math_teacher/data --output-dir runs/math_teacher/student --name math-recovery-397b \
  --warm-start runs/large_teacher/direct/checkpoint_info.json --learning-rate 0.00004 \
  --batch-size 16 --seed 2077
uv run --locked --env-file .env python -m experiments.evaluate_run runs/math_teacher/student
```

### On-policy 397B teacher feedback

Start a separate branch directly from the 78.82% scale1 distilled model. Following the Tinker Cookbook on-policy distillation objective, sample the student's own answers to eight training prompts per task per update at temperature 1. The teacher then scores the same output tokens using its native chat prompt. We verified that the 9B and 397B tokenizers assign identical IDs to all 248,077 vocabulary entries, and tested alignment on a 24-token training response before training. The first content token and student-specific end delimiter receive no feedback because the two chat templates have different boundaries.

The advantage for each remaining generated token is the teacher log-probability minus the sampled student's log-probability, clipped to the range from -5 to 5. Use Tinker's importance_sampling loss with a fresh student snapshot each step. This gives the student feedback on alternatives it actually produces. The prompts come from the screened large-teacher training mixture. Per-step token counts and the mean sampled log-probability gap are saved in steps.jsonl.

```sh
uv run --locked --env-file .env python -u -m experiments.on_policy_teacher \
  --parent runs/scale1/distill --data runs/large_teacher/data --output runs/on_policy/student \
  --name opd-397b --steps 20 --per-task 8 --learning-rate 0.00006 --seed 1304
uv run --locked --env-file .env python -m experiments.evaluate_run runs/on_policy/student
```

Under the identical 397B-target recipe, the direct student scored 77.37% IFEval, 61.60% MATH-500 and 74.71% MBPP (mean 71.23%). Its [result JSON](experiments/large_teacher/direct_results.json) confirms that bypassing the competition-SFT parent did not rescue this mixture. Its mean was 0.97 points below the student trained from scale2. Although several code scores rounded to 74.71%, the direct student flipped 20 MBPP outcomes compared with scale1 distillation.

A separate short adaptation tests 12 updates on the verified math mixture directly from scale1 distillation, with the same data seed and batch size as the longer recovery stage. It also uses a lower learning rate. This is a small alternative training recipe, not a controlled estimate of the effect of training length alone.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/math_teacher/data --output-dir runs/math_teacher/short --name short-397b-math \
  --warm-start runs/scale1/distill/checkpoint_info.json --max-steps 12 \
  --learning-rate 0.00003 --batch-size 16 --seed 2077
uv run --locked --env-file .env python -m experiments.evaluate_run runs/math_teacher/short
```

The full math-focused student became the best checkpoint at this point. It scored 81.79% IFEval, 84.00% MATH-500 (420/500) and 75.49% MBPP (194/257), averaging 80.42%. Among 80 math misses, 60 reached all 4,096 generated tokens without a scored answer line. The other 20 produced incorrect final answers. Median generation length was 953 tokens. [Full math-recovery results](experiments/math_teacher/results.json)

### Teach shorter mathematics and plans for code and formatting

Two follow-up data recipes address different measured limitations. Each uses fresh 397B teacher outputs. The course renderer, generation limits, and benchmark scoring remain fixed across all runs.

- **Concise math.** Select 288 training problems and their answer-verified worked references from the math-focused pool. Show the reference only to the teacher and request a complete solution of at most 140 words. Check both the output length and answer equivalence. Retain 32 longer math solutions, 64 instruction responses and 64 Python functions as replay.
- **Plan then answer.** Use 480 new training-source Python tasks and 256 new No Robots training prompts with independently checkable formatting constraints. Exclude exact and embedded benchmark prompts and code tasks sharing two benchmark assertions. Every third coding prompt includes an unrelated verified training example. Ask the teacher to provide an explicit public plan of up to 65 words followed by its answer. Keep the plan only when the final answer passes the source tests or format checks. Store the plan inside the course-supported think tags so that the final answer is graded separately. Add 256 verified math solutions as replay. The training exemplar, teacher prompts, and held-back asserts all come from training data.

```sh
uv run --locked python -m experiments.prepare_concise_math \
  --pool runs/math_teacher/pool --data runs/math_teacher/data --output runs/concise/pool
uv run --locked --env-file .env python -m experiments.distill_multitask \
  --pool runs/concise/pool --output runs/concise/data --concurrency 48
uv run --locked python -m experiments.prepare_plans --pool runs/large_teacher/pool \
  --teacher runs/large_teacher/data --math runs/math_teacher/data --scale1 runs/scale1/data \
  --scale2 runs/scale2/data --output runs/plans/pool
uv run --locked --env-file .env python -m experiments.distill_multitask \
  --pool runs/plans/pool --output runs/plans/data --limit 48 --concurrency 24
uv run --locked --env-file .env python -m experiments.distill_multitask \
  --pool runs/plans/pool --output runs/plans/data --concurrency 48
```

The 397B teacher produced 259 verified, length-limited math solutions (about $0.91), and 337 verified Python plus 170 verified instruction plans (about $1.52). For each variant, the exact new teacher rows are archived as new_teacher_targets.jsonl.gz alongside data_manifest.json under experiments/concise or experiments/plans. Append the corresponding regenerated pool/support.jsonl to the decompressed file to reconstruct sft.jsonl. Both file hashes were verified. The compact math and plan experiments start separately from the 80.42% recovery checkpoint.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/concise/data --output-dir runs/concise/student --name concise-math-397b \
  --warm-start runs/math_teacher/student/checkpoint_info.json --learning-rate 0.00002 \
  --batch-size 16 --seed 840
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/plans/data --output-dir runs/plans/student --name plan-then-answer-397b \
  --warm-start runs/math_teacher/student/checkpoint_info.json --learning-rate 0.00003 \
  --batch-size 16 --seed 4147
```

### Balance the loss across the three skills

The 762 retained plan-training examples supplied 209,355 math target tokens, 63,288 code target tokens and 29,292 instruction target tokens. In the ordinary cross-entropy objective each supervised token receives weight one. A matched ablation rescales the weights for each task so the three totals match over the epoch, preserving total supervision weight. The measured multipliers are 0.481 for math, 1.590 for code and 3.436 for instructions. All other settings, examples and the parent checkpoint match the unweighted plan student.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/plans/data --output-dir runs/plans/balanced --name balanced-plan-397b \
  --warm-start runs/math_teacher/student/checkpoint_info.json --balance-task-loss \
  --seed 4147 --batch-size 16 --learning-rate 0.00003
uv run --locked --env-file .env python -m experiments.evaluate_run runs/plans/balanced
```

The short adaptation scored 80.11% IFEval, 85.80% MATH-500 (429/500) and 78.21% MBPP (201/257). Its full mean of 81.37% was 0.63 points short of the requested threshold. It had 42 truncated math misses and 29 incorrect extracted answers, with median generation length 585.5 tokens. [Full short-run results](experiments/math_teacher/short_results.json)

### Small updates from the 81.37% checkpoint

Use two separate, small continuations from the strongest fully evaluated checkpoint so far. One takes 10 updates on the existing compact math corpus. The other combines the compact math, original replay and verified plan targets, deduplicates IDs, and takes 18 updates with equal task loss. Both keep a fresh optimizer. [Joint data manifest](experiments/joint/data_manifest.json)

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/concise/data --output-dir runs/concise/short-parent --name compact-397b-short-parent \
  --warm-start runs/math_teacher/short/checkpoint_info.json --max-steps 10 --learning-rate 0.000015 \
  --batch-size 16 --seed 841
uv run --locked python -m experiments.prepare_joint --concise runs/concise/data \
  --plans runs/plans/data --output runs/joint/data
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/joint/data --output-dir runs/joint/student --name joint-short-397b \
  --warm-start runs/math_teacher/short/checkpoint_info.json --balance-task-loss --max-steps 18 \
  --learning-rate 0.00002 --batch-size 16 --seed 3091
```

### Verified student answers and training duration

The 397B on-policy run finished all 20 updates from scale1 distillation. The full result is listed in the table above. Teacher imitation and shorter answers alone still left a gap, so two additional branches start from the 81.37% student and use direct outcome checks on training data.

- **Outcome rewards.** The algorithm follows the group-centered objective in Tinker Cookbook's recipes/rl_loop.py. For each of 12 batches, draw six screened questions per task and sample four student answers per question. Reward a complete answer only if the original math reference matches, the code passes the training-source assertions, or the response meets the added instruction constraints. Center rewards within each prompt group. Scale each rollout's total advantage equally across its generated tokens. Use a 1,536-token training cap for math and 768 for the other two tasks. All graded evaluations use the original course caps.
- **Rejection sampling.** Draw 224 math, 224 Python and 160 instruction training prompts, excluding the parent run's trained example IDs. Sample three answers from the student at temperature 0.85 and retain the shortest that passes the independent verifier. Save per-prompt selection counts and exact target text.
- **Sampling correction.** The first grouped calls passed a fixed seed to a single multi-sample request. They produced identical completions within each group. A separate three-sample training-prompt check gave one unique completion with a fixed seed and three with the seed unset. We stopped both initial pilots. The reward pilot had made zero optimizer updates. The corrected code submits a separate reproducible seed per draw and writes to new directories.

```sh
uv run --locked --env-file .env python -u -m experiments.reward_training \
  --parent runs/math_teacher/short --plans runs/plans/pool --math runs/math_teacher/pool \
  --output runs/reward/distinct --name verified-outcomes --steps 12 --per-task 6 --group 4 \
  --learning-rate 0.00002 --seed 3119
uv run --locked --env-file .env python -u -m experiments.rejection_sample \
  --parent runs/math_teacher/short --plans runs/plans/pool --math runs/math_teacher/pool \
  --output runs/rejection/distinct
```

A controlled duration comparison also repeats the 12-update recipe for 20 total updates from the exact same parent, learning rate, batch size, seed and verified data. This compares training duration directly.

```sh
uv run --locked --env-file .env python -u -m finetune.train \
  --data-dir runs/math_teacher/data --output-dir runs/math_teacher/twenty --name worked-math-20 \
  --warm-start runs/scale1/distill/checkpoint_info.json --max-steps 20 \
  --learning-rate 0.00003 --batch-size 16 --seed 2077
uv run --locked --env-file .env python -m experiments.evaluate_run runs/math_teacher/twenty
```

### Outcome-based runs from the pinned checkpoint

The 9B sampler attempted 608 training prompts three times each. It produced three distinct completions on 606 prompts and two distinct completions on the other two. Of those prompts, 341 passed on every draw, 201 had a mix of successes and failures, and 66 had no passing draw. The final set contained 189 math, 216 Python and 137 instruction targets. The 18-update student saw 98 math, 120 Python and 70 instruction examples. Target selection cost about $0.66 and the student update cost about $0.19 using recorded tokens and uncached pricing. [Exact targets](experiments/rejection/sft.jsonl.gz) · [Data manifest](experiments/rejection/data_manifest.json) · [Tinker rates](https://thinkingmachines.ai/tinker/pricing/)

The reward-trained student completed 12 optimizer steps. Of 216 groups, 82 had both a passing and a failing response. Sampling and training cost about $0.57 for this corrected run, excluding the initial seed pilot and evaluation. [Per-step training metrics](experiments/reward/steps.jsonl)

```sh
uv run --locked --env-file .env python -m finetune.train \
  --data-dir runs/rejection/distinct --output-dir runs/rejection/student --name self-verified-18 \
  --warm-start runs/math_teacher/short/checkpoint_info.json --max-steps 18 --batch-size 16 \
  --learning-rate 0.00002 --seed 8113
uv run --locked --env-file .env python -m experiments.evaluate_run runs/rejection/student
uv run --locked --env-file .env python -m experiments.evaluate_run runs/reward/distinct
```

### Give the teacher training-source references

The next experiment gives the 397B teacher a worked reference when solving each training problem. The student sees the problem and verified target. The pool contains 336 new competition math training problems, 48 from each of seven subjects, and 224 new Python training tasks. Math targets must give a final answer equivalent to the source. Only two Python assertions are shown to the teacher, and a candidate must pass all source tests locally. The 384 instruction examples are publisher-verified responses to PersonaHub and No Robots prompts from the AllenAI training split. The preparation script checks normalized benchmark prompts, numeric-normalized math shingles and code assertions before emitting new problems. Source snapshots, counts and hashes are in the [pool manifest](experiments/reference/pool_manifest.json).

```sh
uv run --locked python -m experiments.prepare_reference --scale1 runs/scale1/data \
  --scale2 runs/scale2/data --large runs/large_teacher/pool --plans runs/plans/pool \
  --output runs/reference/pool
uv run --locked --env-file .env python -m experiments.distill_multitask \
  --pool runs/reference/pool --output runs/reference/data --concurrency 32
uv run --locked --env-file .env python -m finetune.train --data-dir runs/reference/data \
  --output-dir runs/reference/student --name reference-guided-28 \
  --warm-start runs/math_teacher/short/checkpoint_info.json --max-steps 28 --batch-size 16 \
  --learning-rate 0.000025 --seed 17291
uv run --locked --env-file .env python -m experiments.evaluate_run runs/reference/student
```

The teacher produced 322 verified math solutions and 214 tested Python solutions. The file also contains the 384 publisher-verified instruction targets. The training length filter excluded 15 long instruction conversations. The 28 updates saw 158 math, 107 Python and 183 instruction examples. Generating the references cost about $2.41 and training cost about $0.49 at uncached rates before the final evaluation. [Exact training mixture](experiments/reference/sft.jsonl.gz) · [Data manifest](experiments/reference/data_manifest.json)

### Checkpoint storage

The account listed 32 artifacts at the initial inventory. One active training run saved two more artifacts before cleanup began. The first cleanup removed 11 private sampler and training-state pairs, freeing 16,649,471,252 bytes. Every removed run had a committed full evaluation and scored below the pinned submission. The service then listed 12 artifacts totaling 9,081,529,756 bytes. The published submission was present with no expiry after deletion. The matched SFT and distillation comparison, the new private candidate, and ongoing evaluations were retained. Tinker's aggregate usage endpoint can lag by one to two hours, so these are sums from the live checkpoint list. Historical JSON files still identify their original sampler for provenance. The removal ledger lists which weights would require rerunning the recorded recipe. [Removal ledger](experiments/storage_cleanup.json)

### Preference learning on independently checked answers

The verified student-completion run gave 82.64% IFEval, 85.40% MATH-500 and 76.26% MBPP. Its mean of 81.43% exceeded the pinned result by 0.06 percentage points. This is a small public-set difference, with five fewer Python tasks and two fewer math tasks solved. At the time of this evaluation the 81.43% checkpoint was private. Selecting a successor requires weighing the three task results and the unseen course benchmarks.

To test whether the student can learn from its own mistakes, regenerate three responses on each of the 201 training prompts that had mixed outcomes. Retain a correct and an incorrect completed response, choosing the pair closest in length if several qualify. Both responses share the same user prompt. Exclude truncated responses from both sides. Use the frozen 81.37% parent for the reference probabilities, and apply the Tinker Cookbook's DPO loss only to the generated tokens. The training run uses a single pass, eight pairs per batch, beta 0.1 and learning rate 0.000008.

```sh
uv run --locked --env-file .env python -m experiments.verified_preferences \
  --parent runs/math_teacher/short --selections runs/rejection/distinct \
  --plans runs/plans/pool --math runs/math_teacher/pool --output runs/preference/student
uv run --locked --env-file .env python -m experiments.evaluate_run runs/preference/student
```

### Scale the verified mixture with a storage limit

The prior short continuations saw at most a few hundred examples. For a larger comparison, start from the 81.43% verified-completion student. Combine worked math and verified Python and instruction answers from prior experiments, then add 896 independently tested Python implementations and 640 publisher-verified instruction examples from training splits. Deduplicate IDs and normalized prompts. Apply the same held-out prompt and Python assertion exclusions to the new source problems. Train for one pass at a lower learning rate with a batch of 32. Both new private artifacts are created with a 24-hour expiry. Selected submission weights remain permanent.

```sh
uv run --locked python -m experiments.prepare_verified_mixture \
  --reference runs/reference/data --worked runs/math_teacher/data --plans runs/plans/data \
  --large runs/large_teacher/data --output runs/verified_mix/data
uv run --locked --env-file .env python -m finetune.train --data-dir runs/verified_mix/data \
  --output-dir runs/verified_mix/student --name verified-mixture \
  --warm-start runs/rejection/student/checkpoint_info.json --learning-rate 0.000012 \
  --batch-size 32 --seed 7329 --max-length 3072 --checkpoint-ttl-hours 24
uv run --locked --env-file .env python -m experiments.evaluate_run runs/verified_mix/student
```

The larger mixture contains 2,469 instruction, 1,559 Python and 743 math examples. At the 3,072-token cap, 17 long instruction examples were omitted, leaving 4,754 usable training rows and 149 batches. The 397B reference-guided run completed its full evaluation at 79.90%. Its code result of 198/257 was three problems below the pinned checkpoint. The outcome-reward run averaged 79.67%. Both run artifacts qualify for removal after archiving. [Larger mixture source counts and checksum](experiments/verified_mix/data_manifest.json)

A second cleanup removed the four private artifacts for the reward and reference-guided runs once both evaluations were committed. The account then listed eight retained checkpoints totaling 6.05 GB. Across both cleanups 26 artifacts released 19.68 GB. The retained pairs belong to the SFT baseline, the 35B distillation comparison, the pinned 81.37% submission and the private 81.43% candidate. The running preference and larger-mixture students had yet to save their final weights.

Regenerating responses on the 201 mixed-outcome training prompts yielded 163 completed verified pairs, comprising 62 instruction, 51 code and 50 math cases. The median absolute difference between chosen and rejected response lengths was 37 tokens. Sampling the cohort cost approximately $0.24 from 109,212 input and 254,246 output tokens. To reuse the selected pairs, decompress the first archive into runs/preference/student/pairs.jsonl and the second into runs/rejection/distinct/selections.jsonl. The preparation commands above recreate the source pools and run settings. [Preference pair tokens](experiments/preference/pairs.jsonl.gz) · [Original selection audit](experiments/rejection/selections.jsonl.gz)

The two private candidates following the cleanup use 24-hour expiry during evaluation. Once a full result has been committed, experiments.retain_candidate compares its three-task mean to the current private best. An improvement keeps its sampler and resumable state private with no expiry. An unsuccessful run releases its two expiring artifacts. The helper verifies the exact committed evaluation, sampler ownership and visibility, then writes the outcome and live inventory to retention.json alongside the archived evaluation. [Preference experiment](experiments/preference) · [Larger verified mixture](experiments/verified_mix)

The preference student completed 21 updates and scored 79.99% IFEval, 83.20% MATH-500 and 77.04% MBPP for a mean of 80.08%. Its complete result was committed before its two private checkpoints were removed. After those removals the active inventory contained eight checkpoints using 6.05 GB. [Archived evaluation](experiments/preference/results.json) · [Verified retention decision](experiments/preference/retention.json)

The larger verified student processed 3,427,314 input tokens in 149 updates, approximately $5.01 in training. It scored 80.69% IFEval, 84.00% MATH-500 (420/500) and 74.71% MBPP (192/257), averaging 79.80%. Against its 81.43% parent, each task regressed. Increasing this mixture to 4,754 usable examples at the chosen learning rate did not improve the mean. The private 81.43% candidate remains 3.57 percentage points below 85%. The 81.37% upload remains pinned to commit c74dc3b.

Both private artifacts from the larger run were removed after the full result was committed. Across this batch, 30 stale checkpoint artifacts were retired. The final live inventory contained eight artifacts totaling 6,054,353,180 bytes. The 81.37% sampler was the sole public artifact and had no expiry. [Complete larger-run result](experiments/verified_mix/results.json) · [Verified storage decision](experiments/verified_mix/retention.json)
