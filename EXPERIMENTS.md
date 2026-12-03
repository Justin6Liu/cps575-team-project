# Performance experiment log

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
