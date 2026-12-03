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
