# CPS 375 / 575 Mini-Project: Multi-Task LLM Fine-Tuning

Fine-tune `Qwen/Qwen3.5-9B-Base` using Tinker to perform well on three tasks simultaneously: **Instruction Following (IFEval)**, **Math Reasoning (MATH-500)**, and **Code Generation (MBPP)**.

For the 375/575 requirements, grading breakdown, deliverables, and policies, see [`PROJECT.md`](PROJECT.md). This README covers installation and running the starter workflow.

## Final model and handoff

The final model scored **84.58% mean** on the three public benchmarks (IFEval 87.16%, MATH-500 87.60%, MBPP 78.99%). The team first trained a supervised and distilled baseline, compared single-task and mixed-task GRPO rewards, then continued training with equal numbers of math, Python and instruction-following prompts. The final round used 2,016 fresh prompts and peaked at update 492. [Final submission](submission.json) · [Experiment comparisons](EXPERIMENTS.md#current-grpo-results) · [Reproduce the final run](EXPERIMENTS.md#reproduce-the-final-run)

### CPS 575 submission and reproduction

From a Git checkout, run `python3 scripts/package_submission.py` to build `dist/cps575-code.zip`. Submit the code ZIP, the report PDF and the root `submission.json` as three separate Gradescope items. In the ZIP, the two top-level comparison JSONs contain the full per-example evaluations and the sampler paths from Table 2 of the report.

| Model | Mean | File at ZIP root | Source in this repository |
|---|---:|---|---|
| Scaled SFT | 74.43% | `sft_results.json` | [Scaled SFT evaluation](experiments/scale1/sft_results.json) |
| Final GRPO, step 492 | 84.58% | `extension_results.json` | [Final evaluation](submission.json) |

1. Install the locked environment using the setup below. For the scaled SFT baseline, follow the data preparation and one-epoch training commands under [Scale the multitask run](EXPERIMENTS.md#scale-the-multitask-run).
2. For verified distillation, the team sampled Qwen3.6-35B-A3B and Qwen3.5-397B-A17B on training prompts, checked the generated targets, and mixed accepted responses with replay examples. The experiment log includes generation commands, acceptance criteria, and paths to archived targets. [35B stage](EXPERIMENTS.md#scale-the-multitask-run) · [397B math stage](EXPERIMENTS.md#prepare-a-math-focused-397b-teacher-continuation)
3. To check the winning GRPO scores offline, replay the final training stage, or rerun the three benchmarks, follow [Reproduce the final run](EXPERIMENTS.md#reproduce-the-final-run). Training from the archived parent requires access to its training weights. Re-evaluation uses the sampler path in the corresponding result JSON.

The team adapted the course starter's LoRA training and publishing code and its Inspect AI evaluators. Training also uses the Tinker Cookbook's rendering, datum construction and RL components. The team’s data preparation, target verification and training workflows are in `finetune/` and `experiments/`. The older files under `results/` record the pilot comparison.

## What the starter code provides

The starter script, [`evaluation/train_and_publish.py`](evaluation/train_and_publish.py), provides a minimal working training loop: creating a LoRA training client, preparing examples, updating parameters, and saving and publishing a checkpoint. It uses toy data. Your work is to connect real training data and implement your training strategy. Running the toy example alone does not fulfill the project requirements.

New to Tinker? Start with [`tinker_tutorial.ipynb`](tinker_tutorial.ipynb), a hands-on walkthrough of SFT and RL on Tinker. For reference, see the [Tinker documentation](https://tinker-docs.thinkingmachines.ai/) and the [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook), Thinking Machines' open-source library of training recipes (SFT, RL, distillation, and more).

## Setup and workflow

Run these commands from the root of the worktree containing `evaluation/` and `finetune/`. The team training workflow is in [FINETUNE.md](FINETUNE.md). Follow the performance experiments, checkpoint comparisons and exact commands in [EXPERIMENTS.md](EXPERIMENTS.md).

### 1. Set up the environment

```bash
uv sync --locked
uv run --locked python -m nltk.downloader -e -d .venv/nltk_data punkt_tab
cp -n .env.example .env && chmod 600 .env
```

The lockfile installs the Python 3.11 environment. The tokenizer download lets IFEval score sentence-count instructions. Edit the Git-ignored `.env` in this worktree and set `TINKER_API_KEY` to your team's key. You can also set `HF_TOKEN` if you want authenticated Hugging Face downloads. Training, teacher sampling, and evaluation all use Tinker. [Tinker authentication](https://tinker-docs.thinkingmachines.ai/tinker/quickstart/#authentication)

Use `uv run --env-file .env` for commands that need credentials. It also puts the worktree's Python on the path for the MBPP scorer.

### 2. Check evaluation and toy training

```bash
# Quick evaluation check; not a final submission.
uv run --env-file .env python -m evaluation.eval_all \
    --base_models Qwen/Qwen3.5-9B-Base --limit 5

# Minimal training example on toy data; saves and publishes a checkpoint.
uv run --env-file .env python -m evaluation.train_and_publish
```

The training example writes checkpoint information to `evaluation/checkpoint_info.json`. Use its checkpoint path and matching base model when evaluating. Replace the toy data and implement your actual training approach before producing your final model. See the [suggested training datasets](PROJECT.md#training-data-and-rules) and [CPS 575 component](PROJECT.md#the-cps-575-component).

### 3. Evaluate the final checkpoint

```bash
# Omit --limit to evaluate all samples.
uv run --env-file .env python -m evaluation.eval_all \
    --checkpoint_path "tinker://5a9d56a2-56c2-5684-bf2c-984af636cfa0:train:0/sampler_weights/continuation-step-492" \
    --base_model Qwen/Qwen3.5-9B-Base \
    --temperature 0.0 --top_p 1.0 \
    --output_path evaluation/submission.json
```

The default generation settings are temperature 0.0 and top-p 1.0. If you change them, report the settings and use the same settings for your SFT-versus-extension comparison. The maximum generation length is fixed per task (1,024 tokens for IFEval and 4,096 for MATH-500 and MBPP) and is the same for all teams. A full evaluation takes a few minutes and costs about $0.60. Check that all three tasks completed and that their sample counts match the [benchmark table in PROJECT](PROJECT.md#benchmarks-and-thresholds).

For **CPS 575** Option A, evaluate the SFT and extension checkpoints separately, using distinct `--output_path` values such as `evaluation/sft_results.json` and `evaluation/extension_results.json`. Preserve these supporting files even if one of the checkpoints is also your final submission.

### Renderer and thinking

_Updated December 1, 2026._

All evaluations use the `role_colon` renderer, which formats prompts as plain text (`User: ...` / `Assistant: ...`). It is the default. `eval_all` rejects any other renderer and records the renderer in `submission.json` (`settings.renderer_name`). Fine-tune with `role_colon` as well: a model evaluated in a different format than it was trained in usually performs much worse. Staff reruns and held-out evaluations use the same setup.

Only the final answer is graded:

- Any `<think>...</think>` block in the output is removed before scoring.
- If the thinking never closes (for example, because the response hit the token limit), the answer is graded as empty.
- Responses without think tags are graded exactly as generated.

Thinking tokens count toward the fixed generation limits, so keep reasoning short enough to leave room for the answer, especially within IFEval's 1,024 tokens.

If you generated `submission.json` before this update, rerun the evaluation with the updated scripts. Gradescope only accepts submissions that record `renderer_name`.

## Submit your results

Use the repository-root [submission.json](submission.json) for the recorded 84.58% result. Its step-492 sampler is public and has no expiry. The evaluation example above writes a separate file under `evaluation/` for comparison. Submit the report PDF and code ZIP according to the [submission requirements](PROJECT.md#submission), including the supporting SFT and extension results required for **CPS 575** Option A.

## File reference

| File | Purpose |
|---|---|
| [`PROJECT.md`](PROJECT.md) | Course-specific requirements, grading, deliverables, and policies |
| [`tinker_tutorial.ipynb`](tinker_tutorial.ipynb) | Hands-on Tinker tutorial: SFT and RL on a toy task |
| [`evaluation/train_and_publish.py`](evaluation/train_and_publish.py) | Toy SFT example; replace the data and adapt the training approach |
| [`evaluation/eval_all.py`](evaluation/eval_all.py) | Evaluate base models or a checkpoint on all three benchmarks |
| [`evaluation/eval_ifeval.py`](evaluation/eval_ifeval.py) | IFEval evaluation |
| [`evaluation/eval_math.py`](evaluation/eval_math.py) | MATH-500 evaluation, zero-shot |
| [`evaluation/math_scorer.py`](evaluation/math_scorer.py) | Answer-equivalence scorer used for MATH-500 |
| [`evaluation/eval_code.py`](evaluation/eval_code.py) | MBPP evaluation with local code execution |
| [`evaluation/renderer_utils.py`](evaluation/renderer_utils.py) | Renderer check and answer-only grading (thinking removed) |
| [`evaluation/run_eval.sh`](evaluation/run_eval.sh) | Shortcut for evaluating a checkpoint |
| [`requirements.txt`](requirements.txt) | Pinned dependencies |

You can also run individual tasks from the handout directory:

```bash
uv run --env-file .env python -m evaluation.eval_ifeval --limit 5
uv run --env-file .env python -m evaluation.eval_math --limit 5
uv run --env-file .env python -m evaluation.eval_code --limit 5
```
