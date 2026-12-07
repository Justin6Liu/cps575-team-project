# CPS 575 team handoff

**Final handoff.** The team submitted the public step-492 GRPO sampler with a three-task mean of 84.58%. [Submission](submission.json) · [Experiment results](EXPERIMENTS.md) · [Reproduction instructions](EXPERIMENTS.md#reproduce-the-final-run)

The sections below describe the December 3 pilot. Its SFT and distillation evaluations used matching settings and sample IDs and are retained for the Option A comparison.

## Verified results

| Benchmark | Samples | SFT | Distilled | Change | Full-credit threshold |
|---|---:|---:|---:|---:|---:|
| IFEval aggregate | 541 | 72.05% | 78.52% | +6.47 pp | 58.00% |
| MATH-500 accuracy | 500 | 61.00% | 78.00% | +17.00 pp | 45.00% |
| MBPP pass@1 | 257 | 74.71% | 74.71% | 0.00 pp | 70.00% |

The distilled checkpoint solved 104 MATH-500 problems the baseline missed and lost 19 the baseline had solved. On MBPP, it gained five and lost five, so both checkpoints solved 192 of 257. The comparison measures the effect of the continued training stage as a whole. We ran no matched continuation with the original math answers.

The public scores clear all three thresholds, which qualifies for 40 of the 100 project points if staff verify the submission. Relative performance is worth 15 project points and is based on staff-held benchmarks. The rubric describes the ranking but does not specify a live leaderboard or an attempt limit.

## What we ran

- **SFT.** Started from the required `Qwen/Qwen3.5-9B-Base` on Tinker. Used LoRA rank 32 and one epoch over 100 examples. The mix was 40 instruction examples from Tülu 3, 30 math examples from GSM8K, and 30 Python examples from OpenCodeInstruct. All came from their training splits. Batch size was 8, learning rate was `1e-4`, seed was 42, and the training sequence limit was 2,048. The run completed 13 updates.
- **Offline math distillation.** Reserved 30 GSM8K training prompts outside the SFT mix. The Tinker teacher was `Qwen/Qwen3.6-35B-A3B`. With its `qwen3_5` renderer, temperature 0, and a 2,048-token output cap, 27 worked solutions passed the final-number check and three truncated. The initial 1,024-token trial had four accepted and 26 truncated. Continued from the SFT weights with a fresh optimizer, learning rate `5e-5`, and one epoch over 27 math teacher targets plus six original instruction and six original Python examples. The run completed five updates.
- **Data screening.** The data loader excluded direct normalized prompt matches with IFEval, MATH-500, and MBPP. Benchmark prompts were used for screening and evaluation. The text comparison can miss paraphrases.
- **Evaluation.** Both checkpoints used `role_colon`, temperature 0, top-p 1, and the handout's generation limits. The first full SFT attempt hit a local SQLite error. The committed evaluator changes disable optional live logging and reduce concurrency to 32. The initial IFEval results skipped 64 samples per checkpoint because NLTK’s `punkt_tab` tokenizer data was missing. We installed the tokenizer and reran both full evaluations. The results in Git are from the reruns, with identical settings and sample IDs and zero sample errors.

## Where to find the work

- [Runbook](FINETUNE.md) has environment, data, training, and evaluation commands. The pilot used `--instruction 40 --math 30 --code 30 --reserve 30 --shuffle-buffer 32` for preparation. For the successful teacher run, use `--limit 30 --max-tokens 2048 --concurrency 2` and a fresh teacher output directory.
- [SFT results](results/sft_results.json) and [distillation results](results/extension_results.json) contain the full evaluation settings, scores, sample IDs, and Tinker sampling checkpoint paths.
- The original workspace under `runs/pilot/` has the data and teacher manifests, cached teacher attempts, training metadata, and smoke-test results. That directory is Git-ignored. Reproduce the data from the runbook or coordinate with the teammate who ran training if you need the original artifacts.

## December 3 pilot submission record

The pilot used the [distillation result](results/extension_results.json) for its December 3 Gradescope upload. Its two full evaluations remain supporting material for the course report.

## Course deliverables

1. Write the report as a team, following the [course instructions](PROJECT.md#submission). Include both benchmark results, the two checkpoint paths, the teacher and its data-generation settings, and the required AI disclosure and Tinker feedback.
2. Assemble the code ZIP with training and evaluation code, reproduction instructions and dependencies, both full result JSONs, and both checkpoint paths. Keep credentials out of the ZIP.

This handoff is for internal coordination. The course report must be written by the team.
