# Teacher repair experiment

This experiment starts both training arms from the published 81.37% parent. It compares the shortest passing student solution with a teacher-corrected solution for the same Python problem. Both arms use the same problem IDs, math and instruction replay, learning rate, batch order, and number of updates. All data come from the previously screened OpenCodeInstruct, No Robots and competition math training splits.

## Decision recorded before training

Select the first seed on a frozen development set of 128 Python problems, 48 math problems and 48 instruction requests. Python uses a single greedy solution and every source assertion, math requires an equivalent final answer, and instructions use the existing format verifier. These scores are development diagnostics. The official submission requires the three course benchmarks.

Replicate the repair arm and its matched control with a different shuffle seed if repair gains at least two Python solves over control, matches or improves the incumbent's equal-task development mean, and loses at most two solves in either replay task against the incumbent. Advance a replicated direction to the full course evaluation if its second seed also beats its matched control on Python and meets the incumbent mean and replay checks. Use the first seed for the full evaluation to avoid selecting the luckier replicate. Keep the published 81.43% submission as the comparison.

The Python split holds out normalized function names, rejects near-duplicate specifications and excludes known ancestor training IDs. The two published baselines are measured on the same frozen development set. For each training problem sample three distinct seeded draws. Keep the shortest solution passing all source tests as the control. Give the teacher a student implementation that passes the visible examples and the original source implementation. Ask for an in-spec input that produces a disagreement and a corrected solution. Accept only an independently reproduced disagreement, a source-tested reference, and a correction that passes the additional witness and all source tests including the concealed ones. Manually inspect each witness before training. The teacher receives only the first two source assertions.

Both Python arms use one complete pass, a batch size of eight, a learning rate of 0.00002 and shuffle seed 27183. A replication uses seed 27184. Each experimental state and sampler has a 24-hour expiry.

## Companion math experiment

Start from the published 81.43% incumbent and mine the disjoint reference-pool training problems on which its greedy generation reaches 4,096 tokens without a final answer. The 397B teacher sees the first 1,800 characters of the failed attempt and the source's worked reference. It writes a standalone solution that can recover from the original line of reasoning. Verify its final answer and mix the accepted targets with equal counts of unchanged Python and instruction examples. Train for one pass with batches of eight, learning rate 0.000015 and seed 27183. Replicate with seed 27184 if the model gains two math solves on the frozen development set, matches or improves the incumbent development mean, and loses at most two solves on each other task. If both seeds meet those conditions, fully evaluate the first seed against the incumbent. This comparison measures the combined effect of the continuation and replay.

## Source-guided adaptation

The unaided teacher proposed a reproducible counterexample on just one of 131 tasks with a passing control. Run the source-guided variant before fitting either arm. For each visible-test-passing student solution known to fail a concealed source check, disclose one such assertion to the teacher. The student training prompt still contains only its original two visible assertions. Retain a general correction only if it passes every source check. The other concealed checks remain available for verification. Sample six additional student draws on the 26 problems without an initial control to recover additional matched pairs. Keep the same development set and promotion criteria.

## Companion instruction experiment

Use the original human answer from screened No Robots training requests and change only its presentation. One, two and three constraints specify the wrapper, casing, and a prefix within the answer. The program checks that reversing the transformation recovers the human answer. Reserve 18 short-answer request families before fitting any variants, then measure the format and normalized exact answer independently across all 54 held-out variants. On the separate 224-item development set, continue to measure the pre-existing natural instruction requests, math and Python.

The student starts from the published 81.43% incumbent. Train one pass on 128 transformed instruction examples from 80 different requests, 64 verified Python responses and 64 math solutions. Use batches of 16, learning rate 0.000012, and shuffle seed 27183. Repeat using seed 27184 if the candidate gains at least two of the 48 natural instruction requests, equals or improves the incumbent development mean and joint correct-content-and-format score, and loses at most two problems on each other task. Advance the first seed to full evaluation if the replication also meets these criteria. The synthetic content check is exact against a short reference and can undercount valid paraphrases.

## First-seed observations

The 81.43% incumbent solved 105/128 Python, 35/48 math and 31/48 instruction development prompts. Its 81.37% parent solved 106, 40 and 22 respectively. The Python control solved 107, 39 and 27. The repair student solved 104, 37 and 30. Eight of the 18 source-tested repairs survived the specification review. The two arms each trained on those eight problems and the same 32 replay examples. The repair variant lost three Python solves to its control.

The incumbent exhausted 4,096 tokens without a final answer on 33 of 288 screened math training problems. Retry the 23 truncated teacher solutions with a 2,200-token cap and one concise method. The teacher produced 29 verified targets in total. Two exceeded the student's 2,048-token training length, leaving 27 math examples and 58 replay examples for 11 updates. The first seed solved 105 Python, 36 math and 34 instruction problems on development. Math cap hits increased from eight to nine. The targeted two-solve math criterion was missed. An exploratory repeat tests whether the overall gain recurs with a different shuffle. The repeat advances the first seed to a single full evaluation if it also improves the incumbent's development mean and loses at most two on any task.

## Reproduction

Run these commands in the performance worktree after restoring the earlier training pools using the project experiment log. The split manifest, verified targets and per-item development scores are archived in this directory. Data preparation uses the pinned training-source revisions recorded in each manifest. Put the Tinker key in the local, ignored .env file.

```sh
uv run --locked python -m experiments.repair_code split
uv run --locked --env-file .env python -m experiments.repair_code draws
uv run --locked --env-file .env python -m experiments.repair_code repairs
uv run --locked --env-file .env python -m experiments.guided_repair
cp experiments/repair/spec_review.json runs/repair/spec_review.json
uv run --locked python -m experiments.repair_code build --source-guided
uv run --locked --env-file .env python -m experiments.finish_math
uv run --locked python -m experiments.compose_constraints prepare
```

To train on the byte-identical data without regenerating model targets, populate a data directory from any of the four archived mixtures. For example, run the following for the math student.

```sh
mkdir -p runs/finish_math/data
gzip -dc experiments/repair/math/sft.jsonl.gz > runs/finish_math/data/sft.jsonl
cp experiments/repair/math/manifest.json runs/finish_math/data/manifest.json
uv run --locked --env-file .env python -m finetune.train \
  --data-dir runs/finish_math/data --output-dir runs/finish_math/reproduction \
  --name finish-math-reproduction --warm-start runs/rejection/student/checkpoint_info.json \
  --batch-size 8 --learning-rate 0.000015 --seed 27183 --checkpoint-ttl-hours 24
uv run --locked --env-file .env python -m experiments.repair_code dev runs/finish_math/reproduction
```

The Python arms use the archived python-control and python-repair directories and the 81.37% parent. The instruction experiment uses the instruction archive, the settings in its experiment description, and the 81.43% parent. Use the same development command for every sampler. To reproduce the extra instruction probe, restore content_probe.jsonl.gz to runs/constraints/probe.jsonl and the instruction manifest to runs/constraints/data/manifest.json, then run the command below.

```sh
uv run --locked --env-file .env python -m experiments.compose_constraints probe runs/constraints/student
```

## Hard Python targets missing from the first comparison

The matched Python experiment required a previously passing student solution. This discarded difficult tasks with no such control. Start a follow-up from the new 81.64% math candidate. Recover existing source-tested 397B implementations on training prompts with zero of three passing completions, or mixed outcomes and no exposure in the current ancestry. Exclude the frozen development families. Use a separate pass of the same teacher to screen the written requirements, source assertions and code for contradictions. This judge can share the generator's errors. The student receives only the original prompt and verified code. Mix one math and one instruction replay for each accepted Python example.

Use one complete pass at learning rate 0.000015, batch size eight and seed 27183. Replicate with 27184 if Python gains at least two solves over its 81.64% parent, the equal-task development mean rises, and neither other task loses more than two solves. If the effect replicates under these criteria, run the original seed on the course benchmarks.

## Transfer to the course benchmarks

The math continuation scored 83.25% IFEval, 425/500 math and 197/257 Python for a full mean of 81.6350%. Its two development seeds recovered one net math solve each and both recorded nine math truncations against eight for the incumbent. On official MATH-500, the selected candidate gained 13 previous misses and lost 15 previous solves. The higher overall score came from instruction and code gains. The mean difference from the published 81.43% incumbent is +0.20 percentage points, with a paired 95% item-bootstrap interval from −0.92 to +1.34. [Full math candidate](math/results.json) · [Paired comparisons](paired_public.json)

The instruction candidates solved 36 and 37 of 48 natural development requests across seeds. Both solved 38/48 math and 107/128 Python. On the 54 synthetic probes, both achieved 54 correct formats and 43 joint content-and-format passes, against 50 formats and 42 joint passes for the incumbent. Seventeen of the 18 probe families are classification tasks. The first seed scored 80.49% on full IFEval, 425/500 on math and 197/257 on Python, averaging 80.72%. Stable improvements on this development distribution did not transfer to official instruction following. [Full instruction candidate](instruction/results.json) · [Per-item development scores](development)

## Hard-code outcome and final inventory

The existing 397B solutions passed all original source checks on 34 eligible hard problems. A fresh specification audit accepted 24, rejected nine and truncated one response. Fourteen of the 24 accepted problems had no passing student draw in the original three attempts. Each continuation trained on 24 Python targets and 48 replay examples in nine updates. The 81.64% parent solved 105/128 Python, 36/48 math and 34/48 instruction prompts. Seed 27183 solved 108, 40 and 34. Seed 27184 solved 106, 39 and 33. The replicate's one additional Python solve missed the preselected two-solve criterion. Both weights were released after archiving their development results. To reproduce, run `python -m experiments.hard_code` through uv with the Tinker environment. Its exact mixture and manifest are also archived under hard-code. [First seed](development/hard-code-27183.json) · [Second seed](development/hard-code-27184.json) · [Teacher screening decisions](hard-code/audit.jsonl.gz)

After the batch closed, Tinker confirmed the 81.64% sampler was public with no expiry. [Historical 81.64% submission](../../submissions/private-81.64/submission.json). The 81.43% sampler is public and non-expiring. On official MATH-500, 46 of the 81.64% candidate's 75 misses reached 4,096 tokens without a final answer. The published incumbent had 47 such misses. The targeted training did little to resolve this specific failure mode.

This batch trained eight private students, ran ten frozen development evaluations including the two baselines, and ran two complete public benchmark evaluations. Seven trial states and their samplers were removed after archiving. Live storage rose from eight artifacts and 6.05 GB to ten and 7.57 GB, including the resumable 81.64% winner. Recorded tokens imply about $4.26 in Tinker compute at the listed uncached rates, excluding storage. [Usage by stage](usage.json) · [Tinker rates](https://thinkingmachines.ai/tinker/pricing/) · [Inventory before publication](final_inventory.json)
