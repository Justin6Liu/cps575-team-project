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
