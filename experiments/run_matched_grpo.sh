#!/bin/bash
# Run from the repository root with the project environment and Tinker credentials.
set -eu
root=runs/grpo_matched
run_arm() {
    local arm=$1
    shift
    local run="$root/$arm"
    python -u -m experiments.math_grpo train --full-pool --eval-every 2 \
        --output "$run" "$@" > "$root/$arm.train.log" 2>&1 || return 1
    python -u -m experiments.evaluate_run "$run" --best-on-dev > "$root/$arm.eval.log" 2>&1
}
case "$1" in
    math-binary) run_arm "$1" ;;
    math-penalty) run_arm "$1" --truncation-penalty 0.1 ;;
    code-binary) run_arm "$1" --code-data "$root/data" ;;
    code-partial) run_arm "$1" --code-data "$root/data" --code-partial-weight 0.2 ;;
    mixed-binary) run_arm "$1" --code-data "$root/data" --mixed ;;
    *) exit 2 ;;
esac
