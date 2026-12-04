#!/usr/bin/env bash
# Without arguments, run all five folds. Pass --fold N to run one fold on a host.
set -euo pipefail
cd "$(dirname "$0")/../.."

for prompt in completion completion-alternative; do
  for mode in 0.3 0.7 greedy; do
    decoding=()
    if [[ $mode != greedy ]]; then decoding=(--temperature "$mode"); fi
    for shots in 0 1 2; do
      python -m part3.zero_one_shot.utils.generate \
        --model_name qwen-0.5b-base --prompt "$prompt" \
        "${decoding[@]}" --shots "$shots" \
        --output_path part3/zero_one_shot/results/stage2-qwen-base "$@"
    done
  done
done
