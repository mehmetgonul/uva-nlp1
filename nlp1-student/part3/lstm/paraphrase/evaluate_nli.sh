#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/../../.."

uv run python part3/lstm/paraphrase/evaluate_nli.py \
  --models-dir ./outputs/conceptnet/temp_tok \
  --run frozen-lstm4x40-mlp50-50-drop0.1-lr0.003-wd0.0001-batch128-epochs20-cv5 \
  --data-root ./snli-paraphrases-batched \
  --seed 42 \
  --output-dir part3/lstm/paraphrase/results/lstm4x40

uv run python part3/lstm/paraphrase/evaluate_nli.py \
  --models-dir ./outputs/conceptnet/temp_tok \
  --run frozen-lstm4x40-bidir-mlp50-50-drop0.1-lr0.003-wd0.0001-batch128-epochs20-cv5 \
  --data-root ./snli-paraphrases-batched \
  --seed 42 \
  --output-dir part3/lstm/paraphrase/results/lstm4x40_bidirectional
