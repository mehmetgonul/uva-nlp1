#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/../../.."


uv run python part3/lstm/ood/evaluate_multinli.py \
  --models-dir  \
  --run frozen-lstm4x40-mlp50-50-drop0.1-lr0.003-wd0.0001-batch128-epochs20-cv5 \
  --format trees \
  --output-path part3/lstm/ood/results/multinli_lstm4x40_trees.csv

uv run python part3/lstm/ood/evaluate_multinli.py \
  --models-dir  \
  --run frozen-lstm4x40-bidir-mlp50-50-drop0.1-lr0.003-wd0.0001-batch128-epochs20-cv5 \
  --format trees \
  --output-path part3/lstm/ood/results/multinli_lstm4x40_bidirectional_trees.csv
