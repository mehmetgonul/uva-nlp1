#!/usr/bin/env bash
# All five folds: bash part3/paraphrase/paraphrase-nli.sh 42
# One fold: bash part3/paraphrase/paraphrase-nli.sh 42 0
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

SEED=${1:-42}
ARGS=(--seed "$SEED")
if [ -n "${2:-}" ]; then
  ARGS+=(--fold "$2")
fi

uv run --frozen -m part3.paraphrase.paraphrase_nli "${ARGS[@]}"
