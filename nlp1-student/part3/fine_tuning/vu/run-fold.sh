#!/usr/bin/env bash
# On one VU GPU, from this directory: pixi run --locked fold 0
set -euo pipefail
if [[ $# != 1 || $1 != [0-4] ]]; then
  echo "Usage: pixi run --locked fold <0-4>" >&2
  exit 2
fi

cd "$(dirname "$0")/../.."
fold=$1
model=qwen-0.5b-base
out=zero_one_shot/results/qwen-base-lora-full
pending="$out/.fold-$fold"
trained="$model-fold-$fold"
predictions="$out/predictions/seed-42"
file="${model}-ft-lora_0-shot_${fold}.json"
mkdir -p "$pending" "$predictions"
exec 9>"$pending/run.lock"
flock -n 9 || { echo "Fold $fold is already running on this filesystem" >&2; exit 1; }

exec > >(tee -a "$out/fold-$fold.log") 2>&1
if [[ ! -d "$out/$trained" ]]; then
  python -m fine_tuning.fine_tuning_nli --model_name "$model" --seed 42 --fold "$fold" \
    --num_train_epochs 1 --eval_strategy no --save_strategy no --output_dir "$pending"
  mv "$pending/$trained" "$out/$trained"
fi
if [[ ! -f "$predictions/$file" ]]; then
  python -m fine_tuning.predict_nli --model_name "$model" --seed 42 --fold "$fold" \
    --batch_size 32 --adapter_path "$out/$trained/lora-adapter" --output_path "$pending"
  mv "$pending/seed-42/$file" "$predictions/$file"
fi
