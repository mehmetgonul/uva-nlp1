#!/bin/bash
#SBATCH --time=00:45:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --array=0
#SBATCH --output=fine_tuning/logs/slurm-%A_%a.out
# Fold 0 only by default; once it works, the rest: sbatch --array=1-4 fine_tuning/fine-tuning-nli.sh [SEED] [MODEL]

# Run from part3/:  sbatch fine_tuning/fine-tuning-nli.sh [SEED] [MODEL]
# One array task per fold (5 GPUs in parallel). Full fold train/validation sets by default;
# for a quick test subsample with:  N_TRAIN=1000 N_EVAL=200 sbatch fine_tuning/fine-tuning-nli.sh
set -e
SEED=${1:-42}
MODEL=${2:-qwen-0.5b-base}
FOLD=$SLURM_ARRAY_TASK_ID
OUT=fine_tuning/lora-models/seed-$SEED

module purge
module load 2025
module load Anaconda3/2025.06-1
source ~/nlp1-venv/bin/activate

# Eval loss during training on a 2000-example slice of the validation fold (cheap loss curve);
# the real evaluation is predict_nli on the full validation fold below.
# No intermediate checkpoints: the adapter is saved at the end, and parallel folds share $OUT.
python3 -m fine_tuning.fine_tuning_nli --model_name "$MODEL" --seed $SEED --fold $FOLD \
  ${N_TRAIN:+--n_train $N_TRAIN} --n_val ${N_EVAL:-2000} \
  --output_dir $OUT --logging_steps 100 --eval_steps 1000 --save_strategy no

python3 -m fine_tuning.predict_nli --model_name "$MODEL" --seed $SEED --fold $FOLD ${N_EVAL:+--n $N_EVAL}
python3 -m fine_tuning.predict_nli --model_name "$MODEL" --seed $SEED --fold $FOLD ${N_EVAL:+--n $N_EVAL} \
  --adapter_path $OUT/${MODEL}-fold-$FOLD/lora-adapter
