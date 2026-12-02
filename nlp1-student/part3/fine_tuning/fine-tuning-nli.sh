#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --output=fine_tuning/logs/slurm-%j.out

# Run from part3/:  sbatch fine_tuning/fine-tuning-nli.sh [SEED] [N_TRAIN] [N_EVAL]
SEED=${1:-42}
N_TRAIN=${2:-20000}  # training examples per fold
N_EVAL=${3:-1000}    # validation examples per fold
OUT=fine_tuning/lora-models/seed-$SEED

source ~/nlp1-venv/bin/activate

python3 -m fine_tuning.fine_tuning_nli --seed $SEED --n_train $N_TRAIN --n_val $N_EVAL \
  --output_dir $OUT --logging_steps 10 --eval_steps 10

for FOLD in 0 1 2 3 4; do
  python3 -m fine_tuning.predict_nli --seed $SEED --fold $FOLD --n $N_EVAL
  python3 -m fine_tuning.predict_nli --seed $SEED --fold $FOLD --n $N_EVAL \
    --adapter_path $OUT/qwen-0.5b-instruct-fold-$FOLD/lora-adapter
done
