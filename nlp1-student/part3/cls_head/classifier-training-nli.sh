

# Local, from nlp1-student/: bash part3/cls_head/classifier-training-nli.sh [SEED] [MODEL]
# Slurm, from part3/: sbatch cls_head/classifier-training-nli.sh [SEED] [MODEL]
set -e

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  cd "$SLURM_SUBMIT_DIR"
else
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
fi

MODEL=${2:-qwen-0.5b-base}
SEED=${1:-42}

uv run -m cls_head.classifier_training_nli \
  --model_name "$MODEL" --seed "$SEED"
