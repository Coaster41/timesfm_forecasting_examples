#!/bin/bash
#SBATCH --job-name=timesfm_forecasts
#SBATCH --output=/srv/disk00/ctadler/timesfm_forecasting_examples/slurm/logs/timesfm_forecasts_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2   # all data (/srv/disk00) is local to markov-2
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:3
#SBATCH --ntasks=1
#SBATCH --mem=96gb

# Run stage 2 (TimesFM 2.5 forecasts) across multiple GPUs.
#
# Unlike the uni2ts training script this is a SINGLE task: the Python process
# spawns one worker subprocess per GPU itself (multiprocessing, spawn start
# method), so we ask Slurm for the GPUs (--gres) but only one task. Inside the
# allocation Slurm renumbers the visible GPUs to cuda:0 .. cuda:(N-1), which is
# why --devices below uses cuda:0,cuda:1 regardless of the physical GPU ids.
#
# Submit from the repo root:
#   sbatch slurm/run_forecasts.sh
# Override the device list / config by editing the variables below.

set -euo pipefail

# Slurm copies the batch script to a private spool dir, so BASH_SOURCE does not
# point at the repo. Hard-code the repo root (matches the --output path above).
REPO_ROOT="${REPO_ROOT:-/srv/disk00/ctadler/timesfm_forecasting_examples}"
cd "$REPO_ROOT"
mkdir -p slurm/logs

source /srv/disk00/ctadler/uni2ts/venv/bin/activate

DEVICES="${DEVICES:-cuda:0,cuda:1,cuda:2}"
CONFIG="${CONFIG:-config/grouped_long.yaml}"

echo "Host:    $(hostname)"
echo "GPUs:    ${CUDA_VISIBLE_DEVICES:-<all>}  ->  forecasting on $DEVICES"
echo "Config:  $CONFIG"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# Build the dataset first if it is missing (cheap, CPU only).
if [ ! -f data/raw/series_grouped_long.h5 ]; then
  echo "data/raw/series.h5 not found -- building dataset..."
  python scripts/01_build_dataset.py --config "$CONFIG"
fi

python scripts/02_run_forecasts.py --config "$CONFIG" --devices "$DEVICES"

echo "Done. Evaluating..."
python scripts/03_evaluate.py --config "$CONFIG"
