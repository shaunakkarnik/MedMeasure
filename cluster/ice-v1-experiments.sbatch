#!/bin/bash
#SBATCH --job-name=medmeasure-v1-experiment
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00
#SBATCH --mem-per-gpu=96G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
experiment="${1:-}"
profile="${2:-smoke}"
if [[ "$experiment" != fixed-query && "$experiment" != prompt-swap ]]; then
  echo "Pass fixed-query or prompt-swap." >&2
  exit 2
fi
if [[ "$profile" != smoke && "$profile" != full ]]; then
  echo "Pass smoke or full as the second argument." >&2
  exit 2
fi
shift "$(( $# >= 2 ? 2 : $# ))"

module load python/3.11.9
cd "$SLURM_SUBMIT_DIR"
WORK="${MEDMEASURE_WORK:-$(dirname "$SLURM_SUBMIT_DIR")}"
export HF_HOME="$WORK/hf-cache"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

options=(--local-files-only)
if [[ "$profile" == smoke ]]; then
  options+=(--epochs 1 --limit 4)
fi
cache="${MEDMEASURE_V1_FEATURE_CACHE:-$WORK/v1-features}"
for arg in "$@"; do
  if [[ "$arg" == --checkpoint || "$arg" == --checkpoint=* ]]; then
    cache=none
  fi
done
if [[ "$cache" != none ]]; then
  if [[ -f "$cache/complete.json" ]]; then
    options+=(--feature-cache "$cache")
  else
    echo "No complete V1 cache at $cache. Extracting frozen features during training."
  fi
fi
output="$WORK/runs/v1-$experiment-$profile-$SLURM_JOB_ID"
srun .venv-v1/bin/python scripts/version1_experiments.py "$experiment" \
  --data-root "$WORK/data/medvision" --manifests "$WORK/audit" \
  --output "$output" "${options[@]}" "$@"
