#!/bin/bash
# Desde la raíz del repositorio, ajustando cuenta y partición para la DGX:
#   mkdir -p logs
#   job=$(sbatch --parsable scripts/slurm/sweep.sh)
#   sbatch --dependency="afterok:${job%%;*}" --output='logs/sweep-collect-%j.out' \
#     --wrap=".venv/bin/python scripts/sweep.py --collect results/sweep/${job%%;*}/0.csv results/sweep/${job%%;*}/1.csv results/sweep/${job%%;*}/2.csv"
#SBATCH --job-name=layercollapse-sweep
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
source .venv/bin/activate
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

configs=(
    configs/models/pythia-1.4b.yaml
    configs/models/pythia-2.8b.yaml
    configs/models/llama-3-8b.yaml
)
python scripts/sweep.py "${configs[SLURM_ARRAY_TASK_ID]}" \
    --output "results/sweep/${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}.csv"
