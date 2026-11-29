#!/bin/bash
# Lanzamiento y recogida de resultados en docs/dgx.md.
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
# Las métricas espectrales se calculan en CPU.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"

configs=(
    configs/models/pythia-1.4b.yaml
    configs/models/pythia-2.8b.yaml
    configs/models/llama-3-8b.yaml
)
python scripts/sweep.py "${configs[SLURM_ARRAY_TASK_ID]}" \
    --output "results/sweep/${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}.csv"
