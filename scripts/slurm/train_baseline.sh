#!/bin/bash
# Baseline de entrenamiento continuado (fase 3). Uso:
#   sbatch scripts/slurm/train_baseline.sh [configs/train_baseline.yaml]
#SBATCH --job-name=layercollapse-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs

source .venv/bin/activate
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# Las métricas espectrales por capa se calculan en CPU durante cada evaluación.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"

CONFIG="${1:-configs/train_baseline.yaml}"
python scripts/train.py --config "$CONFIG"
