#!/usr/bin/env bash
#SBATCH --job-name=mamba3_curve
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=training_logs/slurm_%x_%j.out
#SBATCH --error=training_logs/slurm_%x_%j.err

set -euo pipefail

# Edit these lines to match your cluster.
# module load cuda/12.1
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate mamba3-curve

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"
mkdir -p training_logs

# Conservative defaults. Override in sbatch, e.g.:
# sbatch --export=ALL,BATCH_SIZE=4,ACCUM_STEPS=2,NUM_WORKERS=8,GRAD_CHECKPOINT=0 slurm_train_mamba3.sbatch
export DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/全部数据_split}"
export OUT_DIR="${OUT_DIR:-checkpoints_cluster_curve_synth240}"
export BATCH_SIZE="${BATCH_SIZE:-2}"
export ACCUM_STEPS="${ACCUM_STEPS:-4}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-1}"

bash "${PROJECT_ROOT}/train_cluster.sh"
