#!/usr/bin/env bash
set -eo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CONDA_ENV="${CONDA_ENV:-mamba3-curve}"

cd "${PROJECT_ROOT}"

module load anaconda2025/2025-gpu
eval "$(/usr/local/anaconda2025/bin/conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
  echo "[SetupEnv] Conda env already exists: ${CONDA_ENV}"
else
  echo "[SetupEnv] Creating conda env: ${CONDA_ENV}"
  conda create -y -n "${CONDA_ENV}" python=3.11 pip
fi

conda activate "${CONDA_ENV}"

python -m pip install --upgrade pip setuptools wheel
python -m pip uninstall -y torch torchvision torchaudio || true
python -m pip install \
  torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements_cluster.txt

python - <<'PY'
import sys
import torch

print("python:", sys.version)
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda device:", torch.cuda.get_device_name(0))
PY

echo "[SetupEnv] Done. Use this in PBS: export CONDA_ENV=${CONDA_ENV}"
