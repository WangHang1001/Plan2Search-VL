#!/bin/bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}"
CONDA_ENV="${CONDA_ENV:-opensearch-vl-sft}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

if [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]; then
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/share/app_share/install/Miniconda3/etc/profile.d/conda.sh" ]; then
  source "/share/app_share/install/Miniconda3/etc/profile.d/conda.sh"
else
  source ~/.bashrc
fi

if ! conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
  conda create -y -n "${CONDA_ENV}" "python=${PYTHON_VERSION}"
fi

conda activate "${CONDA_ENV}"
python -m pip install --upgrade pip

cd "${PROJECT_DIR}/SFT"
python -m pip install -e ".[torch,metrics,deepspeed,ray]"
python -m pip install qwen-vl-utils pillow av decord torchvision
python -m pip install flash-attn --no-build-isolation

llamafactory-cli version
