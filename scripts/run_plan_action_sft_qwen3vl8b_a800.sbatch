#!/bin/bash
#SBATCH -J pa_sft_qwen3vl8b
#SBATCH -p gpu_ai
#SBATCH -N 1
#SBATCH -G 8
#SBATCH --cpus-per-task=64
#SBATCH --time=3-00:00:00
#SBATCH -o logs/plan_action_sft_qwen3vl8b_%j.out
#SBATCH -e logs/plan_action_sft_qwen3vl8b_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}"
CONDA_ENV="${CONDA_ENV:-opensearch-vl-sft}"
SFT_YAML="${SFT_YAML:-examples/agentic_full/qwen3_vl_full_sft_8b_plan_action_10k_a800.yaml}"

mkdir -p "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}/SFT"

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
  echo "Conda env '${CONDA_ENV}' was not found. Install the SFT dependencies from SFT/README.md before submitting this job." >&2
  exit 2
fi

conda activate "${CONDA_ENV}"

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export DISABLE_VERSION_CHECK=1
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${PROJECT_DIR}/.cache/huggingface/datasets}"
export WANDB_DISABLED=true

ray stop --force >/dev/null 2>&1 || true
ray start --head --num-gpus="${SLURM_GPUS_ON_NODE:-8}" --num-cpus="${SLURM_CPUS_PER_TASK:-64}"

cleanup() {
  ray stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

USE_RAY=1 llamafactory-cli train "${SFT_YAML}"
