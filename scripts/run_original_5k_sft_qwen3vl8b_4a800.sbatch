#!/bin/bash
#SBATCH -J original5k_4a800
#SBATCH -p gpu_ai
#SBATCH -N 1
#SBATCH -G 4
#SBATCH --cpus-per-task=32
#SBATCH --time=2-00:00:00
#SBATCH -o logs/original_5k_sft_4a800_%j.out
#SBATCH -e logs/original_5k_sft_4a800_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}"
CONDA_ENV="${CONDA_ENV:-opensearch-vl-sft}"
TRAIN_YAML="${TRAIN_YAML:-examples/agentic_full/qwen3_vl_full_sft_8b_original_5k_4a800.yaml}"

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

conda activate "${CONDA_ENV}"

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export DISABLE_VERSION_CHECK=1
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${PROJECT_DIR}/.cache/huggingface/datasets}"
export WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false

echo "===== original 5k baseline SFT ====="
date
hostname
echo "PROJECT_DIR=${PROJECT_DIR}"
echo "CONDA_ENV=${CONDA_ENV}"
echo "TRAIN_YAML=${TRAIN_YAML}"
nvidia-smi

GPU_LOG="${PROJECT_DIR}/logs/${SLURM_JOB_ID}.original_5k_sft_gpu.csv"
nvidia-smi \
  --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv \
  -l 10 > "${GPU_LOG}" &
GPU_MONITOR_PID=$!

cleanup() {
  kill "${GPU_MONITOR_PID}" 2>/dev/null || true
}
trap cleanup EXIT

FORCE_TORCHRUN=1 llamafactory-cli train "${TRAIN_YAML}"

date
echo "GPU log: ${GPU_LOG}"
