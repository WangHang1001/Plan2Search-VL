#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J qwen32b_api
#SBATCH -n 8
#SBATCH -G 1
#SBATCH -o slurm_logs/%j.qwen32b_api.out
#SBATCH -e slurm_logs/%j.qwen32b_api.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs

module load singularity/4.0.2

if [[ -f .env.teacher ]]; then
  source .env.teacher
fi
if [[ -f .opensearch-vl-online.env ]]; then
  source .opensearch-vl-online.env
fi

export TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-/share/home/kongwt5/.cache/huggingface}
export VLLM_IMAGE_TAG=${VLLM_IMAGE_TAG:-v0.11.2}
export VLLM_SIF=${VLLM_SIF:-/share/home/kongwt5/containers/vllm-openai-${VLLM_IMAGE_TAG}.sif}

export QWEN32B_MODEL_PATH=${QWEN32B_MODEL_PATH:-${QWEN3VL_32B_PATH:-/share/home/kongwt5/projects/OpenSearch-VL-main/model/Qwen3-VL-32B-Thinking}}
export QWEN32B_SERVED_MODEL=${QWEN32B_SERVED_MODEL:-Qwen/Qwen3-32B}
export QWEN32B_HOST=${QWEN32B_HOST:-0.0.0.0}
export QWEN32B_PORT=${QWEN32B_PORT:-18082}
export QWEN32B_MAX_MODEL_LEN=${QWEN32B_MAX_MODEL_LEN:-8192}
export QWEN32B_MAX_NUM_SEQS=${QWEN32B_MAX_NUM_SEQS:-2}
export QWEN32B_GPU_MEMORY_UTILIZATION=${QWEN32B_GPU_MEMORY_UTILIZATION:-0.95}
export QWEN32B_EXTRA_ARGS=${QWEN32B_EXTRA_ARGS:-}

if [[ ! -f "$VLLM_SIF" ]]; then
  echo "ERROR: vLLM Singularity image not found: $VLLM_SIF" >&2
  exit 2
fi
if [[ ! -d "$QWEN32B_MODEL_PATH" ]]; then
  echo "ERROR: model path not found: $QWEN32B_MODEL_PATH" >&2
  exit 2
fi

echo "===== qwen32b api info ====="
date
hostname
echo "model_path=$QWEN32B_MODEL_PATH"
echo "served_model=$QWEN32B_SERVED_MODEL"
echo "url=http://$(hostname -I | awk '{print $1}'):${QWEN32B_PORT}/v1"
nvidia-smi

exec singularity exec --nv \
  --bind /share:/share \
  --env PATH=/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --env GLOO_SOCKET_IFNAME=lo \
  --env NCCL_SOCKET_IFNAME=lo \
  --env VLLM_ENABLE_CUDA_COMPATIBILITY=1 \
  --env HF_HOME="$HF_HOME" \
  --env http_proxy="${http_proxy:-}" \
  --env https_proxy="${https_proxy:-}" \
  --env HTTP_PROXY="${HTTP_PROXY:-}" \
  --env HTTPS_PROXY="${HTTPS_PROXY:-}" \
  --env no_proxy="${no_proxy:-127.0.0.1,localhost,192.168.10.0/24,172.16.0.0/12}" \
  --env NO_PROXY="${NO_PROXY:-127.0.0.1,localhost,192.168.10.0/24,172.16.0.0/12}" \
  "$VLLM_SIF" \
  /usr/local/bin/vllm serve "$QWEN32B_MODEL_PATH" \
    --served-model-name "$QWEN32B_SERVED_MODEL" \
    --trust-remote-code \
    --host "$QWEN32B_HOST" \
    --port "$QWEN32B_PORT" \
    --dtype bfloat16 \
    --gpu-memory-utilization "$QWEN32B_GPU_MEMORY_UTILIZATION" \
    --max-model-len "$QWEN32B_MAX_MODEL_LEN" \
    --max-num-seqs "$QWEN32B_MAX_NUM_SEQS" \
    --enable-prefix-caching \
    $QWEN32B_EXTRA_ARGS
