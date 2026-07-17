#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J plan_vllm_sif
#SBATCH -n 8
#SBATCH -G 1
#SBATCH -o slurm_logs/%j.plan_vllm_sif.out
#SBATCH -e slurm_logs/%j.plan_vllm_sif.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs

module load singularity/4.0.2
source /share/app_share/install/Miniconda3/etc/profile.d/conda.sh
conda activate opensearch-vl-teacher
source .env.teacher

export TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-/share/home/kongwt5/.cache/huggingface}

# Local cluster proxy is useful for pulling images; local vLLM traffic must bypass it.
export http_proxy=${http_proxy:-http://192.168.10.22:3128}
export https_proxy=${https_proxy:-http://192.168.10.22:3128}
export no_proxy=${no_proxy:-127.0.0.1,localhost,192.168.0.0/16,172.16.0.0/12}

# Recommended starting point for one A800 80GB with Qwen3-VL-32B BF16.
# The VL model has substantial non-KV overhead in vLLM, so start with one
# sequence and raise max length / concurrency only after a smoke test is stable.
export VLLM_HOST=${VLLM_HOST:-127.0.0.1}
export VLLM_PORT=${VLLM_PORT:-8000}
export VLLM_MODEL_NAME=${VLLM_MODEL_NAME:-Qwen/Qwen3-VL-32B-Thinking}
export VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.98}
export VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-8192}
export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-1}
export VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:-}
export PLAN_WORKERS=${PLAN_WORKERS:-1}
export PLAN_MAX_NEW_TOKENS=${PLAN_MAX_NEW_TOKENS:-1024}
export PLAN_OUTPUT_ROOT=${PLAN_OUTPUT_ROOT:-SFT/data_with_plans_vllm}
export PLAN_SUBSETS=${PLAN_SUBSETS:-new_fvqa palace WebQA new_livevqa wikiart wiki_en wiki_zh}
export PLAN_EXTRA_ARGS=${PLAN_EXTRA_ARGS:-}

export VLLM_IMAGE_TAG=${VLLM_IMAGE_TAG:-v0.11.2}
export VLLM_SIF=${VLLM_SIF:-/share/home/kongwt5/containers/vllm-openai-${VLLM_IMAGE_TAG}.sif}

if [[ ! -f "$VLLM_SIF" ]]; then
  echo "ERROR: vLLM Singularity image not found: $VLLM_SIF" >&2
  echo "Run scripts/cluster_pull_vllm_singularity.sh on the management node first." >&2
  exit 2
fi

echo "===== job info ====="
date
hostname
pwd
singularity --version
which python
python --version
nvidia-smi

echo "===== verify container ====="
singularity exec --nv \
  --bind /share:/share \
  --env PATH=/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  "$VLLM_SIF" \
  /usr/bin/python3 - <<'PY'
import sys
import torch
import vllm

print("python", sys.version)
print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
print("cuda", torch.version.cuda)
print("vllm", getattr(vllm, "__version__", "unknown"))
PY

echo "===== start vLLM server in Singularity ====="
singularity exec --nv \
  --bind /share:/share \
  --env PATH=/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --env GLOO_SOCKET_IFNAME=lo \
  --env NCCL_SOCKET_IFNAME=lo \
  --env CC=gcc \
  --env VLLM_ENABLE_CUDA_COMPATIBILITY=1 \
  --env HF_HOME="$HF_HOME" \
  "$VLLM_SIF" \
  /usr/local/bin/vllm serve "$QWEN3VL_32B_PATH" \
    --served-model-name "$VLLM_MODEL_NAME" \
    --trust-remote-code \
    --host "$VLLM_HOST" \
    --port "$VLLM_PORT" \
    --dtype bfloat16 \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --max-model-len "$VLLM_MAX_MODEL_LEN" \
    --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
    --enable-prefix-caching \
    $VLLM_EXTRA_ARGS &

VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "===== wait for vLLM health ====="
python - <<'PY'
import os
import time

import httpx

url = f"http://{os.environ['VLLM_HOST']}:{os.environ['VLLM_PORT']}/v1/models"
deadline = time.time() + 1800
last_error = None
while time.time() < deadline:
    try:
        response = httpx.get(url, timeout=5, trust_env=False)
        if response.status_code == 200:
            print(response.text[:1000])
            raise SystemExit(0)
        last_error = f"status={response.status_code} body={response.text[:200]}"
    except Exception as exc:
        last_error = repr(exc)
    time.sleep(5)
print(f"vLLM server did not become ready: {last_error}", flush=True)
raise SystemExit(3)
PY

echo "===== generate grounded plans via vLLM ====="
python scripts/generate_grounded_plans.py \
  --backend vllm \
  --api-base "http://${VLLM_HOST}:${VLLM_PORT}/v1" \
  --model-name "$VLLM_MODEL_NAME" \
  --input-root SFT/data_with_actions \
  --output-root "$PLAN_OUTPUT_ROOT" \
  --subsets $PLAN_SUBSETS \
  --workers "$PLAN_WORKERS" \
  --max-new-tokens "$PLAN_MAX_NEW_TOKENS" \
  --checkpoint-every 20 \
  --resume \
  $PLAN_EXTRA_ARGS

echo "===== done ====="
date
