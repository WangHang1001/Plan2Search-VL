#!/bin/bash
set -euo pipefail

# Pull a vLLM OpenAI server image as a Singularity SIF on the cluster.
# This avoids installing newer vLLM wheels into the host/conda environment,
# which can fail on older host glibc platforms.

module load singularity/4.0.2

export http_proxy=${http_proxy:-http://192.168.10.22:3128}
export https_proxy=${https_proxy:-http://192.168.10.22:3128}
export no_proxy=${no_proxy:-127.0.0.1,localhost,192.168.0.0/16,172.16.0.0/12}
export HTTP_PROXY=${HTTP_PROXY:-$http_proxy}
export HTTPS_PROXY=${HTTPS_PROXY:-$https_proxy}
export NO_PROXY=${NO_PROXY:-$no_proxy}

IMAGE_TAG=${VLLM_IMAGE_TAG:-v0.11.2}
IMAGE_URI=${VLLM_IMAGE_URI:-docker://vllm/vllm-openai:${IMAGE_TAG}}
CONTAINER_DIR=${CONTAINER_DIR:-/share/home/kongwt5/containers}
SIF_PATH=${VLLM_SIF:-${CONTAINER_DIR}/vllm-openai-${IMAGE_TAG}.sif}

mkdir -p "$CONTAINER_DIR"

echo "===== singularity ====="
singularity --version
echo "===== pull image ====="
echo "image: $IMAGE_URI"
echo "sif:   $SIF_PATH"
singularity pull --force "$SIF_PATH" "$IMAGE_URI"

echo "===== verify image ====="
singularity sif list "$SIF_PATH"

if [[ "${VERIFY_SIF_RUNTIME:-0}" == "1" ]]; then
  singularity exec \
    --env PATH=/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    "$SIF_PATH" \
    /usr/bin/python3 - <<'PY'
import sys
import vllm

print("python", sys.version)
print("vllm", getattr(vllm, "__version__", "unknown"))
PY
else
  echo "Runtime verification skipped. On this cluster, run it inside a Slurm job if management nodes disable user namespaces."
fi

echo "done: $SIF_PATH"
