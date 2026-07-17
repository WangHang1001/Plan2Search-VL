#!/usr/bin/env bash
set -euo pipefail

# Prepare a PaddleOCR runtime inside the Singularity userspace. The venv lives
# on /share so it can be reused by later Slurm jobs, but it must be executed
# from the same container image that created it.

module load singularity/4.0.2

export http_proxy=${http_proxy:-http://192.168.10.22:3128}
export https_proxy=${https_proxy:-http://192.168.10.22:3128}
export HTTP_PROXY=${HTTP_PROXY:-$http_proxy}
export HTTPS_PROXY=${HTTPS_PROXY:-$https_proxy}
export no_proxy=${no_proxy:-127.0.0.1,localhost,192.168.0.0/16,172.16.0.0/12}
export NO_PROXY=${NO_PROXY:-$no_proxy}

PROJECT_DIR=${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}
VLLM_SIF=${VLLM_SIF:-/share/home/kongwt5/containers/vllm-openai-v0.11.2.sif}
OCR_VENV=${OCR_VENV:-/share/home/kongwt5/.venvs/opensearch-vl-layout-ocr-sif}

if [[ ! -f "$VLLM_SIF" ]]; then
  echo "ERROR: Singularity image not found: $VLLM_SIF" >&2
  exit 2
fi

echo "===== setup layout parsing runtime ====="
echo "project: $PROJECT_DIR"
echo "sif:     $VLLM_SIF"
echo "venv:    $OCR_VENV"
singularity --version

if [[ -x "$OCR_VENV/bin/python" ]]; then
  if singularity exec --nv \
    --bind /share:/share \
    --env OCR_VENV="$OCR_VENV" \
    --env PATH="${OCR_VENV}/bin:/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$VLLM_SIF" \
    /bin/bash -lc 'source "$OCR_VENV/bin/activate" && python - <<'"'"'PY'"'"'
import paddle
import paddleocr
import fastapi
import uvicorn

print("existing OCR runtime is ready")
print("paddle", paddle.__version__)
print("paddleocr", getattr(paddleocr, "__version__", "unknown"))
PY'; then
    echo "done: $OCR_VENV"
    exit 0
  fi
  echo "Existing OCR venv failed validation; reinstalling dependencies."
fi

singularity exec --nv \
  --bind /share:/share \
  --env http_proxy="$http_proxy" \
  --env https_proxy="$https_proxy" \
  --env HTTP_PROXY="$HTTP_PROXY" \
  --env HTTPS_PROXY="$HTTPS_PROXY" \
  --env no_proxy="$no_proxy" \
  --env NO_PROXY="$NO_PROXY" \
  --env OCR_VENV="$OCR_VENV" \
  --env PATH=/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  "$VLLM_SIF" \
  /bin/bash -lc '
    set -euo pipefail
    python3 -m venv "$OCR_VENV"
    source "$OCR_VENV/bin/activate"
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install \
      fastapi \
      uvicorn \
      requests \
      pillow \
      "numpy<2" \
      opencv-python-headless \
      paddlepaddle \
      paddleocr \
      -i https://pypi.org/simple
    python - <<'"'"'PY'"'"'
import sys
import cv2
import fastapi
import numpy
import paddle
import paddleocr

print("python", sys.version)
print("numpy", numpy.__version__)
print("cv2", cv2.__version__)
print("paddle", paddle.__version__)
print("paddleocr", getattr(paddleocr, "__version__", "unknown"))
PY
  '

echo "done: $OCR_VENV"
