#!/usr/bin/env bash
set -euo pipefail

# Start the OpenSearch-VL-compatible layout parsing HTTP service inside the
# Singularity userspace. Run this inside a Slurm job on the same node as the
# agent/evaluation process, then set:
#   LAYOUT_PARSING_API_URL=http://127.0.0.1:${LAYOUT_SERVER_PORT:-18080}/

module load singularity/4.0.2

PROJECT_DIR=${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}
VLLM_SIF=${VLLM_SIF:-/share/home/kongwt5/containers/vllm-openai-v0.11.2.sif}
OCR_VENV=${OCR_VENV:-/share/home/kongwt5/.venvs/opensearch-vl-layout-ocr-sif}
HOST=${LAYOUT_SERVER_HOST:-127.0.0.1}
PORT=${LAYOUT_SERVER_PORT:-18080}

export http_proxy=${http_proxy:-http://192.168.10.22:3128}
export https_proxy=${https_proxy:-http://192.168.10.22:3128}
export HTTP_PROXY=${HTTP_PROXY:-$http_proxy}
export HTTPS_PROXY=${HTTPS_PROXY:-$https_proxy}
export no_proxy=${no_proxy:-127.0.0.1,localhost,192.168.0.0/16,172.16.0.0/12}
export NO_PROXY=${NO_PROXY:-$no_proxy}
export PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=${PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT:-0}
export FLAGS_use_mkldnn=${FLAGS_use_mkldnn:-false}

if [[ ! -x "$OCR_VENV/bin/python" ]]; then
  echo "ERROR: OCR venv is not ready: $OCR_VENV" >&2
  echo "Run scripts/setup_layout_parsing_singularity_env.sh in Slurm first." >&2
  exit 2
fi

echo "Starting layout parsing server in Singularity"
echo "  project: $PROJECT_DIR"
echo "  sif:     $VLLM_SIF"
echo "  venv:    $OCR_VENV"
echo "  url:     http://${HOST}:${PORT}/"
echo "  backend: ${LAYOUT_BACKEND:-ppstructure}"

exec singularity exec --nv \
  --bind /share:/share \
  --env http_proxy="$http_proxy" \
  --env https_proxy="$https_proxy" \
  --env HTTP_PROXY="$HTTP_PROXY" \
  --env HTTPS_PROXY="$HTTPS_PROXY" \
  --env no_proxy="$no_proxy" \
  --env NO_PROXY="$NO_PROXY" \
  --env PROJECT_DIR="$PROJECT_DIR" \
  --env OCR_VENV="$OCR_VENV" \
  --env LAYOUT_BACKEND="${LAYOUT_BACKEND:-ppstructure}" \
  --env LAYOUT_OCR_LANG="${LAYOUT_OCR_LANG:-en}" \
  --env LAYOUT_SERVER_HOST="$HOST" \
  --env LAYOUT_SERVER_PORT="$PORT" \
  --env LAYOUT_PARSING_TOKEN="${LAYOUT_PARSING_TOKEN:-}" \
  --env PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT="$PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT" \
  --env FLAGS_use_mkldnn="$FLAGS_use_mkldnn" \
  --env PYTHONPATH="${PROJECT_DIR}/opensearch_vl:${PYTHONPATH:-}" \
  --env PATH="${OCR_VENV}/bin:/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  "$VLLM_SIF" \
  /bin/bash -lc '
    set -euo pipefail
    source "$OCR_VENV/bin/activate"
    cd "$PROJECT_DIR"
    exec python -m uvicorn layout_parsing_server:app \
      --app-dir "$PROJECT_DIR/opensearch_vl" \
      --host "$LAYOUT_SERVER_HOST" \
      --port "$LAYOUT_SERVER_PORT" \
      --workers 1
  '
