#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONDA_ENV="${CONDA_ENV:-opensearch-vl-teacher}"
HOST="${LAYOUT_SERVER_HOST:-127.0.0.1}"
PORT="${LAYOUT_SERVER_PORT:-18080}"

if [[ -f /share/app_share/install/Miniconda3/etc/profile.d/conda.sh ]]; then
  # Cluster conda installation.
  # shellcheck disable=SC1091
  source /share/app_share/install/Miniconda3/etc/profile.d/conda.sh
elif command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1090
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
else
  echo "conda is required to start the layout parsing server" >&2
  exit 1
fi

conda activate "${CONDA_ENV}"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/opensearch_vl:${PYTHONPATH:-}"
export LAYOUT_BACKEND="${LAYOUT_BACKEND:-ppstructure}"

echo "Starting layout parsing server"
echo "  project: ${PROJECT_DIR}"
echo "  env:     ${CONDA_ENV}"
echo "  url:     http://${HOST}:${PORT}/"
echo "  backend: ${LAYOUT_BACKEND}"

exec python -m uvicorn layout_parsing_server:app \
  --app-dir "${PROJECT_DIR}/opensearch_vl" \
  --host "${HOST}" \
  --port "${PORT}" \
  --workers 1
