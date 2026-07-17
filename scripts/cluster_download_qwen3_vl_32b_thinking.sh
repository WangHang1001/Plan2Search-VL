#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3-VL-32B-Thinking}"
MODEL_DIR="${MODEL_DIR:-${REPO_ROOT}/model/Qwen3-VL-32B-Thinking}"
MAX_WORKERS="${MAX_WORKERS:-4}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-50}"

export MODEL_REPO
export MODEL_DIR
export MAX_WORKERS
export MAX_ATTEMPTS
export http_proxy="${http_proxy:-http://192.168.10.22:3128}"
export https_proxy="${https_proxy:-http://192.168.10.22:3128}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"

mkdir -p "${MODEL_DIR}"

python3 - <<'PY'
import os
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

repo_id = os.environ["MODEL_REPO"]
local_dir = Path(os.environ["MODEL_DIR"]).expanduser().resolve()
max_workers = int(os.environ.get("MAX_WORKERS", "4"))
max_attempts = int(os.environ.get("MAX_ATTEMPTS", "50"))

print(f"[start] repo={repo_id}", flush=True)
print(f"[target] {local_dir}", flush=True)

for attempt in range(1, max_attempts + 1):
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            max_workers=max_workers,
        )
        print(f"[done] {repo_id} is ready under: {local_dir}", flush=True)
        sys.exit(0)
    except Exception as exc:
        print(f"[retry] attempt {attempt}/{max_attempts} failed: {type(exc).__name__}: {exc}", flush=True)
        if attempt == max_attempts:
            raise
        time.sleep(min(60, 10 + attempt))
PY
