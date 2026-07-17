#!/bin/bash
#SBATCH -p x86_64
#SBATCH -J ocr_smoke
#SBATCH -n 1
#SBATCH -o slurm_logs/%j.ocr_smoke.out
#SBATCH -e slurm_logs/%j.ocr_smoke.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs

export PROJECT_DIR=${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}
export VLLM_SIF=${VLLM_SIF:-/share/home/kongwt5/containers/vllm-openai-v0.11.2.sif}
export OCR_VENV=${OCR_VENV:-/share/home/kongwt5/.venvs/opensearch-vl-layout-ocr-sif}
export LAYOUT_SERVER_HOST=${LAYOUT_SERVER_HOST:-127.0.0.1}
export LAYOUT_SERVER_PORT=${LAYOUT_SERVER_PORT:-18080}
export LAYOUT_BACKEND=${LAYOUT_BACKEND:-ocr}
export no_proxy=127.0.0.1,localhost,192.168.0.0/16,172.16.0.0/12
export NO_PROXY="$no_proxy"

echo "===== setup runtime ====="
bash scripts/setup_layout_parsing_singularity_env.sh

echo "===== start server ====="
bash scripts/run_layout_parsing_server_singularity.sh > logs/layout_parsing_server_smoke.log 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

echo "===== wait for health ====="
python - <<'PY'
import os
import time
import requests

url = f"http://{os.environ['LAYOUT_SERVER_HOST']}:{os.environ['LAYOUT_SERVER_PORT']}/health"
deadline = time.time() + 600
last = None
while time.time() < deadline:
    try:
        r = requests.get(url, timeout=5)
        print(r.status_code, r.text[:200])
        if r.status_code == 200:
            raise SystemExit(0)
        last = r.text[:200]
    except Exception as exc:
        last = repr(exc)
    time.sleep(5)
print("health check failed", last)
raise SystemExit(3)
PY

echo "===== post test image ====="
python - <<'PY'
import base64
import io
import json
import os

import requests
from PIL import Image, ImageDraw

img = Image.new("RGB", (640, 180), "white")
draw = ImageDraw.Draw(img)
draw.text((30, 60), "OpenSearch VL OCR smoke test", fill="black")
buf = io.BytesIO()
img.save(buf, format="PNG")

url = f"http://{os.environ['LAYOUT_SERVER_HOST']}:{os.environ['LAYOUT_SERVER_PORT']}/"
payload = {
    "file": base64.b64encode(buf.getvalue()).decode("ascii"),
    "fileType": 1,
    "useDocOrientationClassify": False,
    "useDocUnwarping": False,
    "useChartRecognition": False,
}
r = requests.post(url, json=payload, timeout=180)
print("status", r.status_code)
print(r.text[:2000])
r.raise_for_status()
data = r.json()
blocks = data["result"]["layoutParsingResults"][0]["prunedResult"]["parsing_res_list"]
print("blocks", len(blocks))
if not blocks:
    raise SystemExit("no OCR blocks returned")
print(json.dumps(blocks[:3], ensure_ascii=False, indent=2))
PY

echo "===== done ====="
date
