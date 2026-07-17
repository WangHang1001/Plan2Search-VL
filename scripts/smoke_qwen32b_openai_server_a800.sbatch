#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J qwen32b_smoke
#SBATCH -n 8
#SBATCH -G 1
#SBATCH -t 00:30:00
#SBATCH -o slurm_logs/%j.qwen32b_smoke.out
#SBATCH -e slurm_logs/%j.qwen32b_smoke.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs

export QWEN32B_HOST=${QWEN32B_HOST:-127.0.0.1}
export QWEN32B_PORT=${QWEN32B_PORT:-18082}
export QWEN32B_MAX_NUM_SEQS=${QWEN32B_MAX_NUM_SEQS:-1}
export QWEN32B_MAX_MODEL_LEN=${QWEN32B_MAX_MODEL_LEN:-8192}

bash scripts/run_qwen32b_openai_server_a800.sbatch &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "Waiting for Qwen3-32B vLLM smoke server"
python3 - <<'PY'
import os
import time
import requests

base = f"http://{os.environ['QWEN32B_HOST']}:{os.environ['QWEN32B_PORT']}/v1"
deadline = time.time() + 1500
last = ""
while time.time() < deadline:
    try:
        r = requests.get(base + "/models", timeout=5)
        if r.status_code == 200:
            print("models_ok", r.text[:300])
            break
        last = f"status={r.status_code} {r.text[:200]}"
    except Exception as exc:
        last = repr(exc)
    time.sleep(5)
else:
    raise SystemExit(f"vLLM did not become ready: {last}")

payload = {
    "model": os.environ.get("QWEN32B_SERVED_MODEL", "Qwen/Qwen3-32B"),
    "messages": [{"role": "user", "content": "Return exactly: OK"}],
    "max_tokens": 8,
    "temperature": 0,
}
r = requests.post(base + "/chat/completions", json=payload, timeout=120)
print("chat_status", r.status_code)
print("chat_body", r.text[:500])
r.raise_for_status()
print("qwen32b_smoke_ok")
PY
