#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J plan_vllm
#SBATCH -n 8
#SBATCH -G 1
#SBATCH -o slurm_logs/%j.plan_vllm.out
#SBATCH -e slurm_logs/%j.plan_vllm.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs

module load cuda/12.1.0 2>/dev/null || true
source /share/app_share/install/Miniconda3/etc/profile.d/conda.sh
conda activate opensearch-vl-teacher
source .env.teacher

export TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-/share/home/kongwt5/.cache/huggingface}

# Recommended defaults for one A800 80GB with a 32B BF16 model and long SFT trajectories.
# Increase PLAN_WORKERS/VLLM_MAX_NUM_SEQS to 4 only after a 100-sample smoke test is stable.
export VLLM_HOST=${VLLM_HOST:-127.0.0.1}
export VLLM_PORT=${VLLM_PORT:-8000}
export VLLM_MODEL_NAME=${VLLM_MODEL_NAME:-Qwen/Qwen3-VL-32B-Thinking}
export VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.92}
export VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-24576}
export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-2}
export PLAN_WORKERS=${PLAN_WORKERS:-2}
export PLAN_MAX_NEW_TOKENS=${PLAN_MAX_NEW_TOKENS:-1024}
export PLAN_OUTPUT_ROOT=${PLAN_OUTPUT_ROOT:-SFT/data_with_plans_vllm}
export PLAN_SUBSETS=${PLAN_SUBSETS:-new_fvqa palace WebQA new_livevqa wikiart wiki_en wiki_zh}
export PLAN_EXTRA_ARGS=${PLAN_EXTRA_ARGS:-}

echo "===== job info ====="
date
hostname
pwd
which python
python --version
nvidia-smi

python - <<'PY'
import importlib.util
import sys

if importlib.util.find_spec("vllm") is None:
    print("ERROR: vLLM is not installed in the active conda environment.", file=sys.stderr)
    print("Install vLLM or run this script inside a vLLM-capable container/environment first.", file=sys.stderr)
    raise SystemExit(2)

import vllm
print("vllm", getattr(vllm, "__version__", "unknown"))
PY

echo "===== start vLLM server ====="
python -m vllm.entrypoints.openai.api_server \
  --model "$QWEN3VL_32B_PATH" \
  --served-model-name "$VLLM_MODEL_NAME" \
  --trust-remote-code \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  --dtype bfloat16 \
  --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
  --max-model-len "$VLLM_MAX_MODEL_LEN" \
  --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
  --enable-prefix-caching &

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
        response = httpx.get(url, timeout=5)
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
