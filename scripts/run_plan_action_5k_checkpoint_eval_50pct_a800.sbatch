#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J pa5k_eval50
#SBATCH -n 16
#SBATCH -G 2
#SBATCH -o slurm_logs/%j.pa5k_eval50.out
#SBATCH -e slurm_logs/%j.pa5k_eval50.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs opensearch_vl/outputs/plan_action_5k_eval50

module load singularity/4.0.2
source /share/app_share/install/Miniconda3/etc/profile.d/conda.sh
conda activate opensearch-vl-teacher

source .opensearch-vl-online.env

export TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-/share/home/kongwt5/.cache/huggingface}
export CHECKPOINT=${CHECKPOINT:-/share/home/kongwt5/projects/OpenSearch-VL-main/SFT/saves/qwen3_vl_8b/full/plan_action_5k_sft_4a800_8epoch_bs256}
export EVAL_ROOT=${EVAL_ROOT:-/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/outputs/plan_action_5k_eval50}

# Generate trajectories on a deterministic random 50% subset.
export INFER_SAMPLE_FRACTION=${INFER_SAMPLE_FRACTION:-0.5}
export INFER_SAMPLE_SEED=${INFER_SAMPLE_SEED:-20260706}

# Judge all trajectories generated above. Avoid sampling twice.
export EVAL_SAMPLE_FRACTION=1.0
export EVAL_SAMPLE_SEED=${EVAL_SAMPLE_SEED:-20260706}
export JUDGE_BACKEND=qwen

# vLLM/Qwen3-32B service for summarization and Qwen judge.
export QWEN32B_HOST=127.0.0.1
export QWEN32B_PORT=${QWEN32B_PORT:-18082}
export QWEN32B_MAX_NUM_SEQS=${QWEN32B_MAX_NUM_SEQS:-2}
export QWEN32B_MAX_MODEL_LEN=${QWEN32B_MAX_MODEL_LEN:-8192}
export QWEN_API_BASE="http://${QWEN32B_HOST}:${QWEN32B_PORT}/v1"
export QWEN_MODEL_NAME=${QWEN_MODEL_NAME:-Qwen/Qwen3-32B}
export QWEN_JUDGE_API_BASE="$QWEN_API_BASE"
export QWEN_JUDGE_MODEL_NAME="$QWEN_MODEL_NAME"

echo "===== job info ====="
date
hostname
pwd
echo "CHECKPOINT=$CHECKPOINT"
echo "EVAL_ROOT=$EVAL_ROOT"
echo "INFER_SAMPLE_FRACTION=$INFER_SAMPLE_FRACTION"
echo "INFER_SAMPLE_SEED=$INFER_SAMPLE_SEED"
nvidia-smi

echo "===== start Jina-only mihomo proxy ====="
bash scripts/start_jina_mihomo_proxy.sh

echo "===== start Qwen3-32B OpenAI-compatible service on GPU 0 ====="
CUDA_VISIBLE_DEVICES=0 bash scripts/run_qwen32b_openai_server_a800.sbatch &
QWEN_PID=$!
trap 'kill $QWEN_PID 2>/dev/null || true' EXIT

python3 - <<'PY'
import os
import time
import requests

base = os.environ["QWEN_API_BASE"].rstrip("/")
deadline = time.time() + 1800
last = ""
while time.time() < deadline:
    try:
        r = requests.get(base + "/models", timeout=5)
        if r.status_code == 200:
            print("qwen_service_ready", r.text[:500], flush=True)
            raise SystemExit(0)
        last = f"status={r.status_code} body={r.text[:200]}"
    except Exception as exc:
        last = repr(exc)
    time.sleep(5)
raise SystemExit(f"Qwen service did not become ready: {last}")
PY

run_infer_one() {
  local label="$1"
  local data_path="$2"
  local out_dir="$3"
  echo "===== run inference: ${label} ====="
  rm -rf "$out_dir"
  mkdir -p "$out_dir"
  (
    cd opensearch_vl
    CUDA_VISIBLE_DEVICES=1 \
    MODEL=8b \
    GPUS=0 \
    DATASET=test \
    DATA_PATH="$data_path" \
    OUTPUT_DIR="$out_dir" \
    CHECKPOINT="$CHECKPOINT" \
    INFER_SAMPLE_FRACTION="$INFER_SAMPLE_FRACTION" \
    INFER_SAMPLE_SEED="$INFER_SAMPLE_SEED" \
    QWEN_API_BASE="$QWEN_API_BASE" \
    QWEN_MODEL_NAME="$QWEN_MODEL_NAME" \
    bash run_infer.sh
  )
  echo "trajectory_count_${label}=$(find "$out_dir" -name '*_trajectory.json' | wc -l)"
}

run_infer_one \
  "bc_vl_level1" \
  "/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/bc_vl/bc_vl_level1_opensearch.parquet" \
  "$EVAL_ROOT/bc_vl_level1"

run_infer_one \
  "bc_vl_level2" \
  "/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/bc_vl/bc_vl_level2_opensearch.parquet" \
  "$EVAL_ROOT/bc_vl_level2"

run_infer_one \
  "vdr" \
  "/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/vdr/vdr_testmini_opensearch.parquet" \
  "$EVAL_ROOT/vdr"

echo "===== run Qwen judge on generated trajectories ====="
(
  cd opensearch_vl
  export TRAJ_BC_VL_LEVEL1="$EVAL_ROOT/bc_vl_level1"
  export TRAJ_BC_VL_LEVEL2="$EVAL_ROOT/bc_vl_level2"
  export TRAJ_VDR_PRIMARY="$EVAL_ROOT/vdr"
  export VDR_ANSWER_PARQUET="/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/vdr/vdr_testmini.parquet"
  export TRAJ_HLE=""
  export TRAJ_VDR_SECONDARY=""
  export WORKERS=${WORKERS:-8}
  export LIMIT=0
  export EVAL_SAMPLE_FRACTION=1.0
  export JUDGE_BACKEND=qwen
  export QWEN_JUDGE_API_BASE="$QWEN_API_BASE"
  export QWEN_JUDGE_MODEL_NAME="$QWEN_MODEL_NAME"
  bash run_eval.sh --workers "$WORKERS"
)

echo "===== final reports ====="
find "$EVAL_ROOT" -name 'eval_report_*.json' -maxdepth 3 -print -exec cat {} \;
date
