#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J pa5k_eval50x2
#SBATCH -n 24
#SBATCH -N 1
#SBATCH -G 3
#SBATCH -o slurm_logs/%j.pa5k_eval50x2.out
#SBATCH -e slurm_logs/%j.pa5k_eval50x2.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs opensearch_vl/outputs

module load singularity/4.0.2
source /share/app_share/install/Miniconda3/etc/profile.d/conda.sh
conda activate opensearch-vl-teacher

source .opensearch-vl-online.env

export TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-/share/home/kongwt5/.cache/huggingface}
export CHECKPOINT=${CHECKPOINT:-/share/home/kongwt5/projects/OpenSearch-VL-main/SFT/saves/qwen3_vl_8b/full/plan_action_5k_sft_4a800_8epoch_bs256}
export EVAL_ROOT=${EVAL_ROOT:-/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/outputs/plan_action_5k_eval50_sharded}
export SHARD_COUNT=${SHARD_COUNT:-2}
export ONLINE_INTERACTION_MODE=${ONLINE_INTERACTION_MODE:-true}
export INFER_STOP_AFTER_ACTION=${INFER_STOP_AFTER_ACTION:-true}
export INFER_MAX_TOKENS=${INFER_MAX_TOKENS:-4096}

# Generate trajectories on a deterministic random 50% subset.
export INFER_SAMPLE_FRACTION=${INFER_SAMPLE_FRACTION:-0.5}
export INFER_SAMPLE_SEED=${INFER_SAMPLE_SEED:-20260706}

# Judge all generated trajectories after merging shards. Avoid sampling twice.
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

BC1_DATA="/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/bc_vl/bc_vl_level1_opensearch.parquet"
BC2_DATA="/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/bc_vl/bc_vl_level2_opensearch.parquet"
VDR_DATA="/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/vdr/vdr_testmini_opensearch.parquet"
VDR_ANSWER="/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/vdr/vdr_testmini.parquet"

echo "===== job info ====="
date
hostname
pwd
echo "CHECKPOINT=$CHECKPOINT"
echo "EVAL_ROOT=$EVAL_ROOT"
echo "SHARD_COUNT=$SHARD_COUNT"
echo "ONLINE_INTERACTION_MODE=$ONLINE_INTERACTION_MODE"
echo "INFER_STOP_AFTER_ACTION=$INFER_STOP_AFTER_ACTION"
echo "INFER_MAX_TOKENS=$INFER_MAX_TOKENS"
echo "INFER_SAMPLE_FRACTION=$INFER_SAMPLE_FRACTION"
echo "INFER_SAMPLE_SEED=$INFER_SAMPLE_SEED"
nvidia-smi

rm -rf "$EVAL_ROOT"
mkdir -p "$EVAL_ROOT/shards" "$EVAL_ROOT/merged"

echo "===== start Jina-only mihomo proxy ====="
bash scripts/start_jina_mihomo_proxy.sh

echo "===== start Qwen3-32B OpenAI-compatible service on GPU 0 ====="
CUDA_VISIBLE_DEVICES=0 bash scripts/run_qwen32b_openai_server_a800.sbatch &
QWEN_PID=$!
PIDS=("$QWEN_PID")
trap 'for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done' EXIT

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

shard_range() {
  local total="$1"
  local shard="$2"
  local nshards="$3"
  local base=$((total / nshards))
  local rem=$((total % nshards))
  local start limit
  if (( shard < rem )); then
    limit=$((base + 1))
    start=$((shard * limit))
  else
    limit=$base
    start=$((rem * (base + 1) + (shard - rem) * base))
  fi
  echo "$start $limit"
}

run_infer_slice() {
  local label="$1"
  local data_path="$2"
  local total_after_sample="$3"
  local shard="$4"
  local gpu="$5"
  local range start limit out_dir
  range="$(shard_range "$total_after_sample" "$shard" "$SHARD_COUNT")"
  start="${range%% *}"
  limit="${range##* }"
  out_dir="$EVAL_ROOT/shards/${label}_shard${shard}"

  echo "===== shard ${shard} gpu ${gpu}: ${label} start=${start} limit=${limit} ====="
  mkdir -p "$out_dir"
  (
    cd opensearch_vl
    CUDA_VISIBLE_DEVICES="$gpu" \
    MODEL=8b \
    GPUS=0 \
    DATASET=test \
    DATA_PATH="$data_path" \
    OUTPUT_DIR="$out_dir" \
    CHECKPOINT="$CHECKPOINT" \
    START="$start" \
    LIMIT="$limit" \
    INFER_SAMPLE_FRACTION="$INFER_SAMPLE_FRACTION" \
    INFER_SAMPLE_SEED="$INFER_SAMPLE_SEED" \
    INFER_STOP_AFTER_ACTION="$INFER_STOP_AFTER_ACTION" \
    INFER_MAX_TOKENS="$INFER_MAX_TOKENS" \
    ONLINE_INTERACTION_MODE="$ONLINE_INTERACTION_MODE" \
    QWEN_API_BASE="$QWEN_API_BASE" \
    QWEN_MODEL_NAME="$QWEN_MODEL_NAME" \
    bash run_infer.sh
  )
  echo "trajectory_count_${label}_shard${shard}=$(find "$out_dir" -name '*_trajectory.json' | wc -l)"
}

run_worker() {
  local shard="$1"
  local gpu="$2"
  run_infer_slice "bc_vl_level1" "$BC1_DATA" 100 "$shard" "$gpu"
  run_infer_slice "bc_vl_level2" "$BC2_DATA" 100 "$shard" "$gpu"
  run_infer_slice "vdr" "$VDR_DATA" 250 "$shard" "$gpu"
}

echo "===== launch ${SHARD_COUNT} inference workers on GPUs 1-2 ====="
for shard in $(seq 0 $((SHARD_COUNT - 1))); do
  gpu=$((shard + 1))
  run_worker "$shard" "$gpu" >"$EVAL_ROOT/shards/worker${shard}.out" 2>"$EVAL_ROOT/shards/worker${shard}.err" &
  PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]:1}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "At least one inference worker failed. See $EVAL_ROOT/shards/worker*.err" >&2
  exit 1
fi

echo "===== merge shard trajectories ====="
for label in bc_vl_level1 bc_vl_level2 vdr; do
  merged="$EVAL_ROOT/merged/$label"
  mkdir -p "$merged"
  find "$EVAL_ROOT/shards" -path "*${label}_shard*" -name '*_trajectory.json' -exec cp -n {} "$merged/" \;
  echo "merged_count_${label}=$(find "$merged" -name '*_trajectory.json' | wc -l)"
done

echo "===== run Qwen judge on merged trajectories ====="
(
  cd opensearch_vl
  export TRAJ_BC_VL_LEVEL1="$EVAL_ROOT/merged/bc_vl_level1"
  export TRAJ_BC_VL_LEVEL2="$EVAL_ROOT/merged/bc_vl_level2"
  export TRAJ_VDR_PRIMARY="$EVAL_ROOT/merged/vdr"
  export VDR_ANSWER_PARQUET="$VDR_ANSWER"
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
find "$EVAL_ROOT/merged" -maxdepth 2 -name 'eval_report_*.json' -print -exec cat {} \;
date
