#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J pa5k_vdr50
#SBATCH -n 24
#SBATCH -N 1
#SBATCH -G 2
#SBATCH -o slurm_logs/%j.pa5k_vdr50.out
#SBATCH -e slurm_logs/%j.pa5k_vdr50.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs opensearch_vl/outputs

module load singularity/4.0.2
source /share/app_share/install/Miniconda3/etc/profile.d/conda.sh
conda activate opensearch-vl-teacher

set -a
source .opensearch-vl-online.env
set +a

export TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-/share/home/kongwt5/.cache/huggingface}
export CHECKPOINT=${CHECKPOINT:-/share/home/kongwt5/projects/OpenSearch-VL-main/SFT/saves/qwen3_vl_8b/full/plan_action_5k_sft_4a800_8epoch_bs256}
export RUN_TAG=${RUN_TAG:-${SLURM_JOB_ID:-manual}}
export EVAL_ROOT=${EVAL_ROOT:-/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/outputs/plan_action_5k_eval_vdr50_cos7d_${RUN_TAG}}
export SHARD_COUNT=${SHARD_COUNT:-2}
export ONLY_SHARD=${ONLY_SHARD:-${SHARD_ID:-}}
export RUN_JUDGE_AFTER_INFER=${RUN_JUDGE_AFTER_INFER:-true}
export ONLINE_INTERACTION_MODE=${ONLINE_INTERACTION_MODE:-true}
export INFER_STOP_AFTER_ACTION=${INFER_STOP_AFTER_ACTION:-true}
export INFER_MAX_TOKENS=${INFER_MAX_TOKENS:-4096}

# Generate trajectories on a deterministic random 50% subset of VDR only.
export INFER_SAMPLE_FRACTION=${INFER_SAMPLE_FRACTION:-0.5}
export INFER_SAMPLE_SEED=${INFER_SAMPLE_SEED:-20260706}
export VDR_TOTAL_AFTER_SAMPLE=${VDR_TOTAL_AFTER_SAMPLE:-250}
export BRIGHTDATA_LENS_LOCAL_MODE=${BRIGHTDATA_LENS_LOCAL_MODE:-cos_url}
export BRIGHTDATA_LENS_MODE=${BRIGHTDATA_LENS_MODE:-visual_matches}
export BRIGHTDATA_LENS_HL=""
export COS_PUBLIC_READ=true

# Judge all generated trajectories after merging shards. Avoid sampling twice.
export EVAL_SAMPLE_FRACTION=1.0
export EVAL_SAMPLE_SEED=${EVAL_SAMPLE_SEED:-20260706}
export JUDGE_BACKEND=qwen

# OpenRouter Qwen3-32B service for webpage/image-search summarization and judge.
export QWEN_API_BASE=${QWEN_API_BASE:-https://openrouter.ai/api/v1}
export QWEN_MODEL_NAME=${QWEN_MODEL_NAME:-qwen/qwen3-32b}
export QWEN_API_KEY=${QWEN_API_KEY:-${OPENROUTER_API_KEY:-}}
export QWEN_EXTRA_BODY_ENABLED=${QWEN_EXTRA_BODY_ENABLED:-false}
export QWEN_JUDGE_API_BASE="$QWEN_API_BASE"
export QWEN_JUDGE_MODEL_NAME="$QWEN_MODEL_NAME"
export QWEN_JUDGE_API_KEY=${QWEN_JUDGE_API_KEY:-$QWEN_API_KEY}
export QWEN_JUDGE_EXTRA_BODY_ENABLED=${QWEN_JUDGE_EXTRA_BODY_ENABLED:-false}

VDR_DATA="/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/vdr/vdr_testmini_opensearch.parquet"
VDR_ANSWER="/share/home/kongwt5/projects/OpenSearch-VL-main/opensearch_vl/benchmarks/vdr/vdr_testmini.parquet"

echo "===== job info ====="
date
hostname
pwd
echo "CHECKPOINT=$CHECKPOINT"
echo "EVAL_ROOT=$EVAL_ROOT"
echo "SHARD_COUNT=$SHARD_COUNT"
echo "ONLY_SHARD=${ONLY_SHARD:-all}"
echo "RUN_JUDGE_AFTER_INFER=$RUN_JUDGE_AFTER_INFER"
echo "ONLINE_INTERACTION_MODE=$ONLINE_INTERACTION_MODE"
echo "INFER_STOP_AFTER_ACTION=$INFER_STOP_AFTER_ACTION"
echo "INFER_MAX_TOKENS=$INFER_MAX_TOKENS"
echo "INFER_SAMPLE_FRACTION=$INFER_SAMPLE_FRACTION"
echo "INFER_SAMPLE_SEED=$INFER_SAMPLE_SEED"
echo "VDR_TOTAL_AFTER_SAMPLE=$VDR_TOTAL_AFTER_SAMPLE"
echo "COS_SIGNED_URL_EXPIRE=${COS_SIGNED_URL_EXPIRE:-unset}"
echo "QWEN_API_BASE=$QWEN_API_BASE"
echo "QWEN_MODEL_NAME=$QWEN_MODEL_NAME"
if [[ -n "${OPENROUTER_API_KEY:-}${QWEN_API_KEY:-}" ]]; then
  echo "OPENROUTER_API_KEY_SET=yes"
else
  echo "OPENROUTER_API_KEY_SET=no"
fi
nvidia-smi

if [[ -e "$EVAL_ROOT" && -z "$ONLY_SHARD" ]]; then
  echo "EVAL_ROOT already exists: $EVAL_ROOT" >&2
  echo "Set a new RUN_TAG/EVAL_ROOT or remove it explicitly." >&2
  exit 1
fi
mkdir -p "$EVAL_ROOT/shards" "$EVAL_ROOT/merged"

echo "===== start Jina-only mihomo proxy ====="
if [[ -n "$ONLY_SHARD" ]]; then
  export MIHOMO_MIXED_PORT=${MIHOMO_MIXED_PORT:-$((17890 + ONLY_SHARD * 10))}
else
  export MIHOMO_MIXED_PORT=${MIHOMO_MIXED_PORT:-17890}
fi
export MIHOMO_SOCKS_PORT=${MIHOMO_SOCKS_PORT:-$((MIHOMO_MIXED_PORT + 1))}
export MIHOMO_CONTROLLER_PORT=${MIHOMO_CONTROLLER_PORT:-$((19090 + ${ONLY_SHARD:-0} * 10))}
export JINA_HTTP_PROXY="http://127.0.0.1:${MIHOMO_MIXED_PORT}"
export JINA_HTTPS_PROXY="$JINA_HTTP_PROXY"
export BRIGHTDATA_PREPROXY_SOCKS_HOST=127.0.0.1
export BRIGHTDATA_PREPROXY_SOCKS_PORT="$MIHOMO_SOCKS_PORT"
export BRIGHTDATA_PROXY_VERIFY_SSL=${BRIGHTDATA_PROXY_VERIFY_SSL:-false}
bash scripts/start_jina_mihomo_proxy.sh

PIDS=()
WORKER_PIDS=()
trap 'for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done' EXIT

echo "===== start local layout/OCR service ====="
export LAYOUT_SERVER_HOST=${LAYOUT_SERVER_HOST:-127.0.0.1}
if [[ -n "$ONLY_SHARD" ]]; then
  export LAYOUT_SERVER_PORT=${LAYOUT_SERVER_PORT:-$((18081 + ONLY_SHARD))}
else
  export LAYOUT_SERVER_PORT=${LAYOUT_SERVER_PORT:-18081}
fi
export LAYOUT_BACKEND=${LAYOUT_BACKEND:-ocr}
export LAYOUT_PARSING_API_URL="http://${LAYOUT_SERVER_HOST}:${LAYOUT_SERVER_PORT}/"
export LAYOUT_PARSING_TIMEOUT=${LAYOUT_PARSING_TIMEOUT:-300}
LAYOUT_LOG="$EVAL_ROOT/layout_parsing_server${ONLY_SHARD:+_shard${ONLY_SHARD}}.log"
bash scripts/run_layout_parsing_server_singularity.sh >"$LAYOUT_LOG" 2>&1 &
LAYOUT_PID=$!
PIDS+=("$LAYOUT_PID")

python3 - <<'PY'
import os
import time
import requests

base = os.environ["LAYOUT_PARSING_API_URL"].rstrip("/")
deadline = time.time() + 300
last = ""
while time.time() < deadline:
    try:
        r = requests.get(base + "/health", timeout=5)
        if r.status_code == 200:
            print("layout_service_ready", r.text[:300], flush=True)
            raise SystemExit(0)
        last = f"status={r.status_code} body={r.text[:200]}"
    except Exception as exc:
        last = repr(exc)
    time.sleep(5)
raise SystemExit(f"Layout service did not become ready: {last}")
PY

echo "===== layout/OCR smoke test ====="
python3 - <<'PY'
import time
from pathlib import Path
from PIL import Image, ImageDraw
from opensearch_vl.opensearch_infer import search

path = Path("/tmp/opensearch_vl_layout_smoke.png")
img = Image.new("RGB", (640, 240), "white")
draw = ImageDraw.Draw(img)
draw.text((40, 60), "OpenSearch VL OCR smoke test", fill="black")
draw.text((40, 120), "This image contains readable text.", fill="black")
img.save(path)
try:
    deadline = time.time() + 900
    attempt = 0
    last_error = ""
    while time.time() < deadline:
        attempt += 1
        result = search.layout_parsing(str(path))
        error = result.get("error")
        rec_texts = result.get("rec_texts") or []
        print("layout_smoke_attempt", attempt, flush=True)
        print("layout_smoke_error", error, flush=True)
        print("layout_smoke_rec_texts", len(rec_texts), flush=True)
        if not error:
            raise SystemExit(0)
        last_error = str(error)
        time.sleep(15)
    raise SystemExit(f"Layout smoke failed after warmup retries: {last_error}")
finally:
    path.unlink(missing_ok=True)
PY

echo "===== OpenRouter Qwen smoke test ====="
python3 - <<'PY'
import os
import requests

base = os.environ["QWEN_API_BASE"].rstrip("/")
api_key = os.environ.get("QWEN_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")
if not api_key:
    raise SystemExit("OPENROUTER_API_KEY/QWEN_API_KEY is not configured")
headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
if os.environ.get("QWEN_APP_TITLE"):
    headers["X-Title"] = os.environ["QWEN_APP_TITLE"]
if os.environ.get("QWEN_HTTP_REFERER"):
    headers["HTTP-Referer"] = os.environ["QWEN_HTTP_REFERER"]
payload = {
    "model": os.environ.get("QWEN_MODEL_NAME", "qwen/qwen3-32b"),
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 8,
    "temperature": 0,
}
r = requests.post(base + "/chat/completions", headers=headers, json=payload, timeout=60)
print("openrouter_qwen_status", r.status_code, flush=True)
if r.status_code != 200:
    raise SystemExit(f"OpenRouter Qwen smoke failed: {r.status_code} {r.text[:300]}")
print("openrouter_qwen_smoke_ok", flush=True)
PY

echo "===== COS smoke test ====="
python3 - <<'PY'
from PIL import Image
from opensearch_vl.opensearch_infer import cos_upload, config
import requests

print("cos_signed_url_expire", config.COS_SIGNED_URL_EXPIRE, flush=True)
img = Image.new("RGB", (2, 2), (0, 128, 255))
url = cos_upload.upload_pil_image(img, "vdr50_cos_smoke", 1, 0, "test")
if not url:
    raise SystemExit("COS smoke upload returned no URL")
r = requests.get(url, timeout=30)
print("cos_smoke_get_status", r.status_code, r.headers.get("content-type"), flush=True)
if r.status_code != 200:
    raise SystemExit(f"COS smoke GET failed: {r.status_code} {r.text[:200]}")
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
  run_infer_slice "vdr" "$VDR_DATA" "$VDR_TOTAL_AFTER_SAMPLE" "$shard" "$gpu"
}

if [[ -n "$ONLY_SHARD" ]]; then
  SHARDS_TO_RUN="$ONLY_SHARD"
else
  SHARDS_TO_RUN="$(seq 0 $((SHARD_COUNT - 1)))"
fi

echo "===== launch VDR inference shard(s): ${SHARDS_TO_RUN} ====="
for shard in $SHARDS_TO_RUN; do
  if [[ -n "$ONLY_SHARD" ]]; then
    gpu=0
  else
    gpu="$shard"
  fi
  run_worker "$shard" "$gpu" >"$EVAL_ROOT/shards/worker${shard}.out" 2>"$EVAL_ROOT/shards/worker${shard}.err" &
  PIDS+=("$!")
  WORKER_PIDS+=("$!")
done

FAIL=0
for pid in "${WORKER_PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "At least one inference worker failed. See $EVAL_ROOT/shards/worker*.err" >&2
  exit 1
fi

if [[ "$RUN_JUDGE_AFTER_INFER" != "true" ]]; then
  echo "RUN_JUDGE_AFTER_INFER=false; skipping merge and judge in this shard job."
  date
  exit 0
fi

echo "===== merge VDR shard trajectories ====="
merged="$EVAL_ROOT/merged/vdr"
mkdir -p "$merged"
find "$EVAL_ROOT/shards" -path "*vdr_shard*" -name '*_trajectory.json' -exec cp -n {} "$merged/" \;
echo "merged_count_vdr=$(find "$merged" -name '*_trajectory.json' | wc -l)"

echo "===== run Qwen judge on merged VDR trajectories ====="
(
  cd opensearch_vl
  export TRAJ_BC_VL_LEVEL1=""
  export TRAJ_BC_VL_LEVEL2=""
  export TRAJ_HLE=""
  export TRAJ_VDR_PRIMARY="$EVAL_ROOT/merged/vdr"
  export TRAJ_VDR_SECONDARY=""
  export VDR_ANSWER_PARQUET="$VDR_ANSWER"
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
