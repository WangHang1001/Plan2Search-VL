#!/bin/bash
#SBATCH -J pa5k_1a800_time
#SBATCH -p gpu_ai
#SBATCH -N 1
#SBATCH -G 1
#SBATCH --cpus-per-task=16
#SBATCH --time=1-00:00:00
#SBATCH -o logs/plan_action_5k_single_a800_epoch_time_%j.out
#SBATCH -e logs/plan_action_5k_single_a800_epoch_time_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}"
CONDA_ENV="${CONDA_ENV:-opensearch-vl-sft}"
BASE_YAML="${BASE_YAML:-examples/agentic_full/qwen3_vl_full_sft_8b_plan_action_5k_single_a800_epoch_time.yaml}"
RUN_YAML="${RUN_YAML:-examples/agentic_full/_runtime_plan_action_5k_single_a800_${SLURM_JOB_ID}.yaml}"

# Tune these to use more A800 memory. Keep GLOBAL_BATCH=256 to preserve the
# existing 8-GPU config's effective batch size.
GLOBAL_BATCH="${GLOBAL_BATCH:-256}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-$((GLOBAL_BATCH / PER_DEVICE_TRAIN_BATCH_SIZE))}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1.0}"
MAX_STEPS="${MAX_STEPS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-saves/qwen3_vl_8b/full/plan_action_5k_sft_single_a800_b${PER_DEVICE_TRAIN_BATCH_SIZE}_epoch_time}"
DATASET_SIZE="${DATASET_SIZE:-5000}"
USE_RAY_MODE="${USE_RAY_MODE:-0}"

if (( GLOBAL_BATCH % PER_DEVICE_TRAIN_BATCH_SIZE != 0 )); then
  echo "GLOBAL_BATCH=${GLOBAL_BATCH} must be divisible by PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE}" >&2
  exit 2
fi

mkdir -p "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}/SFT"

if [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]; then
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/share/app_share/install/Miniconda3/etc/profile.d/conda.sh" ]; then
  source "/share/app_share/install/Miniconda3/etc/profile.d/conda.sh"
else
  source ~/.bashrc
fi

if ! conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
  echo "Conda env '${CONDA_ENV}' was not found." >&2
  exit 2
fi

conda activate "${CONDA_ENV}"

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export DISABLE_VERSION_CHECK=1
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${PROJECT_DIR}/.cache/huggingface/datasets}"
export WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false

python - <<PY
from pathlib import Path

base = Path("${BASE_YAML}")
out = Path("${RUN_YAML}")
text = base.read_text(encoding="utf-8")
replacements = {
    "per_device_train_batch_size: 1": "per_device_train_batch_size: ${PER_DEVICE_TRAIN_BATCH_SIZE}",
    "gradient_accumulation_steps: 256": "gradient_accumulation_steps: ${GRADIENT_ACCUMULATION_STEPS}",
    "num_train_epochs: 1.0": "num_train_epochs: ${NUM_TRAIN_EPOCHS}",
    "output_dir: saves/qwen3_vl_8b/full/plan_action_5k_sft_single_a800_epoch_time": "output_dir: ${OUTPUT_DIR}",
}
for src, dst in replacements.items():
    if src not in text:
        raise SystemExit(f"missing YAML entry to replace: {src}")
    text = text.replace(src, dst)
max_steps = "${MAX_STEPS}".strip()
if max_steps:
    text += f"\nmax_steps: {max_steps}\n"
if "${USE_RAY_MODE}" != "1":
    ray_start = text.find("\n### ray\n")
    train_start = text.find("\n### train\n")
    if ray_start != -1 and train_start != -1 and ray_start < train_start:
        text = text[:ray_start] + text[train_start:]
out.write_text(text, encoding="utf-8")
print(out)
PY

echo "===== timing config ====="
date
hostname
echo "PROJECT_DIR=${PROJECT_DIR}"
echo "CONDA_ENV=${CONDA_ENV}"
echo "RUN_YAML=${RUN_YAML}"
echo "GLOBAL_BATCH=${GLOBAL_BATCH}"
echo "PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE}"
echo "GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS}"
echo "NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS}"
echo "MAX_STEPS=${MAX_STEPS:-<full epoch>}"
echo "DATASET_SIZE=${DATASET_SIZE}"
echo "USE_RAY_MODE=${USE_RAY_MODE}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
python --version
nvidia-smi

GPU_LOG="${PROJECT_DIR}/logs/${SLURM_JOB_ID}.plan_action_5k_single_a800_gpu.csv"
nvidia-smi \
  --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv \
  -l 10 > "${GPU_LOG}" &
GPU_MONITOR_PID=$!

if [[ "${USE_RAY_MODE}" == "1" ]]; then
  ray stop --force >/dev/null 2>&1 || true
  ray start --head --include-dashboard=True --num-gpus=1 --num-cpus="${SLURM_CPUS_PER_TASK:-16}"
fi

cleanup() {
  set +e
  kill "${GPU_MONITOR_PID}" 2>/dev/null || true
  if [[ "${USE_RAY_MODE}" == "1" ]]; then
    ray stop --force >/dev/null 2>&1 || true
  fi
  if [ -f "${GPU_LOG}" ]; then
    echo "===== gpu memory summary ====="
    python - <<PY
from pathlib import Path
import csv
import re

path = Path("${GPU_LOG}")
rows = list(csv.DictReader(path.open()))
def mib(value):
    match = re.search(r"([0-9.]+)", value or "")
    return float(match.group(1)) if match else 0.0
if rows:
    used = [mib(row[" memory.used [MiB]"]) for row in rows]
    util = [mib(row[" utilization.gpu [%]"]) for row in rows]
    power = [mib(row[" power.draw [W]"]) for row in rows]
    print(f"samples={len(rows)}")
    print(f"max_memory_mib={max(used):.0f}")
    print(f"mean_memory_mib={sum(used)/len(used):.0f}")
    print(f"max_gpu_util_percent={max(util):.0f}")
    print(f"mean_gpu_util_percent={sum(util)/len(util):.1f}")
    print(f"max_power_w={max(power):.1f}")
else:
    print("no gpu samples")
PY
    echo "gpu log: ${GPU_LOG}"
  fi
}
trap cleanup EXIT

START_TS=$(date +%s)
if [[ "${USE_RAY_MODE}" == "1" ]]; then
  USE_RAY=1 llamafactory-cli train "${RUN_YAML}"
else
  FORCE_TORCHRUN=1 llamafactory-cli train "${RUN_YAML}"
fi
END_TS=$(date +%s)

ELAPSED=$((END_TS - START_TS))
echo "===== epoch timing ====="
echo "elapsed_seconds=${ELAPSED}"
python - <<PY
elapsed = ${ELAPSED}
dataset_size = int("${DATASET_SIZE}")
global_batch = int("${GLOBAL_BATCH}")
max_steps_raw = "${MAX_STEPS}".strip()
print(f"elapsed_minutes={elapsed / 60:.2f}")
print(f"elapsed_hours={elapsed / 3600:.3f}")
if max_steps_raw:
    max_steps = int(max_steps_raw)
    processed = max_steps * global_batch
    if processed > 0:
        estimated_epoch = elapsed * dataset_size / processed
        print(f"profiled_optimizer_steps={max_steps}")
        print(f"profiled_effective_samples={processed}")
        print(f"estimated_epoch_seconds={estimated_epoch:.0f}")
        print(f"estimated_epoch_minutes={estimated_epoch / 60:.2f}")
        print(f"estimated_epoch_hours={estimated_epoch / 3600:.3f}")
else:
    print(f"actual_epoch_seconds={elapsed}")
    print(f"actual_epoch_minutes={elapsed / 60:.2f}")
    print(f"actual_epoch_hours={elapsed / 3600:.3f}")
PY
date
