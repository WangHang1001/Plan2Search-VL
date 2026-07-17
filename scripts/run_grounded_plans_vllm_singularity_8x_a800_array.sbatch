#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J plan_vllm_8x
#SBATCH -n 8
#SBATCH -G 1
#SBATCH --array=0-7
#SBATCH -o slurm_logs/%A_%a.plan_vllm_8x.out
#SBATCH -e slurm_logs/%A_%a.plan_vllm_8x.err

set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs

# This job array launches one single-GPU vLLM server per array task.
# With the default --array=0-7, it creates eight independent shards:
#   shard 0 handles sample indices i where i % 8 == 0
#   shard 1 handles sample indices i where i % 8 == 1
#   ...
#   shard 7 handles sample indices i where i % 8 == 7
#
# Each shard writes to its own output root to avoid concurrent writes to the
# same JSON files. Merge the shards afterwards with merge_plan_shards.py.

export PLAN_SHARD_COUNT=${PLAN_SHARD_COUNT:-8}
export PLAN_SHARD_INDEX=${SLURM_ARRAY_TASK_ID}

if [[ "$PLAN_SHARD_INDEX" -ge "$PLAN_SHARD_COUNT" ]]; then
  echo "Array task ${PLAN_SHARD_INDEX} is outside PLAN_SHARD_COUNT=${PLAN_SHARD_COUNT}; exiting."
  exit 0
fi

export PLAN_SHARDS_ROOT=${PLAN_SHARDS_ROOT:-SFT/data_with_plans_vllm_shards}
export PLAN_OUTPUT_ROOT="${PLAN_SHARDS_ROOT}/shard_${PLAN_SHARD_INDEX}"

# Keep one vLLM server per GPU. Port is offset by shard id so multiple tasks can
# coexist on the same physical node without binding conflicts. The wider stride
# also leaves room for vLLM's internal distributed/TCPStore ports.
export VLLM_HOST=${VLLM_HOST:-127.0.0.1}
export VLLM_PORT=${VLLM_PORT:-$((18000 + PLAN_SHARD_INDEX * 20))}

# Requested high-throughput default for one A800 80GB with Qwen3-VL-32B-Thinking.
# If any shard becomes unstable, drop both values back to 2.
export PLAN_WORKERS=${PLAN_WORKERS:-3}
export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-3}

export PLAN_EXTRA_ARGS="${PLAN_EXTRA_ARGS:-} --shard-count ${PLAN_SHARD_COUNT} --shard-index ${PLAN_SHARD_INDEX}"

echo "===== shard info ====="
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID:-}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "PLAN_SHARD_COUNT=${PLAN_SHARD_COUNT}"
echo "PLAN_SHARD_INDEX=${PLAN_SHARD_INDEX}"
echo "PLAN_OUTPUT_ROOT=${PLAN_OUTPUT_ROOT}"
echo "PLAN_WORKERS=${PLAN_WORKERS}"
echo "VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS}"
echo "VLLM_PORT=${VLLM_PORT}"

bash scripts/run_grounded_plans_vllm_singularity_a800.sbatch
