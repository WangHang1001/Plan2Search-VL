#!/bin/bash
set -euo pipefail

cd /share/home/kongwt5/projects/OpenSearch-VL-main
mkdir -p slurm_logs

# One-command launcher for asynchronous 8xA800 plan generation.
# It submits a Slurm job array with one single-GPU vLLM instance per shard.

export PLAN_SHARD_COUNT=${PLAN_SHARD_COUNT:-8}
export PLAN_SHARDS_ROOT=${PLAN_SHARDS_ROOT:-SFT/data_with_plans_vllm_shards}
export PLAN_WORKERS=${PLAN_WORKERS:-3}
export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-3}
export VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-8192}
export PLAN_OUTPUT_MERGED=${PLAN_OUTPUT_MERGED:-SFT/data_with_plans_vllm_merged}

array_end=$((PLAN_SHARD_COUNT - 1))

job_id=$(
  sbatch --parsable \
    --array="0-${array_end}" \
    --export=ALL,PLAN_SHARD_COUNT,PLAN_SHARDS_ROOT,PLAN_WORKERS,VLLM_MAX_NUM_SEQS,VLLM_MAX_MODEL_LEN,PLAN_SUBSETS,PLAN_EXTRA_ARGS,PLAN_MAX_NEW_TOKENS,VLLM_GPU_MEMORY_UTILIZATION,VLLM_EXTRA_ARGS \
    scripts/run_grounded_plans_vllm_singularity_8x_a800_array.sbatch
)

echo "Submitted plan-generation array job: ${job_id}"
echo
echo "Monitor with:"
echo "  squeue -j ${job_id}"
echo "  tail -f slurm_logs/${job_id}_0.plan_vllm_8x.out"
echo
echo "After all array tasks finish, merge shards with:"
echo "  python scripts/merge_plan_shards.py \\"
echo "    --input-root SFT/data_with_actions \\"
echo "    --shards-root ${PLAN_SHARDS_ROOT} \\"
echo "    --output-root ${PLAN_OUTPUT_MERGED} \\"
echo "    --shard-count ${PLAN_SHARD_COUNT} \\"
echo "    --require-complete"
