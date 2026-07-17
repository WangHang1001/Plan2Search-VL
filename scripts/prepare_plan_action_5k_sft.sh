#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}"
SOURCE_10K="${SOURCE_10K:-SFT/plan_action_10k_sample/plan_action_10k_balanced_seed20260626.json}"
RAW_5K="${RAW_5K:-SFT/plan_action_5k_sample/plan_action_5k_balanced_seed20260701.json}"
RAW_5K_META="${RAW_5K_META:-SFT/plan_action_5k_sample/plan_action_5k_balanced_seed20260701.meta.json}"
SFT_5K="${SFT_5K:-SFT/data_plan_action_5k/plan_action_5k_balanced_seed20260701.json}"
SFT_5K_INFO="${SFT_5K_INFO:-SFT/data_plan_action_5k/dataset_info.json}"
SFT_5K_ERRORS="${SFT_5K_ERRORS:-SFT/data_plan_action_5k/plan_action_5k_errors.jsonl}"
DATASET_NAME="${DATASET_NAME:-plan_action_5k_sft}"
TARGET_TOTAL="${TARGET_TOTAL:-5000}"
SEED="${SEED:-20260701}"

cd "${PROJECT_DIR}"

echo "===== sample 5k plan-action trajectories ====="
python scripts/sample_plan_action_subset.py \
  --input "${SOURCE_10K}" \
  --output "${RAW_5K}" \
  --meta-output "${RAW_5K_META}" \
  --target-total "${TARGET_TOTAL}" \
  --seed "${SEED}" \
  --require-plan-actions

echo "===== build 5k ShareGPT SFT data ====="
python scripts/build_plan_action_sft.py \
  --input "${RAW_5K}" \
  --output "${SFT_5K}" \
  --dataset-info "${SFT_5K_INFO}" \
  --dataset-name "${DATASET_NAME}" \
  --errors "${SFT_5K_ERRORS}" \
  --strict

echo "===== done ====="
echo "raw:          ${RAW_5K}"
echo "raw meta:     ${RAW_5K_META}"
echo "sft json:     ${SFT_5K}"
echo "dataset info: ${SFT_5K_INFO}"
