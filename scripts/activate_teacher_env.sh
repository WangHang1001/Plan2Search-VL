#!/usr/bin/env bash
set -e
module load cuda/12.1.0 2>/dev/null || true
source /share/app_share/install/Miniconda3/etc/profile.d/conda.sh
conda activate opensearch-vl-teacher
cd /share/home/kongwt5/projects/OpenSearch-VL-main
source .env.teacher