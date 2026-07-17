#!/bin/bash
#SBATCH -p gpu_ai
#SBATCH -J plan_smoke
#SBATCH -n 4
#SBATCH -G 1
#SBATCH -o slurm_logs/%j.plan_smoke.out
#SBATCH -e slurm_logs/%j.plan_smoke.err

set -euo pipefail
cd /share/home/kongwt5/projects/OpenSearch-VL-main

module load cuda/12.1.0 2>/dev/null || true
source /share/app_share/install/Miniconda3/etc/profile.d/conda.sh
conda activate opensearch-vl-teacher
source .env.teacher

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/share/home/kongwt5/.cache/huggingface

echo ===== job info =====
date
hostname
pwd
which python
python --version
nvidia-smi

echo ===== env/model sanity =====
python - <<'PY'
import torch
from transformers import AutoConfig, AutoProcessor
model_path = '/share/home/kongwt5/projects/OpenSearch-VL-main/model/Qwen3-VL-32B-Thinking'
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cuda_available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu_name', torch.cuda.get_device_name(0))
    print('gpu_mem_gb', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
print('model_type', getattr(cfg, 'model_type', None))
proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
print('processor', proc.__class__.__name__)
PY

echo ===== generate one grounded plan =====
rm -rf SFT/data_with_plans_smoke_transformers_json
python scripts/generate_grounded_plans.py \
  --backend transformers \
  --model-path $QWEN3VL_32B_PATH \
  --input-root SFT/data_with_actions \
  --output-root SFT/data_with_plans_smoke_transformers_json \
  --subsets new_fvqa \
  --start 1 \
  --limit 1 \
  --checkpoint-every 1 \
  --max-new-tokens 1536 \
  --retries 0 \
  --resume

echo ===== verify output =====
python - <<'PY'
import json
from pathlib import Path
path = Path('SFT/data_with_plans_smoke_transformers_json/new_fvqa/fvqa_llama_factory_clean.json')
print('output_exists', path.exists(), 'size', path.stat().st_size if path.exists() else None)
with path.open('r', encoding='utf-8') as f:
    data = json.load(f)
item = data[1]
print('has_plan', 'plan' in item)
print(json.dumps(item.get('plan'), ensure_ascii=False, indent=2))
err = Path('SFT/data_with_plans_smoke_transformers_json/plan_generation_errors.jsonl')
print('error_report_exists', err.exists(), 'size', err.stat().st_size if err.exists() else None)
if err.exists() and err.stat().st_size:
    print(err.read_text(encoding='utf-8')[:2000])
PY

echo ===== done =====
date
