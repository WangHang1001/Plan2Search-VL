#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/SFT/data}"
REPO_URL="${REPO_URL:-https://huggingface.co/datasets/OpenSearch-VL/Search-VL-SFT-36K/resolve/main}"

export http_proxy="${http_proxy:-http://192.168.10.22:3128}"
export https_proxy="${https_proxy:-http://192.168.10.22:3128}"

mkdir -p "${DATA_ROOT}"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Missing required command: $1" >&2
    exit 1
  }
}

need_cmd curl

extract_zip() {
  local zip_path="$1"
  local target_dir="$2"

  if command -v unzip >/dev/null 2>&1; then
    unzip -q -o "${zip_path}" -d "${target_dir}"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m zipfile -e "${zip_path}" "${target_dir}"
  else
    echo "Need unzip or python3 to extract ${zip_path}" >&2
    exit 1
  fi
}

download_file() {
  local url="$1"
  local out="$2"

  mkdir -p "$(dirname "${out}")"
  echo "[download] ${url}"
  echo "      -> ${out}"
  local attempt
  for attempt in $(seq 1 50); do
    if curl -L --fail \
      --retry 30 --retry-delay 10 --connect-timeout 60 \
      --speed-limit 1024 --speed-time 120 \
      -C - -o "${out}" "${url}"; then
      return 0
    fi

    echo "[retry] ${out} attempt ${attempt}/50 failed; resuming shortly"
    sleep 15
  done

  echo "Failed to download ${url}" >&2
  return 1
}

has_extracted_images() {
  local image_dir="$1"
  [[ -d "${image_dir}" ]] && find "${image_dir}" -type f -print -quit | grep -q .
}

download_subset() {
  local hf_dir="$1"
  local target_dir_name="$2"
  local json_name="$3"

  local target_dir="${DATA_ROOT}/${target_dir_name}"
  local json_path="${target_dir}/${json_name}"
  local image_dir="${target_dir}/images"
  local zip_path="${target_dir}/images.zip"

  mkdir -p "${target_dir}"

  if [[ -s "${json_path}" ]]; then
    echo "[skip] JSON exists: ${json_path}"
  else
    download_file "${REPO_URL}/${hf_dir}/${json_name}" "${json_path}"
  fi

  if has_extracted_images "${image_dir}"; then
    echo "[skip] images already extracted: ${image_dir}"
  else
    download_file "${REPO_URL}/${hf_dir}/images.zip" "${zip_path}"
    echo "[extract] ${zip_path}"
    extract_zip "${zip_path}" "${target_dir}"
    rm -f "${zip_path}"
  fi

  echo "[done] ${target_dir_name}"
}

download_subset "fvqa" "new_fvqa" "fvqa_llama_factory_clean.json"
download_subset "palace" "palace" "palace_llama_factory_filtered.json"
download_subset "webqa" "WebQA" "webqa_llama_factory_filtered.json"
download_subset "livevqa" "new_livevqa" "livevqa_llama_factory_filtered.json"
download_subset "wiki_art" "wikiart" "wikiart_llama_factory_filtered.json"
download_subset "wiki_en" "wiki_en" "wiki_en_llama_factory_filtered.json"
download_subset "wiki_zh" "wiki_zh" "wiki_zh_llama_factory_filtered.json"

echo
echo "SearchVL-SFT-36K is ready under: ${DATA_ROOT}"
find "${DATA_ROOT}" -maxdepth 2 -type f -name "*.json" -print
