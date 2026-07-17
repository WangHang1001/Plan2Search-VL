#!/usr/bin/env bash
set -euo pipefail

ASSET_DIR="${1:?Usage: restore_public_data_release.sh ASSET_DIR [TARGET_DIR]}"
TARGET_DIR="${2:-.}"

for component in sft_source_data sft_generated_data evaluation_data; do
  shopt -s nullglob
  parts=("${ASSET_DIR}/${component}.tar.zst.part-"*)
  shopt -u nullglob
  if (( ${#parts[@]} == 0 )); then
    echo "Missing release parts for ${component}" >&2
    exit 2
  fi

  echo "Restoring ${component}"
  cat "${parts[@]}" | zstd -dc | tar -xf - -C "${TARGET_DIR}"
done
