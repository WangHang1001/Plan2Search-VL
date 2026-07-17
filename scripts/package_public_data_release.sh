#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}"
OUTPUT_DIR="${OUTPUT_DIR:-/share/home/kongwt5/projects/Plan2Search-VL-release-data-v1}"
PART_SIZE="${PART_SIZE:-1900M}"
ZSTD_THREADS="${ZSTD_THREADS:-16}"
ZSTD_LEVEL="${ZSTD_LEVEL:-3}"

mkdir -p "${OUTPUT_DIR}"

pack_component() {
  local name="$1"
  shift
  local source
  for source in "$@"; do
    if [[ ! -e "${PROJECT_DIR}/${source}" ]]; then
      echo "Missing data source: ${PROJECT_DIR}/${source}" >&2
      exit 2
    fi
  done

  echo "Packing ${name}: $*"
  tar -C "${PROJECT_DIR}" -cf - "$@" \
    | zstd -T"${ZSTD_THREADS}" -"${ZSTD_LEVEL}" \
    | split -b "${PART_SIZE}" -d -a 3 - "${OUTPUT_DIR}/${name}.tar.zst.part-"
}

pack_component sft_source_data SFT/data

sft_generated_sources=()
for source in "${PROJECT_DIR}"/SFT/data* "${PROJECT_DIR}"/SFT/plan_action_*_sample; do
  [[ -e "${source}" ]] || continue
  relative_source="${source#"${PROJECT_DIR}/"}"
  [[ "${relative_source}" == "SFT/data" ]] && continue
  sft_generated_sources+=("${relative_source}")
done
pack_component sft_generated_data "${sft_generated_sources[@]}"

pack_component evaluation_data opensearch_vl/benchmarks opensearch_vl/outputs

OUTPUT_DIR="${OUTPUT_DIR}" PART_SIZE="${PART_SIZE}" python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
components = {}
for part in sorted(output_dir.glob("*.tar.zst.part-*")):
    component = part.name.split(".tar.zst.part-", 1)[0]
    digest = hashlib.sha256()
    with part.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    components.setdefault(component, []).append(
        {"file": part.name, "bytes": part.stat().st_size, "sha256": digest.hexdigest()}
    )

manifest = {
    "format": "split-tar-zstd",
    "part_size": os.environ.get("PART_SIZE", "1900M"),
    "components": components,
}
(output_dir / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(output_dir / "manifest.json")
PY

echo "Release data written to ${OUTPUT_DIR}"
