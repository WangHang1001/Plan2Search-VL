#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/share/home/kongwt5/projects/OpenSearch-VL-main}"
PROXY_DIR="${PROJECT_DIR}/.private_proxy"
MIHOMO_BIN="${MIHOMO_BIN:-${PROXY_DIR}/bin/mihomo}"
MIHOMO_CONFIG="${MIHOMO_CONFIG:-${PROXY_DIR}/mihomo_jina_us.yaml}"
MIHOMO_MIXED_PORT="${MIHOMO_MIXED_PORT:-17890}"
MIHOMO_SOCKS_PORT="${MIHOMO_SOCKS_PORT:-$((MIHOMO_MIXED_PORT + 1))}"
MIHOMO_CONTROLLER_PORT="${MIHOMO_CONTROLLER_PORT:-$((MIHOMO_MIXED_PORT + 1200))}"
MIHOMO_LOG="${MIHOMO_LOG:-${PROXY_DIR}/logs/mihomo_${MIHOMO_MIXED_PORT}.log}"
MIHOMO_PID="${MIHOMO_PID:-${PROXY_DIR}/mihomo_${MIHOMO_MIXED_PORT}.pid}"

if [[ ! -x "${MIHOMO_BIN}" ]]; then
  echo "ERROR: mihomo binary not found: ${MIHOMO_BIN}" >&2
  exit 2
fi
if [[ ! -f "${MIHOMO_CONFIG}" ]]; then
  echo "ERROR: mihomo config not found: ${MIHOMO_CONFIG}" >&2
  exit 2
fi

mkdir -p "${PROXY_DIR}/logs"
chmod 700 "${PROXY_DIR}" "${PROXY_DIR}/logs"

RUNTIME_CONFIG="${PROXY_DIR}/mihomo_jina_${MIHOMO_MIXED_PORT}.yaml"
sed \
  -e "s/^mixed-port:.*/mixed-port: ${MIHOMO_MIXED_PORT}/" \
  -e "s/^socks-port:.*/socks-port: ${MIHOMO_SOCKS_PORT}/" \
  -e "s#^external-controller:.*#external-controller: 127.0.0.1:${MIHOMO_CONTROLLER_PORT}#" \
  "${MIHOMO_CONFIG}" > "${RUNTIME_CONFIG}"

if [[ -f "${MIHOMO_PID}" ]]; then
  old_pid="$(cat "${MIHOMO_PID}" 2>/dev/null || true)"
  if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
    if grep -q "${RUNTIME_CONFIG}" "/proc/${old_pid}/cmdline" 2>/dev/null; then
      echo "mihomo already running: pid=${old_pid}"
      exit 0
    fi
  fi
fi

nohup "${MIHOMO_BIN}" -f "${RUNTIME_CONFIG}" > "${MIHOMO_LOG}" 2>&1 &
echo "$!" > "${MIHOMO_PID}"
sleep 3

if ! kill -0 "$(cat "${MIHOMO_PID}")" 2>/dev/null; then
  echo "ERROR: mihomo failed to start; log follows:" >&2
  tail -80 "${MIHOMO_LOG}" >&2 || true
  exit 3
fi

echo "mihomo started: pid=$(cat "${MIHOMO_PID}")"
echo "HTTP/SOCKS mixed proxy: http://127.0.0.1:${MIHOMO_MIXED_PORT}"
