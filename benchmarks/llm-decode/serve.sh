#!/usr/bin/env bash
# Start llama-server for one llm-decode configuration, in Docker.
#
# Usage: MODELS_DIR=~/models benchmarks/llm-decode/serve.sh <config>
#        benchmarks/llm-decode/serve.sh preflight
#        benchmarks/llm-decode/serve.sh stop
#
# The server listens on port 8080 inside the container (where the image's
# built-in health check looks) and is published on 127.0.0.1:8000 only, never
# on other interfaces. run.py talks to it; this script only starts and stops it.
# Model files are not in the repo: see README.md for where each one comes from.
#
# Safety:
#   - Containers are labelled animula.managed=llm-decode. A container that
#     already holds the name but lacks that label is never touched (exit 1).
#   - Teardown is graceful: `docker stop --time 15`, then `docker rm`. Only if
#     that fails is `docker rm -f` used, and `WARNING: forced_cleanup` is
#     printed to stderr so the run can record it.
#   - `preflight` is read-only and needs no sudo.
set -euo pipefail

# llama.cpp server image from the ggml-org project, build b11459, pinned by digest.
IMAGE="ghcr.io/ggml-org/llama.cpp@sha256:695214dcb4d4062014335702caee98836bbf92c5974b78331c70e152176cbf08"
NAME="animula-llm-decode"
LABEL_KEY="animula.managed"
LABEL_VAL="llm-decode"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
STOP_TIMEOUT=15
EXPECTED_POWER_MODE="MAXN_SUPER"

# Shared settings so configurations are comparable: 2048-token context, one
# request slot, all layers on the GPU, small batches to fit 8 GB. --host
# 0.0.0.0 is the container-internal bind; the host side is loopback-only (-p).
COMMON=(-c 2048 -np 1 -ngl 999 -ub 128 -b 512 --jinja --host 0.0.0.0 --port 8080)

NEMO_Q3=nemotron-bolt/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf
NEMO_Q4=nemotron-bolt/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf
DFLASH=nemotron-bolt/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf
NANB_Q4=nanbeige/Nanbeige4.1-3B.Q4_K_M.gguf
NANB_Q8=nanbeige/Nanbeige4.1-3B.Q8_0.gguf
DRAFT=(--spec-draft-model "/models/$DFLASH" --spec-type draft-dflash
       --spec-draft-n-max 7 --spec-draft-ngl 999 -ctkd q8_0 -ctvd q8_0)

USAGE="usage: $0 {nemotron-q3|nemotron-q3-dflash|nemotron-q4|nemotron-q4-dflash|nanbeige-q4|nanbeige-q8|preflight|stop}"

# --- container ownership and teardown --------------------------------------

# True if any container (running or not) is named $NAME. No grep -q: it would
# close the pipe early and trip pipefail.
container_exists() {
  docker ps -a --format '{{.Names}}' | grep -Fx -- "$NAME" >/dev/null
}

container_owner() {
  docker inspect --format '{{index .Config.Labels "animula.managed"}}' "$NAME" 2>/dev/null || true
}

# Exit 1 unless the existing container named $NAME carries our label.
require_owned() {
  local owner
  owner="$(container_owner)"
  if [ "$owner" != "$LABEL_VAL" ]; then
    echo "ERROR: container '$NAME' exists but is not managed by this script" \
         "(label $LABEL_KEY='${owner}', expected '$LABEL_VAL'). Refusing to remove it." >&2
    exit 1
  fi
}

# Graceful teardown of our own container; no-op if it does not exist.
teardown() {
  container_exists || return 0
  require_owned
  if docker stop --time "$STOP_TIMEOUT" "$NAME" >/dev/null && docker rm "$NAME" >/dev/null; then
    return 0
  fi
  echo "WARNING: forced_cleanup" >&2
  docker rm -f "$NAME" >/dev/null
}

# --- read-only preflight ----------------------------------------------------

preflight() {
  local rc=0 mem_kb status id name owner
  mem_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
  echo "start_mem_avail_mib: $((mem_kb / 1024))"

  status="$(head -n1 /var/lib/nvpmodel/status 2>/dev/null || true)"
  if [[ "$status" =~ ^pmode:0*([0-9]+)$ ]]; then
    id="${BASH_REMATCH[1]}"
    name="$(sed -n "s/^< POWER_MODEL .*ID=${id} .*NAME=\([^ ]*\).*/\1/p" /etc/nvpmodel.conf 2>/dev/null | head -n1 || true)"
    echo "power_mode: ${name:-unknown} (id $id)"
    if [ "$name" != "$EXPECTED_POWER_MODE" ]; then
      echo "WARNING: non_maxn_power (expected $EXPECTED_POWER_MODE)" >&2
    fi
  else
    echo "power_mode: unknown"
    echo "WARNING: power_mode_unknown" >&2
  fi

  if ! docker ps -a --format '{{.Names}}' >/dev/null 2>&1; then
    echo "container: unknown (docker not usable by this user)"
    return 1
  fi
  if container_exists; then
    owner="$(container_owner)"
    if [ "$owner" = "$LABEL_VAL" ]; then
      echo "container: $NAME present, owned by this script (will be replaced on start)"
    else
      echo "container: $NAME present but NOT owned by this script (start and stop will refuse)"
      rc=1
    fi
  else
    echo "container: none"
  fi
  return "$rc"
}

# --- commands ---------------------------------------------------------------

case "${1:-}" in
  nemotron-q3)        ARGS=(-m "/models/$NEMO_Q3") ;;
  nemotron-q3-dflash) ARGS=(-m "/models/$NEMO_Q3" "${DRAFT[@]}") ;;
  nemotron-q4)        ARGS=(-m "/models/$NEMO_Q4") ;;
  nemotron-q4-dflash) ARGS=(-m "/models/$NEMO_Q4" "${DRAFT[@]}") ;;
  nanbeige-q4)        ARGS=(-m "/models/$NANB_Q4") ;;
  nanbeige-q8)        ARGS=(-m "/models/$NANB_Q8") ;;
  preflight) preflight; exit $? ;;
  stop) teardown; exit 0 ;;
  *) echo "$USAGE" >&2; exit 2 ;;
esac

teardown
# NVIDIA_DISABLE_REQUIRE=1: the image is built on CUDA 13.4 and declares
# cuda>=13.4, but JetPack 7.2 ships a CUDA 13.2 driver. Without this the NVIDIA
# container runtime refuses to start it; with it, CUDA minor-version
# compatibility lets it run.
docker run -d --name "$NAME" --label "$LABEL_KEY=$LABEL_VAL" \
  --runtime nvidia -e NVIDIA_DISABLE_REQUIRE=1 \
  -p 127.0.0.1:8000:8080 -v "$MODELS_DIR:/models:ro" \
  "$IMAGE" "${ARGS[@]}" "${COMMON[@]}" >/dev/null

for _ in $(seq 1 100); do
  if curl -sf 127.0.0.1:8000/health >/dev/null; then echo "ready: $1"; exit 0; fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != true ]; then
    echo "server exited while loading: $1" >&2
    docker logs "$NAME" 2>&1 | tail -5 >&2
    exit 1
  fi
  sleep 3
done
echo "server did not become ready: $1" >&2
exit 1
