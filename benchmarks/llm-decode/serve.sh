#!/usr/bin/env bash
# Start llama-server for one llm-decode configuration, in Docker.
#
# Usage: MODELS_DIR=~/models benchmarks/llm-decode/serve.sh <config>
#        benchmarks/llm-decode/serve.sh stop
#
# The server listens on port 8080 inside the container (where the image's
# built-in health check looks) and is published on localhost:8000. run.py
# talks to it; this script only starts and stops it. Model files are not in
# the repo: see README.md for where each one comes from.
set -euo pipefail

# llama.cpp server image from the ggml-org project, build b11459, pinned by digest.
IMAGE="ghcr.io/ggml-org/llama.cpp@sha256:695214dcb4d4062014335702caee98836bbf92c5974b78331c70e152176cbf08"
NAME="animula-llm-decode"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"

# Shared settings so configurations are comparable: 2048-token context, one
# request slot, all layers on the GPU, small batches to fit 8 GB.
COMMON=(-c 2048 -np 1 -ngl 999 -ub 128 -b 512 --jinja --host 0.0.0.0 --port 8080)

NEMO_Q3=nemotron-bolt/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf
NEMO_Q4=nemotron-bolt/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf
DFLASH=nemotron-bolt/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf
NANB_Q4=nanbeige/Nanbeige4.1-3B.Q4_K_M.gguf
NANB_Q8=nanbeige/Nanbeige4.1-3B.Q8_0.gguf
NANB43_Q4=nanbeige/Nanbeige4.3-3B-Q4_K_M.gguf
NANB43_Q6=nanbeige/Nanbeige4.3-3B-Q6_K.gguf
QWEN35_Q4=qwen3.5/Qwen3.5-4B-Q4_K_M.gguf
DRAFT=(--spec-draft-model "/models/$DFLASH" --spec-type draft-dflash
       --spec-draft-n-max 7 --spec-draft-ngl 999 -ctkd q8_0 -ctvd q8_0)

case "${1:-}" in
  nemotron-q3)        ARGS=(-m "/models/$NEMO_Q3") ;;
  nemotron-q3-dflash) ARGS=(-m "/models/$NEMO_Q3" "${DRAFT[@]}") ;;
  nemotron-q4)        ARGS=(-m "/models/$NEMO_Q4") ;;
  nemotron-q4-dflash) ARGS=(-m "/models/$NEMO_Q4" "${DRAFT[@]}") ;;
  nanbeige-q4)        ARGS=(-m "/models/$NANB_Q4") ;;
  nanbeige-q8)        ARGS=(-m "/models/$NANB_Q8") ;;
  # Log layer placement and prompt reuse for the matched comparison.
  nanbeige43-q4)      ARGS=(-m "/models/$NANB43_Q4" -lv 4) ;;
  nanbeige43-q6)      ARGS=(-m "/models/$NANB43_Q6" -lv 4) ;;
  qwen35-q4)          ARGS=(-m "/models/$QWEN35_Q4" -lv 4) ;;
  stop) docker rm -f "$NAME" >/dev/null 2>&1 || true; exit 0 ;;
  *) echo "usage: $0 {nemotron-q3|nemotron-q3-dflash|nemotron-q4|nemotron-q4-dflash|nanbeige-q4|nanbeige-q8|nanbeige43-q4|nanbeige43-q6|qwen35-q4|stop}" >&2; exit 2 ;;
esac

# Let Docker reject a name collision instead of removing an existing server.
# NVIDIA_DISABLE_REQUIRE=1: the image is built on CUDA 13.4 and declares
# cuda>=13.4, but JetPack 7.2 ships a CUDA 13.2 driver. Without this the NVIDIA
# container runtime refuses to start it; with it, CUDA minor-version
# compatibility lets it run.
docker run -d --name "$NAME" --runtime nvidia -e NVIDIA_DISABLE_REQUIRE=1 \
  -p 127.0.0.1:8000:8080 -v "$MODELS_DIR:/models:ro" \
  "$IMAGE" "${ARGS[@]}" "${COMMON[@]}" >/dev/null

for _ in $(seq 1 100); do
  if curl -sf localhost:8000/health >/dev/null; then echo "ready: $1"; exit 0; fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != true ]; then
    echo "server exited while loading: $1" >&2
    docker logs "$NAME" 2>&1 | tail -5 >&2
    exit 1
  fi
  sleep 3
done
echo "server did not become ready: $1" >&2
exit 1
