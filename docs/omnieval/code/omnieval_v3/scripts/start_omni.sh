#!/usr/bin/env bash
# Start one OmniEval V3 vLLM-Omni test server.
# WARNING: the only reviewed local deploy config uses GPU0 (Thinker) and GPU1
# (Talker/Code2Wav).  This is a two-GPU functional stage split, not language PP=2.
# Do not run this in P0 or in the single-GPU P1 phase without explicit approval.
set -Eeuo pipefail

ROOT=/workspace/benchmark
OMNI=/workspace/.venv-omni/bin/vllm-omni
MODEL_ID="${MODEL_ID:-BASE}"
PORT="${PORT:-18030}"
DEPLOY_CONFIG="${DEPLOY_CONFIG:-/workspace/llm/MiniCPM-Omni/config/minicpmo_4_5_2gpu_3090.yaml}"
STAMP=$(date +%Y%m%d_%H%M%S)
RUN="$ROOT/omnieval_v3/results/${STAMP}_${MODEL_ID}_omni"
mkdir -p "$RUN"

case "$MODEL_ID" in
  BASE) MODEL=/workspace/models/MiniCPM-o-4_5 ;;
  FFT2516) MODEL=/workspace/models/MiniCPM-o-4_5-TianBao-FFT-After1792-1xmuq-Step2516 ;;
  *) echo "BLOCKED: MODEL_ID must be BASE or FFT2516 (got $MODEL_ID)" | tee "$RUN/error.log"; exit 2 ;;
esac

if [ ! -f "$DEPLOY_CONFIG" ]; then
  echo "BLOCKED: deploy config missing: $DEPLOY_CONFIG" | tee "$RUN/error.log"
  exit 3
fi
if ! grep -q '^session_mode:[[:space:]]*duplex' "$DEPLOY_CONFIG"; then
  echo "BLOCKED: deploy config does not set session_mode: duplex; native duplex will not be exposed." | tee "$RUN/error.log"
  exit 4
fi
if ss -H -ltn "sport = :$PORT" | grep -q .; then
  echo "BLOCKED: port $PORT is occupied; refusing to start." | tee "$RUN/error.log"
  exit 5
fi
if [ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -lt 2 ]; then
  echo "BLOCKED: local reviewed Omni config requires two GPUs." | tee "$RUN/error.log"
  exit 6
fi

{
  date -Is
  echo "MODEL_ID=$MODEL_ID MODEL=$MODEL PORT=$PORT DEPLOY_CONFIG=$DEPLOY_CONFIG"
  sha256sum "$DEPLOY_CONFIG"
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
} > "$RUN/launch_env.txt" 2>&1

echo "Starting Omni $MODEL_ID on port $PORT; log $RUN/server.log"
echo "This config uses GPU0+GPU1. Native duplex endpoint is /v1/duplex and /v1/realtime?duplex=1."
CUDA_VISIBLE_DEVICES=0,1 VLLM_WSL2_ENABLE_PIN_MEMORY=1 PYTHONUNBUFFERED=1 \
  "$OMNI" serve "$MODEL" \
    --omni \
    --deploy-config "$DEPLOY_CONFIG" \
    --served-model-name "minicpmo-o-4_5" \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" \
  2>&1 | tee "$RUN/server.log"
