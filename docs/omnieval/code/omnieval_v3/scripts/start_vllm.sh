#!/usr/bin/env bash
# Start one OmniEval V3 standard-vLLM test server.
# Does NOT touch 8025/8030.  One GPU only.  Foreground; Ctrl+C stops this PID.
set -Eeuo pipefail

ROOT=/workspace/benchmark
PY=/workspace/.venv/bin/python
VLLM=/workspace/.venv/bin/vllm
# FlashInfer JIT invokes `ninja` via PATH; the venv ships the executable.
export PATH="/workspace/.venv/bin:$PATH"
MODEL_ID="${MODEL_ID:-BASE}"
GPU="${GPU:-1}"
PORT="${PORT:-18025}"
CTX="${CTX:-4096}"
UTIL="${UTIL:-0.92}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
NO_PREFIX_CACHE="${NO_PREFIX_CACHE:-1}"
DISABLE_LOG_REQUESTS="${DISABLE_LOG_REQUESTS:-0}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN="$ROOT/omnieval_v3/results/${STAMP}_${MODEL_ID}_gpu${GPU}_ctx${CTX}"
mkdir -p "$RUN"

case "$MODEL_ID" in
  BASE) MODEL=/workspace/models/MiniCPM-o-4_5 ;;
  FFT2516) MODEL=/workspace/models/MiniCPM-o-4_5-TianBao-FFT-After1792-1xmuq-Step2516 ;;
  *) echo "BLOCKED: MODEL_ID must be BASE or FFT2516 (got $MODEL_ID)" | tee "$RUN/error.log"; exit 2 ;;
esac

if ss -H -ltn "sport = :$PORT" | grep -q .; then
  echo "BLOCKED: port $PORT is occupied; refusing to start." | tee "$RUN/error.log"
  exit 3
fi

if [ ! -f "$MODEL/config.json" ] || [ ! -f "$MODEL/model.safetensors.index.json" ]; then
  echo "BLOCKED: model files missing under $MODEL" | tee "$RUN/error.log"
  exit 4
fi

FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
if [ -z "$FREE_MIB" ] || [ "$FREE_MIB" -lt 20000 ]; then
  echo "BLOCKED: GPU $GPU free memory is ${FREE_MIB:-unknown} MiB (<20000 MiB). Do not kill other processes." | tee "$RUN/error.log"
  exit 5
fi

{
  date -Is
  echo "MODEL_ID=$MODEL_ID MODEL=$MODEL GPU=$GPU PORT=$PORT CTX=$CTX UTIL=$UTIL ENFORCE_EAGER=$ENFORCE_EAGER NO_PREFIX_CACHE=$NO_PREFIX_CACHE DISABLE_LOG_REQUESTS=$DISABLE_LOG_REQUESTS VLLM_WSL2_ENABLE_PIN_MEMORY=1 PATH_PREFIX=/workspace/.venv/bin"
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
} > "$RUN/launch_env.txt" 2>&1

ARGS=(serve "$MODEL"
  --served-model-name "minicpm-o-4_5"
  --host 127.0.0.1 --port "$PORT"
  --dtype bfloat16
  --tensor-parallel-size 1 --pipeline-parallel-size 1
  --gpu-memory-utilization "$UTIL"
  --max-model-len "$CTX"
  --trust-remote-code)
if [ "$ENFORCE_EAGER" = "1" ]; then ARGS+=(--enforce-eager); fi
if [ "$NO_PREFIX_CACHE" = "1" ]; then ARGS+=(--no-enable-prefix-caching); fi
# This vLLM build does not expose --disable-log-requests; keep the variable
# recorded for reproduction but do not add an unsupported flag.
: "${DISABLE_LOG_REQUESTS:=0}"

echo "Starting $MODEL_ID on GPU $GPU port $PORT ctx $CTX; log $RUN/server.log"
CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  VLLM_WSL2_ENABLE_PIN_MEMORY=1 \
  "$VLLM" "${ARGS[@]}" 2>&1 | tee "$RUN/server.log"
