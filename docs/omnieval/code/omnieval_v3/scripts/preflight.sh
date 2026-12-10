#!/usr/bin/env bash
# OmniEval V3 P0 read-only environment evidence capture.
# Never starts a service, never kills a process, never touches 8025/8030.
set -u

ROOT=/workspace/benchmark
OUT="${1:-$ROOT/omnieval_v3/reports/20261206_p0_v3/evidence}"
mkdir -p "$OUT"

VLLM_PY=/workspace/.venv/bin/python
OMNI_PY=/workspace/.venv-omni/bin/python
VLLM_BIN=/workspace/.venv/bin/vllm
OMNI_BIN=/workspace/.venv-omni/bin/vllm-omni
BASE=/workspace/models/MiniCPM-o-4_5
FFT=/workspace/models/MiniCPM-o-4_5-TianBao-FFT-After1792-1xmuq-Step2516

{
  date -Is
  uname -a
  echo '=== free ==='
  free -h
  echo '=== disk ==='
  df -h "$ROOT" /workspace
  echo '=== nvidia-smi ==='
  nvidia-smi
  echo '=== topo ==='
  nvidia-smi topo -m
  echo '=== gpu query ==='
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,power.limit,temperature.gpu,utilization.gpu \
    --format=csv
  echo '=== listening ports ==='
  ss -lntp 2>/dev/null | grep -E ':(8025|8030|18025|18030)\b' || echo 'none of 8025/8030/18025/18030 listening'
  echo '=== executables ==='
  command -v python || true
  command -v python3 || true
  command -v vllm || true
  command -v vllm-omni || true
  command -v ffprobe || true
  command -v ffmpeg || true
  echo '=== conda envs ==='
  conda env list 2>/dev/null || true
} > "$OUT/system.txt" 2>&1

find "$ROOT" /workspace/llm/MiniCPM-Omni -maxdepth 4 \
  \( -name pyvenv.cfg -o -name 'start*.sh' -o -name '*minicpmo*yaml' -o -name '*minicpmo*yml' \) \
  -print > "$OUT/venv_and_launch_files.txt" 2>&1 || true

for model in "$BASE" "$FFT"; do
  name=$(basename "$model")
  {
    ls -lh "$model"
    du -sh "$model"
    sha256sum "$model/config.json" "$model/model.safetensors.index.json" \
      "$model/tokenizer.json" "$model/tokenizer_config.json" 2>/dev/null || true
    cat "$model/fft_export_report.json" 2>/dev/null || true
  } > "$OUT/model_${name}.txt" 2>&1
done

"$VLLM_PY" -I - > "$OUT/python_standard.txt" 2>&1 <<'PY'
import sys, importlib.metadata as md
print(sys.executable, sys.version)
for name in ['torch','vllm','vllm-omni','transformers','safetensors','numpy','pyarrow','soundfile','av','httpx','websockets','yaml']:
    try: print(name, md.version(name))
    except md.PackageNotFoundError: print(name, 'NOT_INSTALLED')
PY

"$OMNI_PY" -I - > "$OUT/python_omni.txt" 2>&1 <<'PY'
import sys, importlib.metadata as md
print(sys.executable, sys.version)
for name in ['torch','vllm','vllm-omni','transformers','safetensors','numpy','pyarrow','soundfile','librosa','av','httpx','websockets','yaml']:
    try: print(name, md.version(name))
    except md.PackageNotFoundError: print(name, 'NOT_INSTALLED')
PY

"$VLLM_PY" -m pip freeze > "$OUT/pip_freeze_standard.txt" 2>&1 || true
"$OMNI_PY" -m pip freeze > "$OUT/pip_freeze_omni.txt" 2>&1 || true

"$VLLM_BIN" --version > "$OUT/vllm_version.txt" 2>&1 || true
"$VLLM_BIN" serve --help > "$OUT/vllm_serve_help.txt" 2>&1 || true
"$VLLM_BIN" serve --help=all > "$OUT/vllm_serve_help_all.txt" 2>&1 || true
"$VLLM_BIN" bench serve --help > "$OUT/vllm_bench_serve_help.txt" 2>&1 || true

"$OMNI_BIN" --version > "$OUT/vllm_omni_version.txt" 2>&1 || true
"$OMNI_BIN" --help > "$OUT/vllm_omni_help.txt" 2>&1 || true
"$OMNI_BIN" serve --help > "$OUT/vllm_omni_serve_help.txt" 2>&1 || true
"$OMNI_BIN" serve --omni --help > "$OUT/vllm_omni_serve_omni_help.txt" 2>&1 || true
"$OMNI_BIN" bench --help > "$OUT/vllm_omni_bench_help.txt" 2>&1 || true

PKG=/workspace/.venv-omni/lib/python3.12/site-packages/vllm_omni
{
  echo '=== duplex/realtime routes ==='
  grep -n -E 'websocket\("/(v1/duplex|v1/realtime)' "$PKG/entrypoints/openai/api_server.py" 2>/dev/null || true
  echo '=== duplex capability gate ==='
  cat "$PKG/entrypoints/openai/duplex_capability.py" 2>/dev/null || true
  echo '=== MiniCPM duplex adapter files ==='
  find "$PKG/experimental/fullduplex/minicpmo45" -maxdepth 1 -type f -printf '%f\n' 2>/dev/null | sort || true
  echo '=== DESIGN scope claims ==='
  grep -n -E 'validated|not claim|Scope|H20|two-session|video input|audio/video' "$PKG/experimental/fullduplex/DESIGN.md" 2>/dev/null | head -60 || true
} > "$OUT/omni_duplex_source_evidence.txt" 2>&1

sha256sum /workspace/llm/MiniCPM-Omni/config/minicpmo_4_5_2gpu_3090.yaml \
  > "$OUT/omni_deploy_config_sha256.txt" 2>&1 || true
cp /workspace/llm/MiniCPM-Omni/config/minicpmo_4_5_2gpu_3090.yaml \
  "$OUT/omni_deploy_config_used_for_P0_review.yaml" 2>/dev/null || true

{
  echo '=== closeout state ==='
  cat /workspace/loratrain/runs/master_adamw/tianbao_scale_v2_fast_1m6vde5g/closeout_unlimited_2n_1xmuq/state.json
  echo
  echo '=== admission ==='
  cat /workspace/loratrain/runs/master_adamw/tianbao_scale_v2_fast_1m6vde5g/admission.json
  echo
  echo '=== ckpt manifest ==='
  cat /workspace/loratrain/runs/master_adamw/tianbao_scale_v2_fast_1m6vde5g/morning_long_recover_nsipeazy/training/ckpt_002516/manifest.json
} > "$OUT/training_closeout_evidence.txt" 2>&1

echo "Evidence written to $OUT"
