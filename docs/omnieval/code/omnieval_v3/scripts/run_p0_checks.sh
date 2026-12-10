#!/usr/bin/env bash
# Reproduce the OmniEval V3 P0 CPU/read-only checks.
# This script never starts a model server and never touches the GPU.
set -uo pipefail

ROOT=/workspace/benchmark
PY=/workspace/.venv/bin/python
OUT="$ROOT/omnieval_v3/reports/20261206_p0_v3"
EVIDENCE="$OUT/evidence"
MANIFEST_DIR="$ROOT/datasets/manifests/v20261205_p0b"
DATA_ROOT="$ROOT/datasets"
MODEL=/workspace/models/MiniCPM-o-4_5
TRAINING_DIR=/workspace/loratrain/runs/master_adamw/tianbao_scale_v2_fast_1m6vde5g
mkdir -p "$OUT" "$EVIDENCE"

FAILED=0
step() {
  local name="$1"; shift
  echo "=== STEP $name ==="
  "$@" 2>&1 | tee "$OUT/${name}.log"
  local status=${PIPESTATUS[0]}
  echo "STEP $name exit=$status" | tee -a "$OUT/p0_steps.status"
  if [ "$status" -ne 0 ]; then FAILED=1; fi
}

step 01_preflight bash "$ROOT/omnieval_v3/scripts/preflight.sh" "$EVIDENCE"

step 02_manifest_validation "$PY" -I "$ROOT/omnieval_v3/preparation/validate_manifests.py" \
  --manifest-dir "$MANIFEST_DIR" --data-root "$DATA_ROOT" --out-dir "$OUT" \
  --decode-images --decode-audio --ffprobe-videos

step 03_token_lengths "$PY" -I "$ROOT/omnieval_v3/preparation/compute_token_lengths.py" \
  --manifest-dir "$MANIFEST_DIR" --model "$MODEL" \
  --out "$ROOT/omnieval_v3/manifests/token_lengths_text.jsonl"

step 04_p1_manifests "$PY" -I "$ROOT/omnieval_v3/preparation/build_p1_manifests.py" \
  --manifest-dir "$MANIFEST_DIR" \
  --token-lengths "$ROOT/omnieval_v3/manifests/token_lengths_text.jsonl" \
  --out-dir "$ROOT/omnieval_v3/manifests"

step 05_frozen_manifest "$PY" -I "$ROOT/omnieval_v3/preparation/build_frozen_manifest.py" \
  --source-manifest-dir "$MANIFEST_DIR" --p1-dir "$ROOT/omnieval_v3/manifests" \
  --out "$ROOT/omnieval_v3/manifests/FROZEN_MANIFEST_V3.json" \
  --validation "$OUT/manifest_validation.json" \
  --manifest-index "$MANIFEST_DIR/MANIFEST_INDEX.json"

step 06_execution_matrix "$PY" -I "$ROOT/omnieval_v3/preparation/build_execution_matrix.py" \
  --p1-summary "$ROOT/omnieval_v3/manifests/p1_selection_summary.json" \
  --out-json "$OUT/p1_execution_matrix.json" \
  --out-md "$OUT/P1_EXECUTION_MATRIX.md"

step 07_model_audit "$PY" -I "$ROOT/omnieval_v3/preparation/model_audit.py" \
  --base /workspace/models/MiniCPM-o-4_5 \
  --fft /workspace/models/MiniCPM-o-4_5-TianBao-FFT-After1792-1xmuq-Step2516 \
  --out "$OUT/model_tensor_audit.json" --hash-shards

step 08_overlap_audit "$PY" -I "$ROOT/omnieval_v3/preparation/overlap_audit.py" \
  --manifest-dir "$MANIFEST_DIR" --training-dir "$TRAINING_DIR" \
  --model "$MODEL" --out-dir "$OUT"

step 09_unit_tests "$PY" -I -m unittest discover -s "$ROOT/omnieval_v3/tests" -v

exit "$FAILED"
