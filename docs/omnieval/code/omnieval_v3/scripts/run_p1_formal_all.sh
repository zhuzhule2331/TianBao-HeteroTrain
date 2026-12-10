#!/usr/bin/env bash
# Run the formal P1 suites sequentially against an already-running test server.
# Resumable: token cells, text rows, and media rows are skipped when already
# recorded.  The server is not stopped here; stop it after reviewing the report.
set -u

V3=/workspace/benchmark/omnieval_v3
PY=/workspace/.venv/bin/python
RUN="${RUN_DIR:?set RUN_DIR to the formal run directory}"
PROGRESS="$RUN/progress.log"
cd "$V3" || exit 1

log() { echo "$(date -Is) $*" | tee -a "$PROGRESS"; }

if ! curl -sf http://127.0.0.1:18025/v1/models > /dev/null; then
  log "BLOCKED: server on 18025 is not ready"
  exit 2
fi

run_suite() {
  local name="$1"; shift
  log "START $name"
  "$@" >> "$RUN/$name.log" 2>&1
  local rc=$?
  log "END $name rc=$rc"
  return 0
}

log "formal P1 sequence start"

run_suite p1_smoke \
  "$PY" suites/run_p1_smoke.py --out-dir "$RUN/p1_smoke" --base-url http://127.0.0.1:18025

run_suite p1_token_matrix \
  "$PY" suites/run_token_matrix_formal.py \
    --out-dir "$RUN/p1_token_matrix" \
    --base-url http://127.0.0.1:18025 \
    --num-prompts 30 --num-warmups 5 --max-concurrency 1 --timeout 3600

run_suite p1_text_quality \
  "$PY" suites/run_p1_formal_text.py \
    --suite text_quality \
    --manifest manifests/p1_text_quality.jsonl \
    --out-dir "$RUN/p1_text_quality" \
    --base-url http://127.0.0.1:18025 \
    --timeout 300

run_suite p1_real_context \
  "$PY" suites/run_p1_formal_text.py \
    --suite real_context \
    --manifest manifests/p1_real_context.jsonl \
    --out-dir "$RUN/p1_real_context" \
    --base-url http://127.0.0.1:18025 \
    --timeout 300

run_suite p1_audio \
  "$PY" suites/run_p1_formal_media.py \
    --kind audio \
    --manifest manifests/p1_audio_aligned.jsonl \
    --out-dir "$RUN/p1_audio" \
    --base-url http://127.0.0.1:18025 \
    --max-media-mb 25 --max-tokens 256 --timeout 300

run_suite p1_image \
  "$PY" suites/run_p1_formal_media.py \
    --kind image \
    --manifest manifests/p1_image.jsonl \
    --out-dir "$RUN/p1_image" \
    --base-url http://127.0.0.1:18025 \
    --max-media-mb 25 --max-tokens 256 --timeout 300

run_suite p1_image_chartqa \
  "$PY" suites/run_p1_formal_media.py \
    --kind image \
    --manifest manifests/p1_image_chartqa.jsonl \
    --out-dir "$RUN/p1_image_chartqa" \
    --base-url http://127.0.0.1:18025 \
    --max-media-mb 25 --max-tokens 256 --timeout 300

run_suite p1_video \
  "$PY" suites/run_p1_formal_media.py \
    --kind video \
    --manifest manifests/p1_video.jsonl \
    --out-dir "$RUN/p1_video" \
    --base-url http://127.0.0.1:18025 \
    --max-media-mb 25 --max-tokens 256 --timeout 120

run_suite p1_agent \
  "$PY" suites/run_p1_formal_text.py \
    --suite agent \
    --manifest manifests/p1_agent.jsonl \
    --out-dir "$RUN/p1_agent" \
    --base-url http://127.0.0.1:18025 \
    --timeout 300

if [ -f "$RUN/p1_stability/stability_summary.json" ] && \
   "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); raise SystemExit(0 if d.get("pass") else 1)' "$RUN/p1_stability/stability_summary.json"; then
  log "SKIP p1_stability: existing pass=true"
else
  run_suite p1_stability \
    "$PY" suites/run_stability_1h.py \
      --out-dir "$RUN/p1_stability" \
      --base-url http://127.0.0.1:18025 \
      --duration 3600 --gpu 1
fi

log "building report"
"$PY" suites/build_p1_formal_report.py --run-dir "$RUN" >> "$RUN/p1_report.log" 2>&1
log "formal P1 sequence end rc=$?"
