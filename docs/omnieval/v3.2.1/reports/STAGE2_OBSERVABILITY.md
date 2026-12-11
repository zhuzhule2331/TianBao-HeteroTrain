# Stage2 / Code2Wav Observability

- Service: vLLM-Omni 0.28.0+cu129, `127.0.0.1:18030`
- Topology: Stage0 Thinker on GPU0; Stage1 Talker and Stage2 Code2Wav on GPU1.
- Status: **Stage2 per-request time is UNAVAILABLE**.

## 1. What the protocol actually carries

The Realtime `response.speak` / `response.done` metadata contains `stage_metrics` for keys `0` and `1` only. Example from `D01_001`:

- Stage0: `vllm_ttft_ms=133.48`, `vllm_tpot_ms=52.84`, `stage_gen_time_ms=1325.17`
- Stage1: `stage_gen_time_ms=954.32`
- Stage2: no key, no `stage_gen_time_ms`, no `denoise_step_latency_ms`.

The client-side extractor preserves this absence as `stage2_status: UNAVAILABLE` rather than filling a value. Evidence: `DUPLEX_CASE_RESULTS.jsonl`, `DUPLEX_METRIC_SUMMARY.json`.

## 2. Prometheus check

`GET /metrics` exposes the family names:

- `vllm_omni:stage_gen_time_s`
- `vllm_omni:audio_ttfp_s`
- `vllm_omni:audio_rtf`
- `vllm_omni:audio_duration_s`
- `vllm_omni:audio_underrun_s`

On 2026-12-11 13:36 the families had HELP/TYPE lines but **zero samples**. The code path that observes audio metrics is the streaming SSE / chat path (`serving_chat.py` and `metrics/modality.py`), not the native Realtime duplex path. The native path therefore does not give a Stage2 sample even though the metric family exists.

## 3. Code locations checked

- `vllm_omni/entrypoints/omni_base.py` — merges `stage_events` into `stage_durations` and emits `stage_<id>_gen_ms`; this is the data that reaches the Realtime event.
- `vllm_omni/metrics/prometheus.py` — `observe_stage_gen_time(stage, stage_type, gen_time_s)`.
- `vllm_omni/metrics/modality.py` — audio TTFP/RTF/duration observations; TTFP is emitted from the SSE first-packet hook.
- `vllm_omni/experimental/fullduplex/minicpmo45/data_plane.py` — produces audio/text chunks and `audio_duration_ms`; it does not attach a Code2Wav stage timer.
- `vllm_omni/experimental/fullduplex/openai/runtime_bridge.py` — forwards `stage_metrics` from Stage0/Stage1; no Stage2 insertion.

## 4. Low-overhead instrumentation design (not applied to the running service)

A safe patch would add a `perf_counter`/CUDA-event pair around the Code2Wav stage's generate/finalize call, then merge the result into the same `stage_metrics["2"]` object:

```python
t0 = time.perf_counter()
# existing Code2Wav stage call
t1 = time.perf_counter()
stage_metrics["2"] = {
    "stage_id": 2,
    "stage_gen_time_ms": (t1 - t0) * 1000.0,
    "source": "local_instrumentation",
}
```

For a GPU-only measurement, use `torch.cuda.Event(enable_timing=True)` on GPU1 and synchronize only at the stage boundary. This must be applied to the process that actually runs Stage2; changing site-packages while the service is running has no effect.

The patch was **not applied** in this round because:

1. the existing service must not be redeployed during the deadline window;
2. restarting 18030 would invalidate the paired B0/B1 service identity;
3. a fake or estimated Stage2 number is worse than an explicit UNAVAILABLE.

## 5. Measured proxy, clearly separated

For responses that emit audio, the client can measure:

`audio_after_response_created_ms = first response.audio.delta client time - response.created client time`

This includes the Stage2/Code2Wav-to-client path, WebSocket delivery, and client scheduling. It is **not** a pure Stage2 decode time and is reported only as a delivery proxy.

Example D01_001: `response.created` 3228.718 ms, first audio 3234.296 ms → **5.58 ms** after created. Stage1 `stage_gen_time_ms` is 954.3 ms and is reported separately.

## 6. Actual measured stage data in this increment

- Stage0 TTFT / TPOT: available from `stage_metrics["0"]`.
- Stage1 Talker: available from `stage_metrics["1"].stage_gen_time_ms`.
- Stage2: **UNAVAILABLE**.
- GPU0/1: 500 ms `nvidia-smi` telemetry in `GPU_TELEMETRY.csv`.
- Inter-chunk gaps: measured client arrival gaps; they are not equivalent to playback stalls.
