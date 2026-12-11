# TianBao OmniEval V3.2 — Native Full-Duplex & Dual-GPU Deployment

- **Date**: 2026-12-11
- **Model**: MiniCPM-o 4.5 BASE
- **Hardware**: 2 × RTX 3090 24 GiB, WSL2, no NVLink/P2P
- **Backend**: vLLM-Omni 0.28.0+cu129, `127.0.0.1:18030`, native duplex
- **Status**: **PARTIAL_STAGE_DELIVERY / NOT_M1_ACCEPTANCE**
- **Git**: no commit/push/tag/PR performed by this work; user must execute Git operations.

## What this release is

This is a measured native full-duplex and dual-GPU deployment study for the
MiniCPM-o 4.5 BASE model. It extends the V3.1 single-GPU baseline without
retraining, re-exporting, or modifying weights. It is **not** an M1 single-GPU
acceptance result and not a production promotion.

## Headline measurements

| Scenario | N | Success | TTFA_turn P50/P95 (ms) | RTF_gen P50/P95 | max gap P50 (ms) |
|---|---:|---:|---|---|---:|
| D01 fixed greeting | 30 | 30 | 685.7/741.1 | 0.8537/0.8646 | 1756.8 |
| D02 varied real speech | 30 | 30 | -300.3/1241.5 | 0.9754/1.4926 | 1723.8 |
| D02N natural QA | 10 | 10 | -3089.1/-1802.9 | 0.8410/1.2102 | 1340.4 |

- **Success** here means the session produced a decodable audio response; it is not
  answer correctness or turn-taking quality.
- Negative `TTFA_turn` samples: **42**. Negative means early response
  before the final commit; it is not automatically good or bad.
- D01 fixed greeting is stable; D02 varied/long inputs show higher RTF and
  frequent early responses. D06 silence/noise produced false triggers.
- Interruption cancellation was observed, but recovery after barge-in was not
  successful in the current smoke set.
- `TTAP`, real `PlaybackGap`/underrun, and `InterruptionLatency` are **UNAVAILABLE**
  because WSL2 exposes no PCM device. Playback buffer results are **SIMULATED**.
- Stage2 Code2Wav decode time is **UNAVAILABLE** in per-request events.
- Optimization B0/B1 (client input chunk 200→100 ms): **COMPLETE**; B1
  changed TTFA_turn P50 by 8.49% and RTF_gen by -0.41%; keep B0.
  See `OPTIMIZATION_REPORT.md`.

## Architecture

```text
Client PCM16 16 kHz / WebSocket
        -> vLLM-Omni 18030
           Stage0 Thinker      GPU0
           Stage1 Talker       GPU1
           Stage2 Code2Wav     GPU1
        -> 24 kHz PCM to client
```

GPU1 also hosts the display service and was not stopped. This is a module-stage
split, not language-model PP=2.

## What is included

- `DUPLEX_FORMAL_REPORT.md`, `OMNIEVAL_V3_2_STAGE_REPORT.md`
- `DUPLEX_METRIC_DEFINITIONS.md`
- `DUPLEX_CASE_MANIFEST.jsonl`, `DUPLEX_CASE_RESULTS.jsonl`, `DUPLEX_EVENT_TRACE.jsonl`
- `INTERRUPTION_REPORT.md`, `PLAYBACK_BUFFER_REPORT.md`, `STAGE_LATENCY_REPORT.md`
- `GPU_TELEMETRY.csv`, `DUPLEX_METRIC_SUMMARY.json`, `FAILURE_CASES.jsonl`
- `OPTIMIZATION_REPORT.md` / `OPTIMIZATION_SUMMARY.json`
- `reports/charts/` (SVG + PNG)
- `code/` (self-developed harness, analysis, packaging)
- `configs/` (frozen deploy and metric contracts)
- `raw/` and `inputs/` in the full local package only
- `SHA256SUMS`

## What is not claimed

- No M1 single-GPU pass.
- No production readiness or promotion.
- No FullDuplexBench official score (local audio/annotations unavailable).
- No real speaker playback, TTAP, real underrun, or speaker-stop latency.
- No model-autonomous interruption isolation; D04/D05 used `server_vad` and are
  labelled VAD-assisted.
- No Stage2 decode-time decomposition.
- No multi-session concurrency capacity; `max_sessions: 1`, the second simultaneous session did not open (client close/timeout; configured max_sessions=1).
- No Step2516 native-duplex comparison in this release.

## Reproduction

See `REPRODUCIBILITY.md`, `DUPLEX_METRIC_DEFINITIONS.md`, and the code in `code/`.
The public slim package excludes raw audio, raw events, full manifests, and
private model outputs. The full local package retains them for local audit.
