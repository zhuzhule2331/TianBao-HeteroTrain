# V3.2.1 Stage Latency and Dual-GPU Notes

- Context: 13 paired B0/B1 cases, not the full V3.2 90-case distribution.
- Stage values come from `response.speak` / `response.done` metadata `stage_metrics`.
- Client values use `time.monotonic()`; no server wall clock is available.

## 1. Engine-reported stages

Responses with Stage0/Stage1 metrics:

| Arm | N | Stage0 TTFT P50/P95 | Stage0 TPOT P50/P95 | Stage1 gen P50/P95 |
|---|---:|---:|---:|---:|
| B0 | 7 | 138.3 / 148.3 ms | 53.2 / 54.0 ms | 1325.4 / 1901.8 ms |
| B1 | 11 | 151.6 / 191.8 ms | 55.0 / 57.2 ms | 1363.0 / 2251.5 ms |

Stage1 values are cumulative `stage_gen_time_ms` for the Talker units attached to the response; they are not a first-audio timestamp. B0/B1 have different case mixes and are not a clean optimization pair.

## 2. Stage2 / Code2Wav

Per-request Stage2 time is **UNAVAILABLE** in the Realtime `stage_metrics` (only keys 0 and 1 are present). Prometheus `stage_gen_time_s` / `audio_ttfp_s` had no samples for the native duplex path. See `STAGE2_OBSERVABILITY.md`.

Measured delivery proxy, not pure Stage2:

| Arm | N | first audio after `response.created` P50 | max |
|---|---:|---:|---:|
| B0 | 13 | 4.6 ms | 6.1 ms |
| B1 | 11 | 4.9 ms | 5.6 ms |

This proxy includes Code2Wav-to-client, WebSocket and client scheduling. It cannot be called Stage2 decode time.

## 3. Inter-chunk gaps vs playback

V3.2 D01_001 had four output chunks:

| Chunk | Audio duration | Client arrival gap from prior |
|---|---:|---:|
| 1 | 0.84 s | — |
| 2 | 1.00 s | 1.01 s |
| 3 | 1.00 s | 0.73 s |
| 4 | 1.28 s | 1.71 s |

A gap is not a playback stall by itself: the client arrives with a whole chunk of audio. The simulated buffer in V3.2 still showed underrun, but that is **SIMULATED**; no PCM device was used.

## 4. GPU telemetry

Per-case `nvidia-smi` peaks across the 13 paired cases:

| Arm | GPU | Peak memory | Max util | Max temp | Max power |
|---|---|---:|---:|---:|---:|
| B0 | 0 | 19,545 MiB | 98% | 58 °C | 169.96 W |
| B0 | 1 | 18,473 MiB | 95% | 72 °C | 187.17 W |
| B1 | 0 | 19,545 MiB | 98% | 58 °C | 156.93 W |
| B1 | 1 | 17,693 MiB | 96% | 74 °C | 174.34 W |

GPU1 includes the WSL2 display service. These are 500 ms samples, not kernel-level counters. The V3.2 full telemetry remains the longer time series; V3.2.1 adds only per-case peaks.

## 5. What this supports

- Stage0/Stage1 are observable and show the Talker is the dominant engine-reported stage in these cases.
- Stage2 cannot be attributed; no number is invented.
- Audio delivery after `response.created` is fast in this sample (single-digit ms), so the long pre-audio period is not explained by the last Code2Wav-to-client hop alone.
- GPU utilization is bursty, not saturated; no claim of PCIe being the bottleneck is made.
