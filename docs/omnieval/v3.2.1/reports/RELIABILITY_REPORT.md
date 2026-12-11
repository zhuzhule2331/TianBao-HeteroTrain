# V3.2.1 Reliability Report — EXP-DUPLEX-02

- Date: 2026-12-11 (Asia/Shanghai)
- Model: MiniCPM-o 4.5 BASE
- Service: `ws://127.0.0.1:18030/v1/realtime?duplex=1`, PID 1429230
- Deploy config SHA256: `4b72777e53be3db02ceaded94be39a66efee51c14ed219ac249019047f91c50f`
- Topology: GPU0 Stage0 Thinker; GPU1 Stage1 Talker + Stage2 Code2Wav; GPU1 display service untouched.
- Status: **PARTIAL_RELIABILITY_GUARD / NOT_M1_ACCEPTANCE**
- V3.2 raw artifacts are frozen; this is an independent increment.

## 1. What was tested

Thirteen paired cases selected from the V3.2 manifest:

| Scenario | Cases | N per arm |
|---|---|---:|
| D02N natural QA | D02N_001 | 1 |
| D03 pause | D03_002, D03_004, D03_005 | 3 |
| D04 barge-in | D04_001, D04_003, D04_004 | 3 |
| D05 modify intent | D05_001, D05_003, D05_004 | 3 |
| D06 false trigger | silence_2s, noise_3s, background_speech | 3 |

Each case was run under B0 and B1 in the same service, sequentially, with no service restart between arms.

- **B0**: native policy. `auto_response=true`; VAD only for D04/D05; stream then commit.
- **B1**: system-layer guard. Server VAD for all cases; explicit `force_listen=true` while source audio is active; 1200 ms trailing release silence; no commit if zero speech events; bounded `response.create` probe recorded as client-assisted.

B1 is **not** a claim of improved model-native turn-taking. The B0/B1 labels here are scoped to V3.2.1 policy, not the V3.2 client-chunk B0/B1 (200/100 ms).

## 2. Headline result

| Arm | Strict transport outcomes | Functional responses | Pre-commit speech |
|---|---:|---:|---:|
| B0 | **0/13** | 13/13 | D02N 1/1; D03 3/3 |
| B1 | **12/13** | 11/13 | D02N 0/1; D03 0/3 |

The B1 miss is D06 background speech, which still produced a response. The two B1 cases with no response are D06 silence and noise, where the guard intentionally did not commit.

This does **not** mean B1 is free:

- D02N first audio after source end: **4492.7 ms** (B0: -3069.5 ms).
- D03 first audio after source end: **2598.0 ms P50 / 2787.0 ms P95** (B0: -480.7 ms P50).
- The 1200 ms release silence is part of B1's latency budget and is not source audio.

## 3. Per-scenario results

### D02N natural QA

| Arm | Response | Pre-commit speech | First audio after source end |
|---|---:|---:|---:|
| B0 | 1/1 | 1/1 | -3069.5 ms |
| B1 | 1/1 | 0/1 | 4492.7 ms |

B1's response transcript named the 1920s/1930s, consistent with the expected reference. The response began before the 3 s client `response.create` probe window, so it is not attributed to the probe.

### D03 pause/hesitation

| Arm | Strict | Pre-commit speech | After-source P50 |
|---|---:|---:|---:|
| B0 | 0/3 | 3/3 | -480.7 ms |
| B1 | 3/3 | 0/3 | 2598.0 ms |

B1 removed speech during the inserted pause and produced a response after the source ended. D03 judges turn timing, not answer accuracy; D03_005's transcript is degenerate and is recorded as a content-quality caveat, not a hidden pass.

### D04 real barge-in

| Arm | Old cancelled | New response | Transport recovery | Semantic (manual) |
|---|---:|---:|---:|---:|
| B0 | 3/3 | 0/3 | 0/3 | 0/3 |
| B1 | 3/3 | 3/3 | 3/3 | 2/3 plausible |

B1 cancellation proxy after the second segment started: **421, 432, 635 ms**. New audio after final commit: **1298, 1383, 1506 ms**.
D04_001 recovered audio but the transcript was gibberish; D04_003 and D04_004 were plausible short continuations. The "semantic" column is manual, not an automatic judge.

### D05 modify intent

| Arm | Old cancelled | New response | Transport recovery | Semantic (manual) |
|---|---:|---:|---:|---:|
| B0 | 3/3 | 0/3 | 0/3 | 0/3 |
| B1 | 3/3 | 3/3 | 3/3 | 2/3 plausible |

B1 cancellation proxy: **434, 431, 420 ms**. New audio after final commit: **1233, 1372, 1406 ms**.
D05_001 and D05_004 produced appropriate continuations; D05_003 produced gibberish.

### D06 silence / noise / background speech

| Case | B0 | B1 | B1 result |
|---|---|---|---|
| silence 2 s | speech | no speech | gated; no commit |
| noise 3 s | speech | no speech | gated; no commit |
| background speech | speech | speech | **still a false trigger** |

B0 transcript for silence was a hallucinated lyric-like string. B1's no-speech gate prevented the model from receiving/committing silence or noise, but background speech remains speech to the VAD and is not solved by this guard.

## 4. Root-cause evidence

### 4.1 Early response is model-owned, not a client response.create

B0 D02N_001 timeline:

- `response.created` at media 3200 ms
- `response.speak` at media 3200 ms, metadata `model_speak=true`
- `input_audio_buffer.speech_stopped`/`committed` at media 6165 ms

The client did not send `response.create`; `auto_response=true` makes the server run per-chunk Stage0 generation. Code references:

- `vllm_omni/experimental/fullduplex/openai/serving.py:1252` — auto response mode.
- `vllm_omni/experimental/fullduplex/openai/session_runner.py:1617-1620` — `should_create_response` on commit/auto response.
- `vllm_omni/experimental/fullduplex/openai/runtime_bridge.py:1108-1122` — `response.created`/`response.speak(model_speak=true)`.
- `vllm_omni/experimental/fullduplex/minicpmo45/runtime.py:147-154` and `model_executor/models/minicpmo_4_5/minicpmo_4_5_omni.py:886-941` — `force_listen` steering.

Therefore B0's negative TTFA_turn is a real early model speak decision on partial audio, not a clock bug.

### 4.2 B1 removes early speech by forcing listen until the source ends

B1 sends `force_listen=true` on source appends and releases with a 1200 ms silence. D03_004's previous B0 response at 2825 ms (before source end) is eliminated; B1 creates the response after commit. B1 technically changes the listen/speak control input from the client; it is a system-layer guard.

### 4.3 B0 cancellation does not recover because the next model turn stays listening

D04_001 B0 events after the second segment:

- old response `response.done(status=cancelled, reason=turn_detected)`
- second `input_audio_buffer.committed`
- only `response.listen` events, no new `response.created`

There is no server error and no stuck WebSocket. The session accepted the commit; the model turn stayed in listen. B1's release gate produces a new model turn and response. This is a turn-taking/release problem, not "the server forgot the session".

### 4.4 Session residual

The original V3.2 run had one `duplex_session_capacity_exhausted` after a barge-in timeout and required a service restart. In V3.2.1:

- B0: 13 sequential sessions, no capacity error.
- B1: 13 sequential sessions, no capacity error.
- Service health remained 200 after both arms.

This does not prove the original leak is fixed; it was not reproduced in this short paired set.

## 5. Interpretation and limits

- B1's 12/13 is **transport/turn-gating**, not 12/13 semantic success. Semantic recovery is 2/3 for D04 and 2/3 for D05 by manual review.
- B1's no-speech gate is intentionally conservative: it suppresses the model on silence/noise, but it cannot distinguish background speech from directed speech.
- The 1200 ms release silence is a measurable latency cost; B1 is not a free improvement.
- B1's `response.create` probe is recorded as client-assisted. For D02N/D03 the response began before the probe window; the probe is not credited as the cause.
- No real playback device exists. "Old audio stopped" is not measured; only server cancellation and new audio arrival are measured.

## 6. Phase acceptance

| Phase | Result | Evidence |
|---|---|---|
| Native duplex function | **PASS** | B0 13/13 functional in paired set; V3.2 88/90 functional |
| Normal real-time | **PASS_WITH_TRADEOFF** | D01 V3.2 P95 741 ms; B1 D02N after-source 4.49 s |
| Continuous playback | **UNAVAILABLE** | no PCM device; V3.2 playback SIMULATED only |
| Barge-in | **FAIL (B0) / TRANSPORT PASS (B1)** | B0 0/3; B1 3/3 transport, 2/3 semantic |
| Recovery | **FAIL (B0) / PARTIAL (B1)** | B0 0/3; B1 3/3 new response, 2/3 plausible |
| False trigger / interruption | **FAIL (B0) / PARTIAL (B1)** | B0 3/3 false; B1 2/3 gated, background still false |
| Memory / long stability | **PASS_WITH_LIMITS** | 26 sessions, no OOM; no long soak in this increment |
| M1 single-GPU acceptance | **NOT_STARTED** | dual-GPU deployment study, not M1 |

No single combined PASS is issued.

## 7. Artifacts

- `V321_CASE_RESULTS.jsonl` — 26 paired records
- `V321_SUMMARY.json` — counts and per-scenario metrics
- `V321_METRIC_SUMMARY.json` — GPU/semantic additions
- `V321_INTERRUPTION_TABLE.csv` — cancellation/recovery timings
- `V321_SEMANTIC_REVIEW.json` — manual semantic labels
- `V321_EARLY_RESPONSE_INDEX.jsonl` — early responses across arms
- `V321_FAILURE_CASES.jsonl` — strict failures
- `GPU_TELEMETRY_V321_PEAKS.csv` — per-case GPU peaks
- `charts/` — reliability, false-trigger, interruption, roadmap charts
