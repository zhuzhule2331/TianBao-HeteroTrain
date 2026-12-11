# V3.2.1 Metric Definitions and Clock Rules

- Time zone for scheduling: Asia/Shanghai (UTC+8).
- Client clock: `time.monotonic()` in `duplex_runner_v321.py`.
- Server event order: `server_event_seq`; server events do not expose a wall clock.
- Engine stage times: `metadata.vllm_omni.stage_metrics[*].stage_gen_time_ms`.
- No server/client clock is subtracted to manufacture a pure compute time.
- No playback device is driven; playback metrics remain **UNAVAILABLE**.

## Paired arms

> The V3.2.1 B0/B1 labels are policy arms. They are not the V3.2 client-chunk B0/B1 (200/100 ms).

### B0 — native policy

`auto_response=true`; `turn_detection` only for D04/D05; source audio is streamed and immediately committed. No `force_listen` steering.

### B1 — system-layer reliability guard

- `turn_detection={"type":"server_vad","interrupt_response":true}` for every case.
- Source audio is appended with explicit `force_listen=true` while the user turn is active.
- A **1200 ms** synthetic trailing silence (labelled `gate_silence_ms`) releases the listen latch and lets server VAD close the utterance.
- If no `input_audio_buffer.speech_started` was observed, B1 does **not** commit the buffer. This is a client-assisted no-speech gate.
- If no response is observed after a bounded wait, the runner arms a `response.create` probe. It is recorded as `response_create_fallback=true`; the probe is not attributed as the cause when a response already started before the probe.
- B1 is **not** a model-native capability improvement.

## Definitions

| Metric | Definition | Status |
|---|---|---|
| `functional_response` | At least one response with decodable audio bytes. Does not imply correctness. | measured |
| `precommit_speak` | `response.speak` before the final commit (B1: after release gate). | measured |
| `early_response` | For normal/pause: any `response.speak` before the source clip ends. For barge/modify, the first response is expected to precede the second segment. | measured |
| `ttfa_after_source_end_ms` | First response audio client time minus end of the last source segment. For B1 this excludes the 1200 ms gate silence. | measured |
| `strict_turn_taking` | No precommit speech **and** a response audio packet at/after source end (D02N/D03). | measured |
| `transport_recovery` | Old response `cancelled` **and** a second response with audio. | measured |
| `semantic_recovery` | Manual transcript/context check that the second response is a sensible continuation. Not an automatic judge. | manually labelled |
| `vad_gated_no_response` | B1 saw no speech events, did not commit, and produced no response. | measured |
| `false_trigger` | A response on silence/noise/background speech when no response was requested. | measured |
| `gate_silence_ms` | Synthetic silence added by the client gate; not source audio. | measured, labelled |
| `response_create_fallback` | The client sent an explicit `response.create` after a bounded wait. | measured, client action |
| `cancel_to_new_audio_ms` | New response first audio client time minus old `response.done(cancelled)` client time. | measured |
| `ttfa_turn_ms` | Existing V3.2 definition: first audio minus final commit. For barge/modify this is not a normal early-answer metric. | measured, context-dependent |
| `TTAP` | Time to actual audible playback. | UNAVAILABLE |
| `InterruptionLatency` | Time until the old speaker actually stops. | UNAVAILABLE |
| Stage2 Code2Wav | Per-request decode time. | UNAVAILABLE |
| `audio_after_created_ms` | First audio client time minus `response.created`; delivery proxy only. | measured proxy |
| `InterChunkGap` | Client arrival gap between audio chunks. Not a playback stall. | measured |

## Classification rules

- D06 B1 success = no speech events, no commit, no response.
- D06 B0 failure = any response audio.
- D04/D05 transport recovery can pass while semantic recovery fails; both are reported.
- D03/D02N strict turn-taking does not judge answer accuracy.
- B1 latency must be reported with the 1200 ms gate and the after-source-end baseline, not compared to a negative TTFA as if earlier were better.
