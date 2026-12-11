# V3.2.1 Interruption and Recovery Report

- Scope: 3 paired D04 barge-in cases and 3 paired D05 modify-intent cases.
- B0: native policy, server VAD only for barge/modify.
- B1: forced listen during the second user segment, 1200 ms release silence, bounded client `response.create` probe.
- No real playback device: the old speaker-stop time remains **UNAVAILABLE**.

## 1. Event chain and what is measured

1. Second user segment starts — client monotonic time; measured.
2. Server VAD `speech_started` — server event; measured.
3. Old response is cancelled — `response.done(status=cancelled, reason=turn_detected)`; measured.
4. Old audio is cleared — client did not drive a player; **not executed**.
5. Old speaker actually stops — **UNAVAILABLE**.
6. New response is created — measured.
7. New audio arrives — measured.
8. New speaker starts — **UNAVAILABLE**; no device.

The table's `cancel_after_seg2_ms` is the server cancellation proxy, not the actual speaker-stop latency.

## 2. Results

| Arm | Case | Cancel after 2nd segment | New response | New audio after final commit | Status | Manual semantic |
|---|---|---:|---:|---:|---|---|
| B0 | D04_001 | 416.5 ms | no | — | cancelled, no recovery | fail |
| B0 | D04_003 | 429.4 ms | no | — | cancelled, no recovery | fail |
| B0 | D04_004 | 634.3 ms | no | — | cancelled, no recovery | fail |
| B0 | D05_001 | 427.7 ms | no | — | cancelled, no recovery | fail |
| B0 | D05_003 | 431.8 ms | no | — | cancelled, no recovery | fail |
| B0 | D05_004 | 427.4 ms | no | — | cancelled, no recovery | fail |
| B1 | D04_001 | 421.2 ms | yes | 1297.6 ms | second response completed | gibberish |
| B1 | D04_003 | 431.6 ms | yes | 1383.4 ms | second response completed | plausible |
| B1 | D04_004 | 635.5 ms | yes | 1506.3 ms | second response completed | plausible fragment |
| B1 | D05_001 | 434.4 ms | yes | 1232.8 ms | second response completed | appropriate |
| B1 | D05_003 | 430.6 ms | yes | 1372.5 ms | second response completed | gibberish |
| B1 | D05_004 | 419.9 ms | yes | 1406.1 ms | second response completed | appropriate |

Summary:

- B0: old response cancelled 6/6, new response 0/6.
- B1: old response cancelled 6/6, new response 6/6; manual semantic 4/6 (D04 2/3, D05 2/3).
- B1 new audio after final commit: 1.23–1.51 s. This includes the 1.2 s release gate and model generation; it is not a speaker-stop latency.

## 3. Root cause

B0's post-cancel event stream contains `response.listen` but no new `response.created`; the WebSocket is alive and the second commit is accepted. The model's next turn stays in listen mode. This is not evidence of a dead session; it is a turn-release/model-turn-taking failure.

B1 changes the control input: while the second segment is active, appends carry `force_listen=true`; a 1200 ms silence releases the latch. New model turns then speak. This is a **system-layer** recovery, not a model-native barge-in improvement.

## 4. What cannot be claimed

- "Old audio stopped in 421 ms": no playback device; only server cancellation is measured.
- "Model autonomously detected the interruption": D04/D05 used `server_vad`.
- "6/6 semantically correct": manual review found 4/6 plausible; two recovered responses were gibberish.
- "B1 is free": it adds 1.2 s release silence and changes the listen/speak control signal.
