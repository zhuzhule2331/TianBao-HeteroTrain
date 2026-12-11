# V3.2 Audit Corrections and Frozen-Scope Notes

- Date: 2026-12-11 (Asia/Shanghai)
- Scope: audit of `TianBao-OmniEval-v3.2-Duplex-20261211`
- This file does **not** modify the frozen V3.2 archive or its raw case data.
- All corrections below are carried forward into the V3.2.1 increment.

## 1. 90 cases / 88 functional responses

The V3.2 result file contains **90 case records**. `functional_status == "OK"` is present for **88**; the two `NO_RESPONSE` cases are `D04_002` and `D05_002`.

This is a functional-response count, not a task-success count:

- D01 30/30 functional.
- D02 30/30 functional, but 18/30 emitted speech before the final commit.
- D02N 10/10 functional, but 10/10 emitted speech before the final commit.
- D03 5/5 functional, but only 1/5 strict turn-taking pass.
- D04 4/5 functional, 0/5 strict recovery.
- D05 4/5 functional, 0/5 strict recovery.
- D06 5/5 functional (i.e. all five produced speech), 5/5 false trigger.

Evidence: `DUPLEX_CASE_RESULTS.jsonl`, `DUPLEX_METRIC_SUMMARY.json`.

## 2. D01 is synthetic, not a human recording

D01 uses the cached greeting `input_greeting_16k.wav`, labelled `synthetic_tts` in the manifest. The V3.2 report already states this; the README table must not imply a human speaker.

## 3. D02 / D02N provenance must stay separate

- D02: 25 AISHELL `real_human` clips + 5 VoiceBench `real_or_unknown` clips.
- D02N: 10 VoiceBench `sd-qa` questions, `real_or_unknown`; speaker provenance is not independently verified.

D02 is not a natural conversation corpus; 25 of its 30 clips are read AISHELL sentences. D02N is natural-question audio, not a free dialogue.

## 4. The 42 negative TTFA_turn samples

The V3.2 metric summary has `negative_ttfa_turn.n = 42`. This is a count over **all 90 case records**, not over the 65-response `pooled_normal` cohort.

Breakdown:

| Scenario | Negative TTFA_turn | Note |
|---|---:|---|
| D02 varied real speech | 18 | early speech before final commit |
| D02N natural QA | 10 | early speech before final commit |
| D03 pause | 4 | speech during/after inserted pause, before end |
| D04 barge-in | 4 | first answer began before the second-segment final commit; expected for barge-in, not a normal early answer |
| D05 modify | 4 | same as D04; the first answer began before the second-segment commit |
| D06 false trigger | 2 | two of five false-trigger cases happened to start before final commit |
| **Total** | **42** | |

`pooled_normal` (D01+D02+D03, n=65) contains **22** negative samples: D02 18 + D03 4. The statement "pooled normal 中有 42 个负 TTFA_turn" is incorrect. The correct statement is: "all 90 records contain 42 negative samples; the pooled normal cohort contains 22."

D04/D05 negative values must not be used as evidence of "precognitive normal answering"; they are the first response being interrupted by the second user segment.

## 5. FAILURE_CASES is a strict D03–D06 set, not every early response

`FAILURE_CASES.jsonl` has 19 records:

- D03: 4 `EARLY_SPEAK_DURING_PAUSE`
- D04: 5 (4 `CANCELLED_NO_RECOVERY`, 1 `NO_RESPONSE`)
- D05: 5 (4 `CANCELLED_NO_RECOVERY`, 1 `NO_RESPONSE`)
- D06: 5 `FALSE_TRIGGER`

D02/D02N's 28 early-response cases are **not** in that file because the V3.2 analyzer's expected outcome for those scenarios was `response_to_natural_question`, not "wait for end of turn". That is a taxonomy limitation, not a claim that those cases are acceptable.

V3.2.1 adds `V321_EARLY_RESPONSE_INDEX.jsonl` to enumerate all pre-commit responses separately from the strict D03–D06 failure set.

## 6. GPU peak vs final snapshot

`GPU_TELEMETRY.csv` covers 12:42:34–13:10:18 and is sampled at ~500 ms. The sampled GPU0 peak is **19,461 MiB at 12:56:27** (case D04_003). The final post-experiment snapshot at ~13:27 was **19,543 MiB** while the service was idle.

These are different windows and methods:

- 19,461 MiB = maximum sampled value during the formal batches.
- 19,543 MiB = one final `nvidia-smi` snapshot after the batches, outside the telemetry file.
- The 82 MiB difference is not a contradiction; it reflects allocator state / later snapshot timing.

GPU1 peaks: 18,580 MiB, 75 °C, 188.35 W; GPU1 also hosts the WSL2 display service.

## 7. Slim archive file count

`ARCHIVE_MANIFEST.json` and `OMNIEVAL_V3_2_RELEASE_REPORT.md` say the slim zip has 47 files. Actual `ZipInfo` count is **48 regular files**; `SHA256SUMS` is included. The full tar has **527 regular files** (plus 112 directory entries), while the manifest says 526. Both counts are off by one because the manifest generation excluded the checksum file.

The V3.2.1 audit records the actual counts; the frozen V3.2 bytes are not rewritten.

## 8. FullDuplexBench is present locally

The V3.2 report statement "local only has code, data not downloaded" is wrong. The following local tree exists:

`/workspace/llm/MiniCPM/benchmark/datasets/duplex/FullDuplexBench/`

It contains 7 archives and extracted media under `datasets/_extracted/duplex/`:

| Subset | Samples |
|---|---:|
| v1.0 synthetic_pause_handling | 137 |
| v1.0 synthetic_user_interruption | 200 |
| v1.0 icc_backchannel | 55 |
| v1.5 user_interruption | 200 |
| v1.5 user_backchannel | 98 |
| v1.5 talking_to_other | 100 |
| v1.5 background_speech | 100 |
| **Total** | **890** |

All 890 sample directories contain `input.wav` (plus per-subset annotations such as `pause.json`, `interrupt.json`, `metadata.json`). The `download_selection.json` pins revision `800e9b2d5493880fdd9e3396e9586344ed707ea8`; the README documents per-subset licenses (MIT except ICC terms; CANDOR is not included).

This does **not** mean official FullDuplexBench scoring was run: the scoring code/annotations and model-specific judging were not executed. V3.2.1 may use selected real clips as inputs, but must not claim official benchmark scores.

## 9. Pilot vs D01

The earlier pilot and the D01 formal 30-repeat run are not a controlled optimization comparison. They differ in warm-up, server lifetime, case count and surrounding load. No performance change between them should be attributed to a code or configuration optimization.

The only controlled comparison is B0/B1 client input chunking (200 → 100 ms), N=10 per arm, same BASE/D01 input/seed, sequential non-interleaved. It remains a **negative result**.

## 10. Runtime / service identity

- Reported original PID: 1361527.
- Final PID after the barge-in cleanup restart: 1429230.
- Config SHA256: `4b72777e53be3db02ceaded94be39a66efee51c14ed219ac249019047f91c50f`.
- Model root: `/workspace/models/MiniCPM-o-4_5` (BASE).
- Endpoint: `ws://127.0.0.1:18030/v1/realtime?duplex=1`.
- 8025/8030 were not touched; GPU1 display service was not stopped.

## 11. What the V3.2 data cannot support

- Real TTAP, real playback gaps/underruns, or actual speaker-stop latency: no PCM playback device in WSL2.
- Stage2 Code2Wav per-request decode time: not present in the Realtime event `stage_metrics`.
- "Model-autonomous interruption" as a generic claim: D04/D05 used `server_vad`; cancellation is VAD/server-assisted.
- "Recovery success" from `response.done(cancelled)` alone: the V3.2 cases often had no new response.
- Any FullDuplexBench official metric: data present, official scoring not run.
