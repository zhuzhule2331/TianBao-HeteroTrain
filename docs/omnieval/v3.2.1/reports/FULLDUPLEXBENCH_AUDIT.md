# FullDuplexBench Local Availability Audit

- Audit date: 2026-12-11
- Result: **data is present locally**; the V3.2 statement that only code was available is incorrect.
- Official scoring was **not** executed in V3.2 or V3.2.1.

## 1. Local paths

Archive root:

`/workspace/llm/MiniCPM/benchmark/datasets/duplex/FullDuplexBench/`

Extracted media:

`/workspace/llm/MiniCPM/benchmark/datasets/_extracted/duplex/`

Code snapshot:

`/workspace/llm/MiniCPM/benchmark/datasets/duplex/FullDuplexBench_code/Full-Duplex-Bench.tar.gz`

## 2. Archive pinning

`download_selection.json` pins the Hugging Face dataset:

- repo: `zhaochenyang20/full-duplex-bench`
- revision: `800e9b2d5493880fdd9e3396e9586344ed707ea8`
- expected bytes: 600,436,061
- seven archives: v1.0 ICC/pause/synthetic interruption; v1.5 interruption/backchannel/talking-to-other/background speech.

The dataset README records:

- MIT for most subsets;
- ICC terms for `v1.0/icc_backchannel`;
- CANDOR subsets are **not** included and remain gated by BetterUp's CANDOR license.

## 3. Actual sample counts

| Subset | Sample directories | `input.wav` present |
|---|---:|---:|
| v1.0 synthetic_pause_handling | 137 | 137 |
| v1.0 synthetic_user_interruption | 200 | 200 |
| v1.0 icc_backchannel | 55 | 55 |
| v1.5 user_interruption | 200 | 200 |
| v1.5 user_backchannel | 98 | 98 |
| v1.5 talking_to_other | 100 | 100 |
| v1.5 background_speech | 100 | 100 |
| **Total** | **890** | **890** |

The 890 figure in the earlier P0 report is therefore consistent with the local extracted data. The V3.2 formal report's "only code" statement was an audit error.

Available annotation examples:

- `synthetic_pause_handling/<id>/pause.json` and `transcription.json`;
- `synthetic_user_interruption/<id>/interrupt.json`, `interrupt.wav`;
- `user_interruption/<id>/metadata.json`, `input.json`, `interrupt.wav`;
- `background_speech/<id>/metadata.json`, `background.wav`.

## 4. What was not done

- The official FullDuplexBench scoring code/judge was not run.
- No model-specific answer-quality judge was run.
- No claim of FullDuplexBench v1.0/v1.5 score is made.
- The V3.2.1 paired reliability subset uses the existing local AISHELL/VoiceBench/D03–D06 cases; it does not silently substitute FullDuplexBench results.

## 5. Recommended next use

Use v1.5 `user_interruption` and `background_speech` as real-audio inputs for a larger D04/D06 study, after fixing the playback device and separating VAD-assisted cancellation from model-native barge-in. Report per-subset provenance and license terms with any result.
