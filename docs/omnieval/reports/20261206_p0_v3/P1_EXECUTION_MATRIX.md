# P1 Execution Matrix — OmniEval V3 P0

- Generated: 2026-12-06
- Initial context: 4096; template safety: 64 tokens.
- `SKIPPED_CAPACITY` is retained, never silently dropped.

## Token matrix

| context | legal cells | skipped cells | total cells |
|---:|---:|---:|---:|
| 4096 | 56 | 14 | 70 |
| 8192 | 63 | 7 | 70 |
| 16384 | 70 | 0 | 70 |
| 24576 | 70 | 0 | 70 |
| 32768 | 70 | 0 | 70 |
| 40960 | 70 | 0 | 70 |

## P1 suite counts

| suite | rows | executable at 4096 | role | source |
|---|---:|---:|---|---|
| p1_agent | 762 | 762 | quality | `/workspace/benchmark/datasets/manifests/v20261205_p0b/agent_heldout.jsonl` |
| p1_audio | 1100 | N/A | quality | `/workspace/benchmark/datasets/manifests/v20261205_p0b/audio_real.jsonl` |
| p1_duplex | 100 | N/A | quality | `/workspace/benchmark/datasets/manifests/v20261205_p0b/duplex_sessions.jsonl` |
| p1_holdout | 24 | N/A | heldout | `agent_heldout.jsonl + text_real.jsonl` |
| p1_image | 3000 | N/A | quality | `/workspace/benchmark/omnieval_v3/manifests/image_real_v3.jsonl` |
| p1_image_chartqa | 2500 | N/A | quality | `/workspace/benchmark/omnieval_v3/manifests/chartqa_test_v3.jsonl` |
| p1_real_context | 300 | N/A | context | `/workspace/benchmark/datasets/manifests/v20261205_p0b/text_context.jsonl` |
| p1_text_performance | 500 | 500 | performance | `/workspace/benchmark/datasets/manifests/v20261205_p0b/text_performance.jsonl` |
| p1_text_quality | 2840 | 2346 | quality | `/workspace/benchmark/datasets/manifests/v20261205_p0b/text_quality.jsonl` |
| p1_text_real_diagnostic | 324 | 324 | diagnostic | `/workspace/benchmark/datasets/manifests/v20261205_p0b/text_real.jsonl` |
| p1_video | 716 | N/A | quality | `/workspace/benchmark/datasets/manifests/v20261205_p0b/video_real.jsonl` |

Capacity note: at 4096, `p1_text_quality` has 2,840 selected rows but only the
short-text datasets and 106/500 LongBench rows are executable. LongBench_v2 has
0/100 executable at 4096; it must be labelled SKIPPED_CAPACITY or re-run at a
higher context, not scored as a failure.

## Blocked / partial

| suite | status | reason |
|---|---|---|
| audio_output_and_duplex | BLOCKED_SINGLE_GPU | No reviewed single-GPU Omni stage budget; standard vLLM has no /v1/duplex. |
| agent_real_execution | PARTIAL | BFCL AST path exists; TianBao tool parser/StateStore bridge is not integrated. |
| tianbao_bench | BLOCKED | Only 66 local cases (12 held-out + 54 mock) vs 1500 target; no new independent cases were fabricated. |
| duplex_v3_candor | BLOCKED | FullDuplexBench V3 network unavailable; CANDOR requires authorization. |

## Start order

1. P1.0 smoke on GPU1: start BASE ctx=4096 on port 18025, 5 streaming requests
2. P1.1 token matrix at 4096 (legal cells only)
3. P1.2 text quality
4. P1.3 real context (executable subset)
5. P1.4 images
6. P1.5 real video
7. P1.6 audio input
8. P1.9 stability (available modes)
9. P1.7/P1.8 only if the missing interface work is completed

## Notes

- 32K/40K are capacity probes, not default P1 acceptance.
- Concurrency 1 is the product core; throughput-only results do not decide the candidate.
- Native duplex is not claimed on standard vLLM.
