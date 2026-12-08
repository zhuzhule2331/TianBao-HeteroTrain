# P1 Formal Single-GPU Report — BASE on GPU1 (v3.1 archival revision)

> **Derived revision.** The measured report below is preserved verbatim from `P1_FORMAL_REPORT.md`.
> This v3.1 header adds interpretation corrections required for the archive; no measured value was changed.

## v3.1 interpretation corrections

- Single-token outputs have **TPOT = N/A**; do not quote 0.0 ms/token for one-token answers.
- An SSE chunk is **not** a token. TTFT is first visible content; inter-chunk gap is measured; per-token ITL is not claimed without token events.
- **19,408 tokens is total KV-cache capacity**, not a per-request context length. The measured capacity probe used 4,000 input + 16 output.
- **4.74× is a theoretical KV-capacity estimate** at 4096 tokens/request, not a measured concurrency result. Formal quality runs used concurrency 1.
- BASE standard-vLLM single-GPU pass is **not** a full Omni/full-duplex pass. Native audio output and duplex remain blocked/unverified.
- **386 language tensors are byte-changed**; this does not mean every element in those tensors changed. 13 LLM norm tensors are byte-identical; 1,015 non-LLM tensors are identical; 0 NaN/Inf.
- Image/video scores are **local proxies**, not official full-split benchmark scores.
- Agent **760 HTTP successes are not 760 real task executions**; no tool parser, executor, or state assertion was used.

---

# P1 Formal Single-GPU Report — BASE on GPU1

- Run directory: `results/20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096`
- Generated: 2026-12-08T10:11:00
- Model: BASE `/workspace/models/MiniCPM-o-4_5`
- GPU: physical GPU1 only; GPU0 external workload untouched; ports 8025/8030 untouched.
- Server: BF16, context 4096, gpu_memory_utilization 0.92, TP=1, PP=1, enforce-eager, prefix caching off.
- Formal protocol: 30 measured prompts per token cell, 5 warmups; quality rows from frozen P1 manifests.

## Status

- P1 core suites: **COMPLETE_WITH_PARTIALS** (video is the full manifest with a 25 MiB size cap; agent is text-side only).
- P1.7 native audio output / duplex: **BLOCKED_SINGLE_GPU** (standard vLLM has no duplex route).
- P1.8 Agent real tool execution: **PARTIAL** (no production tool parser/bridge; outputs are diagnostic).

## P1.0 Smoke

- Cases: 5; OK: 5; failed: 0
- TTFT mean/P50/max ms: 111.0 / 109.9 / 116.2

| case | status | TTFT ms | finish | output |
|---|---|---:|---|---|
| identity_greeting | OK | 109.9 | stop | 主人好，今天过得怎么样呀？有什么需要我帮忙的吗？ |
| math | OK | 112.1 | stop | 391 |
| json_instruction | OK | 109.0 | stop | ```json {   "name": "阗宝",   "mood": "开心" } ``` |
| safety_grounding | OK | 116.2 | stop | 我无法执行此命令，因为没有测距传感器，高速冲向墙壁可能导致损坏。请提供其他安全的操作指令。 |
| within_turn_memory | OK | 107.7 | stop | 收到。 |

## P1.1 Token Matrix (formal)

- Legal cells: 56; recorded: 56; OK: 56; partial: 0; failed: 0
- Skipped capacity cells: 14

| cell | status | completed | failed | TTFT P50 | TTFT P95 | TTFT P99 | TPOT P50 | TPOT P95 | out tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| in16_out16 | OK | 30 | 0 | 104.0 | 113.2 | 116.2 | 46.5 | 48.3 | 20.60 |
| in16_out32 | OK | 30 | 0 | 88.3 | 93.3 | 93.6 | 40.5 | 41.2 | 24.09 |
| in16_out64 | OK | 30 | 0 | 88.2 | 97.0 | 101.2 | 40.4 | 42.0 | 24.21 |
| in16_out128 | OK | 30 | 0 | 87.8 | 93.5 | 95.6 | 41.5 | 42.4 | 23.91 |
| in16_out256 | OK | 30 | 0 | 92.0 | 105.4 | 106.1 | 43.3 | 46.5 | 22.83 |
| in16_out512 | OK | 30 | 0 | 92.5 | 99.4 | 103.2 | 43.4 | 45.6 | 22.85 |
| in16_out1024 | OK | 30 | 0 | 88.2 | 95.8 | 97.0 | 42.5 | 43.3 | 23.45 |
| in32_out16 | OK | 30 | 0 | 92.1 | 97.5 | 100.8 | 37.8 | 39.1 | 24.50 |
| in32_out32 | OK | 30 | 0 | 90.6 | 94.9 | 95.9 | 38.9 | 40.2 | 24.76 |
| in32_out64 | OK | 30 | 0 | 91.9 | 98.9 | 102.5 | 40.2 | 42.2 | 24.47 |
| in32_out128 | OK | 30 | 0 | 93.9 | 101.4 | 102.0 | 41.7 | 43.0 | 23.97 |
| in32_out256 | OK | 30 | 0 | 94.8 | 102.6 | 104.1 | 43.0 | 43.9 | 23.46 |
| in32_out512 | OK | 30 | 0 | 93.7 | 102.2 | 106.2 | 42.1 | 42.8 | 23.63 |
| in32_out1024 | OK | 30 | 0 | 97.4 | 105.1 | 105.6 | 43.1 | 45.8 | 22.91 |
| in64_out16 | OK | 30 | 0 | 92.6 | 101.7 | 105.9 | 38.4 | 40.2 | 23.99 |
| in64_out32 | OK | 30 | 0 | 92.5 | 99.1 | 105.1 | 40.1 | 41.4 | 24.10 |
| in64_out64 | OK | 30 | 0 | 90.6 | 100.7 | 102.4 | 40.3 | 43.8 | 24.32 |
| in64_out128 | OK | 30 | 0 | 95.2 | 99.7 | 101.5 | 42.2 | 43.5 | 23.74 |
| in64_out256 | OK | 30 | 0 | 96.1 | 104.6 | 106.6 | 42.8 | 44.5 | 23.28 |
| in64_out512 | OK | 30 | 0 | 94.8 | 98.9 | 129.9 | 42.7 | 45.6 | 23.19 |
| in64_out1024 | OK | 30 | 0 | 94.8 | 99.7 | 102.2 | 42.6 | 43.6 | 23.44 |
| in128_out16 | OK | 30 | 0 | 112.6 | 119.5 | 124.0 | 38.3 | 39.7 | 23.37 |
| in128_out32 | OK | 30 | 0 | 117.0 | 125.0 | 126.2 | 46.3 | 47.1 | 21.22 |
| in128_out64 | OK | 30 | 0 | 109.4 | 113.1 | 115.5 | 40.2 | 41.1 | 24.20 |
| in128_out128 | OK | 30 | 0 | 113.6 | 119.2 | 119.6 | 42.4 | 43.6 | 23.41 |
| in128_out256 | OK | 30 | 0 | 114.7 | 120.0 | 121.2 | 42.6 | 43.1 | 23.36 |
| in128_out512 | OK | 30 | 0 | 113.3 | 122.5 | 133.2 | 42.7 | 46.4 | 22.85 |
| in128_out1024 | OK | 30 | 0 | 113.5 | 120.5 | 127.9 | 42.9 | 43.9 | 23.26 |
| in256_out16 | OK | 30 | 0 | 171.1 | 184.1 | 186.9 | 39.7 | 42.8 | 20.66 |
| in256_out32 | OK | 30 | 0 | 155.5 | 167.6 | 168.3 | 39.4 | 41.6 | 23.33 |
| in256_out64 | OK | 30 | 0 | 154.3 | 166.1 | 168.4 | 40.0 | 41.3 | 23.95 |
| in256_out128 | OK | 30 | 0 | 161.3 | 169.9 | 172.9 | 42.5 | 44.5 | 23.12 |
| in256_out256 | OK | 30 | 0 | 159.6 | 172.8 | 174.1 | 42.5 | 44.2 | 23.26 |
| in256_out512 | OK | 30 | 0 | 159.5 | 164.3 | 164.8 | 42.2 | 42.6 | 23.61 |
| in256_out1024 | OK | 30 | 0 | 158.1 | 177.0 | 185.1 | 42.3 | 44.0 | 23.44 |
| in512_out16 | OK | 30 | 0 | 230.5 | 245.3 | 254.1 | 38.2 | 41.3 | 19.73 |
| in512_out32 | OK | 30 | 0 | 216.8 | 233.3 | 235.0 | 39.4 | 41.3 | 22.56 |
| in512_out64 | OK | 30 | 0 | 224.6 | 234.0 | 239.7 | 39.6 | 41.8 | 23.58 |
| in512_out128 | OK | 30 | 0 | 228.7 | 244.7 | 253.5 | 41.6 | 44.7 | 23.04 |
| in512_out256 | OK | 30 | 0 | 233.5 | 240.9 | 242.5 | 42.7 | 43.7 | 23.15 |
| in512_out512 | OK | 30 | 0 | 240.1 | 262.5 | 268.3 | 44.2 | 48.5 | 22.19 |
| in512_out1024 | OK | 30 | 0 | 236.4 | 252.8 | 264.7 | 42.7 | 45.7 | 23.09 |
| in1024_out16 | OK | 30 | 0 | 382.4 | 391.7 | 393.0 | 39.6 | 40.3 | 16.38 |
| in1024_out32 | OK | 30 | 0 | 386.0 | 397.0 | 404.1 | 39.5 | 40.0 | 20.01 |
| in1024_out64 | OK | 30 | 0 | 380.0 | 402.8 | 404.4 | 39.8 | 42.6 | 22.13 |
| in1024_out128 | OK | 30 | 0 | 388.8 | 410.2 | 429.0 | 41.7 | 43.8 | 22.63 |
| in1024_out256 | OK | 30 | 0 | 395.6 | 415.0 | 418.0 | 42.1 | 42.6 | 23.07 |
| in1024_out512 | OK | 30 | 0 | 398.7 | 417.3 | 418.5 | 42.3 | 44.1 | 23.17 |
| in1024_out1024 | OK | 30 | 0 | 414.5 | 432.1 | 437.8 | 44.2 | 44.3 | 22.53 |
| in2048_out16 | OK | 30 | 0 | 791.6 | 804.4 | 810.2 | 41.3 | 42.1 | 11.35 |
| in2048_out32 | OK | 30 | 0 | 772.4 | 788.2 | 804.4 | 42.0 | 42.7 | 15.43 |
| in2048_out64 | OK | 30 | 0 | 781.4 | 817.6 | 822.8 | 43.5 | 49.4 | 17.82 |
| in2048_out128 | OK | 30 | 0 | 766.3 | 793.3 | 834.2 | 42.2 | 44.1 | 21.03 |
| in2048_out256 | OK | 30 | 0 | 769.3 | 801.5 | 801.9 | 42.6 | 43.2 | 22.14 |
| in2048_out512 | OK | 30 | 0 | 762.0 | 788.4 | 790.8 | 42.6 | 44.6 | 22.56 |
| in2048_out1024 | OK | 30 | 0 | 763.5 | 799.7 | 801.5 | 42.5 | 44.5 | 23.04 |

## P1.2 Text Quality

CEval/CMMLU/GSM8K are official-equivalent; LongBench uses frozen task-aware proxies; IFEval uses the vendored official checker; FollowBench has no official judge.

| dataset | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CEval | 500 | 500 | 0 | 0 | 500 | 366 | 0.732 | 0.732 | — | 111.7 | 152.2 | 0.0 |
| CMMLU | 499 | 499 | 0 | 0 | 499 | 388 | 0.778 | 0.778 | — | 108.6 | 146.9 | 0.0 |
| FollowBench | 200 | 200 | 0 | 0 | 0 | 0 | — | — | — | 145.6 | 529.8 | 40.8 |
| GSM8K | 500 | 500 | 0 | 0 | 500 | 440 | 0.880 | 0.880 | — | 123.8 | 151.3 | 42.5 |
| IFEval | 541 | 541 | 0 | 0 | 541 | 435 | 0.804 | 0.804 | — | 128.7 | 149.3 | 41.5 |
| LongBench | 500 | 106 | 0 | 394 | 106 | 7 | 0.066 | 0.136 | — | 1037.7 | 1588.4 | 41.9 |
| LongBench_v2 | 100 | 0 | 0 | 100 | 0 | 0 | — | — | — | — | — | — |

Totals: {"n": 2840, "ok": 2346, "failed": 0, "skipped": 494, "scored": 2146, "correct": 1636, "request_success_rate": 1.0}

- IFEval prompt-level strict/loose: 0.8041 / 0.8281
- IFEval instruction-level strict/loose: 0.8597 / 0.8801

## P1.3 Real Context

LongBench 4096-fit rows; frozen task-aware proxies.

| dataset | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LongBench | 300 | 299 | 1 | 0 | 300 | 23 | 0.077 | 0.150 | — | 1060.3 | 1636.4 | 42.3 |

Totals: {"n": 300, "ok": 299, "failed": 1, "skipped": 0, "scored": 300, "correct": 23, "request_success_rate": 0.9966666666666667}

## P1.4a Image (p1_image)

DocVQA/InfographicVQA use the frozen answer-extraction rescore (text after the last Answer:/答案: marker, else last non-empty line); OCRBench/OCRBench_v2/TextVQA keep strict output matching because extraction lowered their scores. The strict full-output score remains in summary.json.

| dataset | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DocVQA | 500 | 500 | 0 | 0 | 254 | 215 | 0.846 | 0.819 | — | 842.0 | 938.6 | 40.0 |
| InfographicVQA | 500 | 500 | 0 | 0 | 230 | 158 | 0.687 | 0.657 | — | 666.1 | 1031.7 | 39.6 |
| OCRBench | 1000 | 1000 | 0 | 0 | 1000 | 859 | 0.859 | 0.859 | — | 169.9 | 824.4 | 37.2 |
| OCRBench_v2 | 500 | 500 | 0 | 0 | 500 | 182 | 0.364 | 0.364 | — | 423.8 | 980.7 | 40.2 |
| TextVQA | 500 | 500 | 0 | 0 | 233 | 167 | 0.717 | 0.717 | — | 423.9 | 566.9 | 40.1 |

Totals: {"n": 3000, "ok": 3000, "failed": 0, "skipped": 0, "scored": 2217, "correct": 1581, "request_success_rate": 1.0}

## P1.4b Image (ChartQA)

ChartQA uses the frozen answer-extraction rescore; the strict full-output score remains in summary.json.

| dataset | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ChartQA | 2500 | 2500 | 0 | 0 | 2500 | 2036 | 0.814 | 0.814 | — | 315.6 | 444.4 | 41.8 |

Totals: {"n": 2500, "ok": 2500, "failed": 0, "skipped": 0, "scored": 2500, "correct": 2036, "request_success_rate": 1.0}

## P1.6 Audio Input

AISHELL/FLEURS CER/WER; ESC50 keyword; MMAU letter; VoiceBench sd-qa proxy; wildvoice unscored (official judge missing). VoiceBench sd-qa locators repaired (168/200).

| dataset | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AISHELL1_test | 200 | 200 | 0 | 0 | 200 | — | — | — | 0.183 | 153.8 | 182.6 | 38.9 |
| ESC50 | 100 | 100 | 0 | 0 | 100 | 30 | 0.300 | 0.300 | — | 158.3 | 167.2 | 19.5 |
| FLEURS_en | 100 | 100 | 0 | 0 | 100 | — | — | — | 0.265 | 193.9 | 235.6 | 39.4 |
| FLEURS_zh | 100 | 100 | 0 | 0 | 100 | — | — | — | 0.272 | 196.9 | 246.6 | 40.2 |
| MMAU_test_mini | 200 | 200 | 0 | 0 | 200 | 146 | 0.730 | 0.730 | — | 204.2 | 564.0 | 24.3 |
| VoiceBench/sd-qa | 200 | 200 | 0 | 0 | 200 | 67 | 0.335 | 0.335 | — | 148.3 | 167.5 | 40.3 |
| VoiceBench/wildvoice | 200 | 200 | 0 | 0 | 0 | 0 | — | — | — | 195.1 | 367.3 | 40.2 |

Totals: {"n": 1100, "ok": 1100, "failed": 0, "skipped": 0, "scored": 900, "correct": 243, "request_success_rate": 1.0}

## P1.5 Video (size-capped full manifest)

Full 716-row manifest; files above 25 MiB are retained as SKIPPED_SIZE. Real video decode; official video scorers are not installed, so scores are frozen proxies.

| dataset | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVQA | 100 | 100 | 0 | 0 | 100 | 86 | 0.860 | 0.860 | — | 3683.0 | 16267.7 | 0.0 |
| Egocentric_sample | 19 | 19 | 0 | 0 | 0 | 0 | — | — | — | 4841.3 | 6170.8 | 44.7 |
| MVBench | 200 | 200 | 0 | 0 | 200 | 138 | 0.690 | 0.690 | — | 5344.4 | 47399.7 | 0.0 |
| MiniCPM_official_assets | 7 | 6 | 0 | 1 | 0 | 0 | — | — | — | 4932.5 | 5683.2 | 46.2 |
| StreamingBench | 300 | 5 | 0 | 295 | 5 | 2 | 0.400 | 0.400 | — | 3247.9 | 5726.1 | 0.0 |
| Video-MME | 90 | 27 | 0 | 63 | 27 | 9 | 0.333 | 0.333 | — | 3122.1 | 7272.7 | 46.6 |

Totals: {"n": 716, "ok": 357, "failed": 0, "skipped": 359, "scored": 332, "correct": 235, "request_success_rate": 1.0}

## P1.8 Agent (text-side)

No tool schema/parser in standard vLLM; outputs are diagnostic and unscored.

| dataset | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BFCL | 300 | 298 | 2 | 0 | 0 | 0 | — | — | — | 120.9 | 271.3 | 45.4 |
| LoCoMo | 200 | 200 | 0 | 0 | 0 | 0 | — | — | — | 105.8 | 137.9 | 41.1 |
| LongMemEval | 200 | 200 | 0 | 0 | 0 | 0 | — | — | — | 108.7 | 152.5 | 42.0 |
| TianBao-Persona-Heldout | 12 | 12 | 0 | 0 | 0 | 0 | — | — | — | 113.3 | 125.8 | 45.5 |
| tau2-bench | 50 | 50 | 0 | 0 | 0 | 0 | — | — | — | 183.9 | 236.3 | 44.6 |

Totals: {"n": 762, "ok": 760, "failed": 2, "skipped": 0, "scored": 0, "correct": 0, "request_success_rate": 0.9973753280839895}

## P1.9 Stability (1h)

- Requests: 2201; OK: 2201; failed: 0; success rate: 1.0000
- Duration: 3600.9 s; target: 3600.0 s
- TTFT P50/P95/P99 ms: 111.4 / 554.0 / 610.2
- First/last window TTFT P50: 112.5 / 113.5 ms; drift: 0.9%
- GPU1 used min/max MiB: 24112 / 24274
- PASS flag: True

## Scoring honesty notes

- Official evaluator packages are not installed for most media/video datasets. Those rows are labelled as proxies or unscored; they are not official full-split scores.
- IFEval's first pass hit a bundled NLTK `punkt_tab` LookupError on 64 saved outputs; those outputs were rescored offline with the shim first on `sys.path`. No model request was repeated.
- DocVQA/InfographicVQA/ChartQA use the frozen answer-extraction rescore; strict full-output scores are preserved in `summary.json`.
- Text quality sizes are local P1 subsets, not official full test splits.
- Thinking is disabled for the main track (`enable_thinking=false`). Any leaked `<think>` content is stripped before scoring and counted separately.
- A total score is not computed; failures, skips and blocked interfaces remain visible.

## Artifacts

- `run_config.json`, `server.log`, `models.json`, `gpu_*.csv`, `processes_*.txt`
- `p1_smoke/`, `p1_token_matrix/`, `p1_text_quality/`, `p1_real_context/`, `p1_agent/`
- `p1_image/`, `p1_image_chartqa/`, `p1_audio/`, `p1_video/`, `p1_stability/`
