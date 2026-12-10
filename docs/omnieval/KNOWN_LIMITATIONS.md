# Known Limitations — OmniEval V3.1 P1 BASE

## 1. Scope limitations

- **Standard vLLM only.** The run used `vllm 0.28.0+cu129`; it did not use vLLM-Omni. There is no `/v1/duplex` or `/v1/realtime?duplex=1` on this backend.
- **Single GPU only.** Physical GPU1 was used; GPU0's external workload was not touched. No PP=2, no dual-GPU, no Omni stage split.
- **Native audio output not tested.** Audio was input-only. A serialized ASR→LLM→TTS chain is not native duplex and is not claimed.
- **Agent is text-side diagnostic.** No production tool parser, no isolated tool executor, no state assertion. 760 successful HTTP responses are not 760 real task executions.
- **No FFT2516 / Step2516 quality run.** The export exists, but P3 has not started.

## 2. Metric interpretation

- **TPOT is N/A for single-token outputs.** Several media/video groups have one- or two-token answers; their TPOT P50 is not a meaningful decode-latency estimate.
- **SSE chunks are not tokens.** TTFT is first visible content; inter-chunk gap is measured, but per-token ITL is not claimed unless the server emitted token events.
- **19,408 tokens is total KV-cache capacity**, not a per-request context limit. The 4.74× figure is a theoretical capacity estimate at 4096 tokens/request, not a measured concurrency result.
- **4,096 context is a working point.** LongBench_v2 has 0/100 executable rows at 4096; LongBench has 394/500 capacity skips in text quality. 8K/16K/32K/40K are not measured here.
- **Single 4,000-input + 16-output probe passed** in the pilot, but that is not a 40K context result.

## 3. Data and scoring

- **Image/video metrics are local proxies.** Official ChartQA/TextVQA/DocVQA/InfographicVQA/OCRBench/AVQA/MVBench/Video-MME/StreamingBench evaluator packages were not installed. Scores are not official full-split results.
- **DocVQA/InfographicVQA/ChartQA use answer extraction.** The model often explains and ends with `Answer: X`; the archive reports a frozen extraction score for those datasets and preserves the strict full-output score in `summary.json`.
- **OCRBench/OCRBench_v2/TextVQA use strict output matching** because extraction reduced their scores.
- **LongBench uses frozen task-aware proxies** (token F1 / ROUGE-L / normalized exact / edit similarity), not the official LongBench scorer.
- **IFEval** uses the vendored official checker. The first pass hit a bundled NLTK `punkt_tab` error on 64 outputs; those saved outputs were rescored offline with the shim first on `sys.path`. No model request was repeated.
- **VoiceBench wildvoice is unscored** because its official judge is not installed. VoiceBench sd-qa uses a single-reference accuracy proxy.
- **AISHELL/FLEURS CER/WER** are normalized edit-distance metrics; they are not a full official scoring report.
- **Thinking leakage** remains: VoiceBench sd-qa 139/200 and wildvoice 85/200 outputs contained `<think>` despite `enable_thinking=false`. Scores use the stripped visible text; the leak is reported separately.

## 4. Coverage limitations

- **Video is size-capped at 25 MiB.** 359/716 rows were `SKIPPED_SIZE`: StreamingBench 295, Video-MME 63, official assets 1. StreamingBench has only 5 scored rows; Video-MME 27. This is partial local coverage.
- **Text quality**: FollowBench 200 rows were run but have no official judge; LongBench_v2 0/100 executable at 4096; LongBench only 106/500 executable.
- **Real context**: 1/300 HTTP 400 at the 4096 boundary; 140/300 LongBench outputs hit the 128-token generation cap.
- **Audio**: AISHELL only 200 frozen rows; VoiceBench real subset 400; no full-split claims.
- **Agent**: BFCL 298/300, LoCoMo 200/200, LongMemEval 200/200, tau2 50/50, persona 12/12 HTTP-success; all unscored.
- **No official full-split dataset coverage** is claimed for any benchmark.

## 5. Model identity

- 386/399 `llm.*` tensors are byte-changed vs BASE; 13 LLM norm tensors are byte-identical; 1,015 non-LLM tensors are identical; 0 NaN/Inf. Byte change does not mean every element changed.
- The export report's `updated_tensors=399` is the considered set, not a bytewise-different count.
- FFT2516 was not loaded in this run. P3 must load and smoke it.

## 6. Archive limitations

- The public slim package excludes raw model outputs, full third-party manifests, media, private corpora, and server logs.
- The full local package is not a public redistribution license. Public dataset licenses remain the responsibility of the original sources.
- The full package includes only metadata/closeout records from training; no training data or weights.
