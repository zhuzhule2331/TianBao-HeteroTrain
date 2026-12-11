# TianBao OmniEval V3.1 — P1 BASE Single-GPU Baseline

> **V3.2 addendum:** native full-duplex / dual-GPU results are in
> [`v3.2/README.md`](v3.2/README.md). They do not change the V3.1 single-GPU baseline
> or constitute an M1 pass.
>
> **V3.4 addendum (2026-12-11):** multimodal retention and final stage are in
> [`v3.4/README.md`](v3.4/README.md). Visual ChartQA is retained; Step2516 audio
> ASR is degraded; Base+System Prompt does not reproduce the persona. PARTIAL.
>
> **V3.3 addendum (2026-12-11):** Base/QLoRA/Step2516 regression results are in
> [`v3.3/README.md`](v3.3/README.md). Step2516 is not a deployment candidate;
> see the report for GSM8K/IFEval regressions and the PARTIAL scope.
>
> > **V3.2.1 addendum (2026-12-11):** paired B0/B1 reliability guard, audit
> corrections, and failure evidence are in
> [`v3.2.1/README.md`](v3.2.1/README.md). B1 is a client-assisted VAD/turn gate,
> not a model-native improvement; real playback and Stage2 per-request timing
> remain unavailable.

**Archive:** `TianBao-OmniEval-v3.1-P1-Base-20261208`  
**Run ID:** `20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096`  
**Date:** 2026-12-08  
**Model:** MiniCPM-o 4.5 BASE (`/workspace/models/MiniCPM-o-4_5`)  
**Role:** post-training evaluation of the TianBao HeteroTrain language backbone on one consumer GPU.

This is the P1 BASE baseline of the OmniEval V3 evaluation chain. It is a **measured single-GPU standard-vLLM baseline**, not a full Omni/duplex result and not an official full-split benchmark publication.

## Status

| Phase | Status |
|---|---|
| P0 environment / model / data audit | **COMPLETE** (PASS_WITH_PARTIALS / PASS_WITH_DISCREPANCY) |
| P1 standard vLLM BASE, single GPU | **COMPLETE_WITH_PARTIALS** |
| P1 native Omni / duplex | **BLOCKED_SINGLE_GPU / NOT_RUNTIME_TESTED** |
| P1 Agent | **TEXT_SIDE_DIAGNOSTIC_ONLY** |
| P2 historical LoRA review | **PENDING** |
| P3 Step2516 evaluation | **NOT_STARTED** |
| M1 acceptance | **NOT_STARTED** |

## Measured baseline configuration

| Item | Value |
|---|---|
| GPU | 1 × RTX 3090 24 GiB (physical GPU1; GPU0 external workload untouched) |
| Backend | vLLM 0.28.0+cu129, Python 3.12.14, torch 2.13.0+cu129 |
| Precision | BF16 |
| Context | 4096 tokens |
| GPU memory utilization | 0.92 |
| TP / PP | 1 / 1 |
| Execution | `--enforce-eager`, prefix caching off |
| Model loading | 17.14 GiB |
| KV cache | 19,408 tokens total; 4.74× theoretical capacity at 4096 tokens/request |
| Endpoint | loopback `127.0.0.1:18025`; production 8025/8030 untouched |
| Main sampling | temperature 0, top_p 1, seed 42; `enable_thinking=false` |

## Headline results

- **56/56 legal token-matrix cells** at 4096, each with 5 warmups + **30 measured prompts**, **1,680/1,680 measured requests successful**.
- Short-input TTFT P50 about **88–120 ms**; TPOT P50 range **37.8–46.5 ms/token**.
- 2048→64: TTFT P50 **781 ms**, TPOT P50 **43.5 ms**.
- Text: GSM8K **88.0%**, C-Eval **73.2%**, CMMLU **77.8%**, IFEval prompt strict **80.4%**.
- Image: ChartQA **81.4%**, OCRBench **85.9%**, DocVQA **84.6%** (answer-extracted proxy), TextVQA **71.7%**.
- Audio input: AISHELL CER **0.183**, FLEURS-zh CER **0.272**, FLEURS-en WER **0.265**, MMAU **73.0%**.
- Video: AVQA **86.0%**, MVBench **69.0%**; StreamingBench/Video-MME are size-capped local subsets.
- 1-hour soak: **2,201/2,201 successful**, TTFT P50 **111.4 ms**, drift **+0.9%**, PASS.
- P0 CPU metric/engineering tests: **38/38**.

## Charts

![TTFT vs input tokens](docs/images/ttft_vs_input.svg)

![TPOT heatmap](docs/images/tpot_heatmap.svg)

![Capability scores](docs/images/capability_scores.svg)

![1-hour stability](docs/images/stability_1h.svg)

PNG copies are in `docs/images/`. All charts are generated from the saved run data, not from hand-entered values.

## What is included

- Self-developed evaluation code: `core/`, `adapters/`, `suites/`, `preparation/`, `scripts/`, `configs/`, `tests/`.
- Frozen P0/P1 manifests and dataset version records (full archive only).
- P0 environment/model/data/leakage audits and the 38-test CPU log.
- Formal P1 token matrix, text quality, real context, image/ChartQA, audio, video, agent text-side diagnostics, and 1-hour stability.
- Raw request outputs, streaming events, logs, GPU telemetry, run config, and failure/skip records (full archive only).
- Aggregated CSVs and the derived v3.1 report in this public release.

## What is not claimed

- No native audio output or native full-duplex on the standard vLLM backend.
- No real Agent tool execution or terminal-state reliability claim.
- No official full-split media/video scores; proxy scores are labelled.
- No FFT2516 / Step2516 quality result in this archive.
- No dual-GPU, PP=2, or Omni stage deployment.
- No model weights, checkpoints, third-party datasets, private corpora, or credentials are included.

## Repository layout

```text
README.md
PROJECT_STATUS.md
KNOWN_LIMITATIONS.md
REPRODUCIBILITY.md
P0_SUMMARY.md
P1_FORMAL_REPORT.md
P1_FORMAL_REPORT_v3.1.md
DATA_LEAKAGE_SUMMARY.md
EVIDENCE_INDEX.md
data/
  BASELINE_RESULTS.csv
  TOKEN_MATRIX.csv
  DATASET_STATISTICS.csv
docs/
  RUNBOOK.md
  images/
reports/
  20261206_p0_v3/       # selected P0 summaries
  20261208_p1_formal/   # formal P1 report and runbook
code/
  omnieval_v3/          # self-developed evaluation source
plans/
  MiniCPM_o45_EVALUATION_CHAIN_V3.md
  MiniCPM_BENCHMARK_PLAN_V2.md
```

The full local research package additionally contains `manifests/`, `results/`, and `training_context/`.

## Reproduction

See `REPRODUCIBILITY.md` and `docs/RUNBOOK.md`. The server was stopped after the run; no model was left loaded.

## Boundaries

- No training, continuation, retraining, or export was performed.
- No model weight or checkpoint was modified.
- Production ports 8025/8030 were not touched.
- The full archive is local research evidence; the public slim package excludes raw model outputs, full third-party items, media, private corpora, and server secrets.

## Public path convention

The public slim release uses `/workspace/benchmark`, `/workspace/models`, `/workspace/.venv`, and `/workspace/loratrain` as generic placeholders. Replace `/workspace` with your local root; the original private run used a different absolute path. No server hostname, private path, or credential is included.
