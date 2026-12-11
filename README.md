# TianBao-HeteroTrain — Heterogeneous Full-Parameter LLM Training on Commodity GPUs

[English](README.md) | [简体中文](README.zh-CN.md)

**Research release, not a portable production trainer. CPU-only inspection tools; no weights, corpora, checkpoints, or GPU runtime are included.**

This repository documents an experimental AI Infra training system built for one node with two RTX 3090 24 GiB GPUs in WSL2. It trained the **language backbone** of MiniCPM-o 4.5 — exactly **8,189,195,264 parameters** — to an experimentally committed Step 2516. It is not a full multimodal training result and not a production promotion.

The useful engineering question is narrow and real: **how do you fit an 8.19B full-parameter SFT state into two commodity 24 GiB GPUs when GPU P2P is unavailable?** The answer here combines FSDP2 pageable CPU offload, a small GPU-resident layer set, FP32 CPU master weights, BF16 optimizer moments with stochastic rounding, native CPU/CUDA update paths, and a transactional checkpoint protocol. The repository preserves the evidence boundaries as carefully as the implementation.

## Verified snapshot

| Item | Result | Scope |
|---|---:|---|
| Language parameters | 8,189,195,264 | MiniCPM-o 4.5 language module only |
| Final committed step | 2,516 | Experimental real-corpus SFT |
| Maximum real sequence | 7,939 tokens | Final committed training report |
| Historical fixed-sample 8K ABBA | 141.653759 → 265.394299 input tok/s | H grade; 16,371 inputs / 17 targets |
| Synthetic 32K one-step capacity | 194.569906 s; 336.824955 input tok/s | P10 BF16 + activation offload; optimizer reset |
| Synthetic 40K split-layer inference | 40,952 prompt + 8 decode; 5.625 GiB KV | Capacity experiment, not training |
| Short-eval DP1→DP2 | 216.853948 → 113.247167 s; 1.914873× | 189 cases; 189/189 identical answers |

The full claim ledger is [`benchmarks/claims.json`](benchmarks/claims.json). Machine-readable aggregate values are in [`benchmarks/verified_metrics.json`](benchmarks/verified_metrics.json). Read [`docs/limitations.md`](docs/limitations.md) before quoting any number.

## TianBao OmniEval — Post-training Evaluation

The training backbone above is followed by **TianBao OmniEval V3.1**, a post-training evaluation project for MiniCPM-o 4.5 on a single consumer GPU. It asks whether the trained language backbone can actually serve language, long context, images, audio input, video, and agent-style interactions at usable latency and with honest evidence boundaries.

The first completed baseline is **BASE** on one RTX 3090 24 GiB through the standard vLLM backend. It is deliberately separated from the training engine: no new training, no checkpoint modification, and no production service change.

### Measured single-GPU baseline

| Item | Measured value |
|---|---|
| Hardware | 1 × RTX 3090 24 GiB; BF16; TP=1, PP=1 |
| Backend | vLLM 0.28.0+cu129; eager mode; prefix caching off |
| Context / utilization | 4096 tokens / 0.92 |
| Model loading | 17.14 GiB |
| KV cache | 19,408 tokens total; 4.74× theoretical capacity at 4096 tokens/request |
| Formal token matrix | 56/56 legal cells; 5 warmups + 30 measured prompts each; 1,680/1,680 measured requests successful |
| Short-input latency | TTFT about 88–120 ms; TPOT P50 37.8–46.5 ms/token |
| 2048 → 64 | TTFT P50 781 ms; TPOT P50 43.5 ms |
| GSM8K / C-Eval / CMMLU | 88.00% / 73.20% / 77.76% |
| IFEval prompt strict | 435/541 (80.4%) |
| ChartQA / OCRBench | 2036/2500 (81.4%) / 859/1000 (85.9%) |
| MMAU Test-mini local subset | 146/200 (73.0%) |
| One-hour soak | 2,201/2,201 successful; TTFT P50 111.4 ms; drift +0.9% |
| P0 CPU tests | 38/38 |

![TTFT vs input tokens](docs/omnieval/docs/images/ttft_vs_input.svg)

![TPOT heatmap](docs/omnieval/docs/images/tpot_heatmap.svg)

![Capability scores](docs/omnieval/docs/images/capability_scores.svg)

![One-hour stability](docs/omnieval/docs/images/stability_1h.svg)

### Artifacts and reproduction

- [Detailed OmniEval README](docs/omnieval/README.md)
- [P1 formal report (v3.1 archival revision)](docs/omnieval/P1_FORMAL_REPORT_v3.1.md)
- [Known limitations](docs/omnieval/KNOWN_LIMITATIONS.md)
- [Reproduction notes](docs/omnieval/REPRODUCIBILITY.md)
- [Token matrix CSV](docs/omnieval/data/TOKEN_MATRIX.csv)
- [Baseline results CSV](docs/omnieval/data/BASELINE_RESULTS.csv)
- [Public slim release zip](docs/omnieval/releases/TianBao-OmniEval-v3.1-P1-Base-20261208.zip)

The public artifacts use `/workspace` as a placeholder root and contain no weights, datasets, private corpora, server hostnames, or credentials.

## TianBao OmniEval V3.2 — Native Full-Duplex & Dual-GPU (2026-12-11)

This is a **separate deployment-feasibility study**, not M1 single-GPU acceptance.
It runs the MiniCPM-o 4.5 BASE model on the existing 2 × RTX 3090 vLLM-Omni
service (`127.0.0.1:18030`, module-stage split: Thinker on GPU0, Talker and
Code2Wav on GPU1; GPU1 also hosts the display service and was not stopped).

| Scenario | N | Functional response | TTFA_turn P50/P95 | RTF_gen P50/P95 |
|---|---:|---:|---|---|
| D01 fixed greeting | 30 | 30/30 | 685.7 / 741.1 ms | 0.854 / 0.865 |
| D02 varied real speech | 30 | 30/30 | -300.3 / 1241.5 ms | 0.975 / 1.493 |
| D02N natural QA | 10 | 10/10 | -3089.1 / -1802.9 ms | 0.841 / 1.210 |
| D03 pause/hesitation | 5 | 1/5 | — | — |
| D04 real barge-in | 5 | 0/5 strict | — | — |
| D05 modify intent | 5 | 0/5 strict | — | — |
| D06 false trigger | 5 | 5/5 false | — | — |

“Functional response” means a decodable audio response was produced; it does
not mean answer correctness or good turn-taking.

Key measured failures:

- **Early/interruptive response is common**: 42 negative `TTFA_turn` samples;
  D02N responses often start several seconds before the input ends.
- **Pause handling fails**: D03 4/5 sessions spoke during/after the inserted
  pause before the user finished.
- **Barge-in cancellation works, recovery does not**: D04/D05 4/5 sessions
  cancelled the old response but produced no new reply; one had no response.
- **False triggers**: all D06 silence/noise/background sessions produced speech.
- **No real playback device** in WSL2, so TTAP, real underrun, and
  `InterruptionLatency` are unavailable; playback-buffer results are SIMULATED.
- **Stage2 Code2Wav decode time is unavailable** in per-request events.
- B0→B1 client input chunk (200→100 ms) did not help: TTFA_turn P50 worsened
  +8.5% while RTF_gen improved only -0.4%; keep B0.

![Dual RTX 3090 native-duplex deployment](docs/omnieval/v3.2/reports/charts/duplex_architecture.svg)

![TTFA_turn distribution](docs/omnieval/v3.2/reports/charts/ttfa_distribution.svg)

![RTF_gen distribution](docs/omnieval/v3.2/reports/charts/rtf_distribution.svg)

- [V3.2 README](docs/omnieval/v3.2/README.md)
- [V3.2 stage report](docs/omnieval/v3.2/OMNIEVAL_V3_2_STAGE_REPORT.md)
- [V3.2 duplex formal report](docs/omnieval/v3.2/DUPLEX_FORMAL_REPORT.md)
- [V3.2 public slim zip](docs/omnieval/releases/TianBao-OmniEval-v3.2-Duplex-20261211.zip)

### V3.2.1 — reliability increment (2026-12-11)

A second, independent 13-case paired subset tested the same BASE service under
two policies. **B0** is the native auto-response policy. **B1** adds a
system-layer server-VAD / `force_listen` turn gate, 1200 ms release silence, a
no-speech commit guard, and a labelled client `response.create` probe. B1 is
**client-assisted, not a model-native capability claim**. The B0/B1 labels in this subsection are scoped to V3.2.1 policy; they are not the V3.2 client-chunk B0/B1 (200/100 ms).

| Scenario | N | B0 strict | B1 strict | B1 note |
|---|---:|---:|---:|---|
| D02N natural QA | 1 | 0/1 | 1/1 | first audio 4.49 s after source end; B0 was early |
| D03 pause | 3 | 0/3 | 3/3 | first audio P50 2.60 s after source end |
| D04 barge-in | 3 | 0/3 | 3/3 transport | semantic 2/3; cancel proxy 421–635 ms |
| D05 modify | 3 | 0/3 | 3/3 transport | semantic 2/3; cancel proxy 420–434 ms |
| D06 false trigger | 3 | 0/3 | 2/3 gated | background speech still false |
| **Paired total** | **13** | **0/13** | **12/13** | functional B1 11/13 |

The guard is not free: the 1200 ms release silence is part of B1 latency. It
also changes the listen/speak control input. On D04/D05, recovery audio exists
in 6/6 cases, but only 4/6 were plausible by manual review; two transcripts were
gibberish. Silence and Gaussian noise were gated; background speech was not.

![Reliability comparison](docs/omnieval/v3.2.1/reports/charts/reliability_comparison.svg)

![Early-response gate](docs/omnieval/v3.2.1/reports/charts/early_response_gate.svg)

![Interruption recovery](docs/omnieval/v3.2.1/reports/charts/interruption_recovery_timeline.svg)

![D06 false-trigger gate](docs/omnieval/v3.2.1/reports/charts/false_trigger_gate.svg)

- [V3.2.1 reliability report](docs/omnieval/v3.2.1/reports/RELIABILITY_REPORT.md)
- [V3.2 audit corrections](docs/omnieval/v3.2.1/reports/AUDIT_CORRECTIONS_V32.md)
- [V3.2.1 README](docs/omnieval/v3.2.1/README.md)
- [V3.2.1 public slim zip](docs/omnieval/releases/TianBao-OmniEval-v3.2.1-Duplex-20261211.zip)

Audit corrections that matter for reading V3.2: the **42** negative
`TTFA_turn` samples are across all 90 records; the **65-response pooled normal**
cohort has **22**. D04/D05's negatives are the first answer being interrupted,
not normal early answers. FullDuplexBench is present locally with **890**
samples; official scoring was not run. The frozen V3.2 slim zip actually has
**48 regular files**, and the full tar has **527 regular files**, not 47/526.

### V3.3 — post-training regression and model comparison (2026-12-11)

This is the first **Base vs historical QLoRA V4 vs full-parameter Step2516**
paired text comparison. Base rows reuse the frozen P1 raw outputs for identical
sample IDs; Step2516 and QLoRA use the same frozen prompts and decoding settings.
The QLoRA is a vLLM LoRA adapter on the same Base weights, not a merged model.

| Test | N | Base | QLoRA V4 | Step2516 | Step − Base |
|---|---|---:|---:|---:|---:|
| GSM8K final-number | 100 | **0.89** | 0.87 | **0.65** | **−24.0 pp** |
| IFEval strict (paired) | 89 | **0.820** | 0.854 | **0.685** | **−13.5 pp** |
| C-Eval letter | 100 | 0.72 | 0.72 | **0.76** | +4.0 pp |
| CMMLU letter | 100 | **0.78** | 0.77 | 0.72 | −6.0 pp |
| Persona identity keyword | 24 | 4/24 | 4/24 | **8/24** | +4 rows |
| No-camera state refusal | 2 | 0/2 | 0/2 | **2/2** | +2 rows |

**Step2516 is not a deployment candidate.** It has a large, selective reasoning
and instruction regression: GSM8K −24 pp (Wilson 95% 0.553–0.736 vs Base
0.814–0.937), IFEval −13.5 pp on the paired 89 rows. C-Eval rose 4 pp while CMMLU
fell 6 pp, so this is not uniform knowledge collapse. Its persona/state behavior
improved (identity hits 8/24 vs 4/24; the no-camera cup case is refused instead
of asserting “white”), but that does not offset the reasoning loss.

QLoRA V4 preserves general capability (GSM8K 0.87, IFEval 0.854 paired, C-Eval
0.72, CMMLU 0.77) but does **not** repair the held-out persona/state behavior
(4/24 identity hits, 0/2 state refusals). It is not a general replacement either.

Generation screen: Step2516 GSM8K has no empty/repetition/template flags in the
100-row screen; its 35 errors are coherent-but-wrong reasoning. IFEval has 27%
any-anomaly (19 repetition, 17 truncation; overlapping) vs Base 19%. A
repetition-only guard would miss the math regression.

Representative TTFT (Step2516 GPU0, 3 runs/cell; Base historical GPU1, 30
runs/cell) is similar, but this is **not a same-GPU speed comparison** and does
not support a training-speed claim. Full chart and report links are below.

![Model capability](docs/omnieval/v3.3/reports/charts/model_capability.svg)

![General knowledge](docs/omnieval/v3.3/reports/charts/general_capability.svg)

![Personality and state](docs/omnieval/v3.3/reports/charts/personality_state.svg)

![Generation anomalies](docs/omnieval/v3.3/reports/charts/generation_anomaly.svg)

![TTFT comparison](docs/omnieval/v3.3/reports/charts/ttft_compare.svg)

- [V3.3 Base vs QLoRA vs Step2516 report](docs/omnieval/v3.3/reports/BASE_VS_QLORA_VS_STEP2516_REPORT.md)
- [Training regression report](docs/omnieval/v3.3/reports/TRAINING_REGRESSION_REPORT.md)
- [Generation degeneration report](docs/omnieval/v3.3/reports/GENERATION_DEGENERATION_REPORT.md)
- [Personality/agent reliability](docs/omnieval/v3.3/reports/PERSONALITY_AGENT_RELIABILITY_REPORT.md)
- [V3.3 README](docs/omnieval/v3.3/README.md)
- [V3.3 public slim zip](docs/omnieval/releases/TianBao-OmniEval-v3.3-Regression-20261211.zip)

Not tested in V3.3: ChartQA, AISHELL, MVBench, full BFCL/LoCoMo/LongMemEval/tau2
agent matrix, and official FullDuplexBench scoring. No model was promoted; no
training, checkpoint modification, or export was performed.
### V3.4 — multimodal retention and final stage (2026-12-11)

V3.4 adds the missing visual/audio check and a Base+System-Prompt control.

| Test | N | Base | QLoRA V4 | Step2516 |
|---|---:|---:|---:|---:|
| ChartQA overall | 100/20 | 63/100 | 70% (20) | **74/100** |
| ChartQA Human | 50/10 | 66% | 60% (10) | 70% |
| ChartQA Augmented | 50/10 | 60% | 80% (10) | 78% |
| AISHELL CER P50 | 30 | 0.000 | 0.000 | 0.049 |
| AISHELL CER mean | 30 | 0.216 | 0.326 | **1.483** |
| Persona identity (12 unique) | 12 | 2/12 | 2/12 | 4/12; **7/12 with prompt** |
| No-camera refusal | 1 | 0/1 | 0/1 | 1/1 |

**Visual ability is retained** on this ChartQA subset; Step2516 is actually
higher than Base (74% vs 63%, 18 base-wrong→model-right vs 7 base-right→model-wrong).
**Audio is not retained**: Step2516 has 9/30 `<|SOA|>…<|EOA|>` special-token
cases, 886 insertions and CER mean 1.483 vs Base 0.216. This is a genuine
multimodal regression, not a visual one.

The Base + persona system prompt control gives identity 2/12 and state refusal
0/1: **prompting Base does not reproduce the trained persona**. Step2516 + prompt
improves identity to 7/12, but its GSM8K/IFEval regression remains. No model is
promoted; Base remains the fallback.

V3.4 also records the V3.3 evidence corrections: 524 executions are 324 core +
200 general, not 524 held-out; the “24 persona” rows are 12 unique questions
duplicated; Base IFEval 89/100 is due 11 NLTK `punkt_tab` scorer errors; and the
V3.3 public manifests exposed full third-party/private prompts, so V3.4 public
slim excludes them. The published V3.3 commit is not rewritten.

![ChartQA retention](docs/omnieval/v3.4/reports/charts/chartqa_retention.svg)

![AISHELL CER](docs/omnieval/v3.4/reports/charts/aishell_cer.svg)

![G0-G4 persona prompt](docs/omnieval/v3.4/reports/charts/prompt_persona.svg)

- [V3.4 README](docs/omnieval/v3.4/README.md)
- [V3.3 evidence audit](docs/omnieval/v3.4/reports/V33_EVIDENCE_AUDIT.md)
- [Final stage report](docs/omnieval/v3.4/reports/OMNIEVAL_FINAL_STAGE_REPORT_20261211.md)
- [Training recovery plan](docs/omnieval/v3.4/reports/TRAINING_RECOVERY_PLAN.md)
- [SVG whitespace fix](docs/omnieval/v3.4/reports/SVG_WHITESPACE_FIX.md)
- [V3.4 public slim zip](docs/omnieval/releases/TianBao-OmniEval-v3.4-Multimodal-20261211.zip)

OCRBench, TextVQA, MVBench, full Agent matrix, Step2516 Omni duplex and official
FullDuplexBench were **NOT_TESTED** in V3.4. No PASS is fabricated.


### What is not complete

- Step 2516 same-protocol regression. The language-backbone export exists, but P3 has not started.
- Repetition / catastrophic-forgetting analysis; V3.2 native duplex is only a partial deployment study (playback, interruption-recovery and Stage2 decomposition remain open).
- Real agent tool execution and terminal-state assertions; the P1 agent run is text-side diagnostic only.
- Dual-GPU PP=2 and Omni stage comparison.
- Simulation and real-robot demonstrations.

The P1 status is **COMPLETE_WITH_PARTIALS**: standard vLLM BASE single-GPU is measured; V3.2 provides a partial native-duplex runtime study, not an M1 pass; agent execution is not claimed.

## Why the problem is difficult

An 8.19B model in BF16 has about **15.25 GiB** of weights before gradients, FP32 master weights, or AdamW moments. A conventional full-parameter AdamW training state needs:

| State | BF16 bytes/parameter | Global size |
|---|---:|---:|
| Weights + gradients | 4 | 30.51 GiB |
| FP32 master | 4 | 30.51 GiB |
| BF16 AdamW m/v | 4 | 30.51 GiB |
| Total with gradients | 12 | 91.52 GiB |
| Checkpoint state without gradients | 10 | 76.27 GiB |

That state does not fit per GPU, and the two 24 GiB cards have no usable P2P path. The system therefore uses a **hybrid placement** rather than pretending the model fits: 16 resident layers per rank, pageable CPU offload for the rest, CPU-resident embedding/head, and a CPU-side FP32 master/moment state. GPU-resident layers are still FSDP shards; they are not pipeline stages.

## System design

```mermaid
flowchart LR
  Data[Supervised-token plan] --> R0[Rank 0 FSDP2]
  Data --> R1[Rank 1 FSDP2]
  R0 <-->|All-Gather / Reduce-Scatter<br/>NCCL SHM; no P2P| R1
  R0 --> M0[16 resident layers<br/>BF16 forward/backward]
  R1 --> M1[16 resident layers<br/>BF16 forward/backward]
  M0 --> O0[Hybrid AdamW<br/>FP32 CPU master<br/>BF16 moments + SR]
  M1 --> O1[Hybrid AdamW<br/>FP32 CPU master<br/>BF16 moments + SR]
  O0 --> CK[TT_RAW_V1 checkpoint]
  O1 --> CK
```

Core pieces:

- **FSDP2 hybrid offload** — pageable CPU offload (`pin_memory=False`) and per-layer placement.
- **FP32 master, BF16 moments** — small updates are not discarded by BF16 moment rounding; stochastic rounding is used for moment updates.
- **Heterogeneous AdamW** — Python wrapper and ctypes ABI for CPU AVX-512 and CUDA native paths; serial and overlap scheduling.
- **Checkpoint protocol** — two independent rank states, chunked writes, `fsync`, full read-back hash, manifest commit, old-checkpoint retention, recovery checks.
- **Evidence-first measurement** — fixed-sample ABBA, synthetic capacity tests, DP evaluation, and explicit A/H/D/N grading.

## What is actually in this repository

This is **not** the original server tree and **not** an installable training engine.

| Source class | Meaning | Included |
|---|---|---|
| `ORIGINAL_VERIFIED` | Historical Python whose hash matches the source index / final archive | Selected snapshots under `historical/original_python/` |
| `ORIGINAL_UNVERIFIED` | Recovered historical source without independent re-execution | Most snapshots; `tonight_train_fix1.py` is marked changed in the candidate index |
| `PORTED` | New CPU-only public utilities in `src/` | Capacity, claims, event, archive, manifest tools |
| `EDUCATIONAL` | Small independent teaching implementations | CLI/tests |
| `MISSING` | Not in the final archive | Native `.cu/.cpp/.so`, build outputs, model weights, checkpoint binaries, full original plan |

Historical Python files have a `.py.txt` suffix and are intentionally non-executable. The final archive contains no native CUDA/C++ optimizer source, so this repository does not fabricate one. See [`docs/source_provenance.md`](docs/source_provenance.md) and [`native/README.md`](native/README.md).

## Quick start (CPU only)

Python 3.10+; standard library only.

```bash
cd TianBao-HeteroTrain
PYTHONPATH=src python -m tianbao_heterotrain claims
PYTHONPATH=src python -m tianbao_heterotrain metrics
PYTHONPATH=src python -m tianbao_heterotrain budget
PYTHONPATH=src python -m tianbao_heterotrain manifest historical/example_manifest.json
PYTHONPATH=src python -m unittest discover -s tests -v
```

To verify a private archive without extracting it:

```bash
PYTHONPATH=src python -m tianbao_heterotrain verify /path/to/TianBao_FINAL_PRIVATE_*.tar.gz
```

The verifier checks the included inventory and bytes only. It does not verify model weights, because they are not present. It never executes archived code.

## Reading order

1. [`docs/architecture.md`](docs/architecture.md) — topology and data flow.
2. [`docs/memory_model.md`](docs/memory_model.md) — static accounting and what it excludes.
3. [`docs/optimizer_design.md`](docs/optimizer_design.md) — FP32 master, BF16 moments, SR, serial/overlap.
4. [`docs/checkpoint_protocol.md`](docs/checkpoint_protocol.md) — TT_RAW_V1 and recovery boundaries.
5. [`docs/experiment_history.md`](docs/experiment_history.md) — historical milestones and failures.
6. [`docs/limitations.md`](docs/limitations.md) — claims that must not be made.
7. [`benchmarks/results.md`](benchmarks/results.md) — numbers with scope.

## Companion repository

The evidence exploration CLI, Agent Skill and interactive browser demo live separately:

**https://github.com/zhuzhule2331/HeteroTrain-Explorer**

The Explorer is CPU-only and does not launch training. This split keeps the training-system record independent from the teaching/demo surface.

## License and data boundary

Original repository code and documentation are released under the **Non-Commercial Research and Portfolio License (`LicenseRef-NC-Research-1.0`)**. Third-party libraries and model/data assets remain under their own terms. No model weights, tokenizers, corpora, raw logs, checkpoint binaries, private evidence, server paths, GPU UUIDs, or credentials are distributed here. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
