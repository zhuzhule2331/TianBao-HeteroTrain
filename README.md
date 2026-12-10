# TianBao-HeteroTrain — Heterogeneous Full-Parameter LLM Training on Commodity GPUs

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

### What is not complete

- Step 2516 same-protocol regression. The language-backbone export exists, but P3 has not started.
- Repetition / catastrophic-forgetting analysis, native full-duplex, TTFA/RTF/inter-chunk/interruption metrics.
- Real agent tool execution and terminal-state assertions; the P1 agent run is text-side diagnostic only.
- Dual-GPU PP=2 and Omni stage comparison.
- Simulation and real-robot demonstrations.

The P1 status is **COMPLETE_WITH_PARTIALS**: standard vLLM BASE single-GPU is measured; native Omni/duplex is blocked; agent execution is not claimed.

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
