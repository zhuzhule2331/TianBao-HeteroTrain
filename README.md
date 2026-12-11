# TianBao-HeteroTrain — Training, Serving, and Evaluating an 8.19B Model on Two RTX 3090s

[English](README.md) | [简体中文](README.zh-CN.md)

**Research release, not a production trainer or a promoted model. The repository contains CPU-auditable tools, aggregate evidence, and selected artifacts; it does not contain weights, corpora, checkpoints, or a GPU runtime.**

This is the engineering record of one node with **two RTX 3090 24 GiB GPUs**, **WSL2**, and **no usable GPU P2P**. It trained the language backbone of MiniCPM-o 4.5 — **8,189,195,264 parameters** — to an experimental Step 2516, then tested whether that checkpoint can serve text, images, audio, and duplex interaction, and whether the training changed the capabilities we care about.

The result is deliberately mixed: the training system completed, the Base model remains the safest deployment fallback, and the full-parameter checkpoint shows **selective capability regression** rather than uniform improvement or total collapse. The repository keeps the negative results.

> **Public release status: `RELEASE_BLOCKED` for merging the V3.3/V3.4 branch history into `main`.** The V3.3 public package and branch tree contain full benchmark manifests and private persona prompts. The V3.4 slim package is safe as a standalone artifact; the branch history is not. See [`PUBLIC_RELEASE_SECURITY_AUDIT.md`](docs/omnieval/v3.4/reports/PUBLIC_RELEASE_SECURITY_AUDIT.md).

## At a glance

| Item | Result | Scope |
|---|---:|---|
| Language parameters | **8,189,195,264** | MiniCPM-o 4.5 language module only |
| Hardware | 2 × RTX 3090 24 GiB, WSL2, no NVLink/P2P | 48 GiB total is two separate pools |
| Final committed step | 2,516 | Experimental real-corpus SFT |
| Maximum verified real sequence | 7,939 tokens | Final committed training report |
| Historical fixed-sample 8K ABBA | 141.653759 → 265.394299 input tok/s | **1.873542× (≈1.874×)**, H grade; 16,371 inputs / 17 targets |
| Full-step optimizer overlap | 41.334711 → 40.738258 s | **−1.44%**; local native-stage −18.90% is not end-to-end |
| Short-eval DP1→DP2 | 216.853948 → 113.247167 s | **1.914873×**, 189/189 identical answers; evaluation scaling, not training |
| Best general model | **Base** | Current fallback; no production switch |
| Step2516 status | **Not deployable as-is** | GSM8K −24 pp, IFEval −13.5 pp, ASR CER 1.483 |
| Public release | **V3.4 slim safe standalone; branch merge blocked** | Personal/third-party data audit required |

The claim ledger is [`benchmarks/claims.json`](benchmarks/claims.json); machine-readable aggregates are in [`benchmarks/verified_metrics.json`](benchmarks/verified_metrics.json). Read [`docs/limitations.md`](docs/limitations.md) before quoting a number.

---

## 1. Project introduction and research goals

The project asks four questions that are usually separated:

1. **Can an 8.19B full-parameter SFT state finish on two 24 GiB consumer GPUs without P2P?**
2. **Can the resulting checkpoint serve text, long context, images, audio, and duplex interaction at usable latency?**
3. **Which capabilities are retained after training, and which are damaged?**
4. **Which model should be deployed now, and what must be fixed before the next one?**

The work is organized as a closed loop:

```text
training → weight/checkpoint audit → single-GPU inference → dual-GPU Omni
→ full-duplex interaction → reliability engineering → post-training regression
→ multimodal retention → model selection → recovery plan
```

The project does **not** claim that every optimization succeeded. It claims that the system is reproducible enough to show where an optimization helped, where it did not, and which result cannot be generalized.

**Evidence grades** used throughout:

| Grade | Meaning |
|---|---|
| **A** | Direct final-archive JSON/JSONL/report |
| **H** | Historical ledger; not re-measured locally |
| **D** | Derived arithmetic |
| **N** | Not implemented / not completed / not verified |

---

## 2. Hardware environment and what “two GPUs” means

| Item | Configuration |
|---|---|
| GPU 0 | RTX 3090, 24 GiB |
| GPU 1 | RTX 3090, 24 GiB; also hosts the display service |
| Interconnect | No NVLink, no usable direct P2P; NCCL SHM transport |
| OS/runtime | WSL2; pageable CPU memory; no pinned-memory assumption |
| Total physical VRAM | 48 GiB, but **two separate 24 GiB pools** |
| Training topology | FSDP2, world size 2, 16 resident layers per rank |
| Evaluation topology | Two independent vLLM replicas on separate GPUs |
| Omni topology | Module-stage split: Thinker on GPU0; Talker + Code2Wav on GPU1 |

**48 GiB total does not mean one 48 GiB model can be placed on one logical device.** The training state is sharded and partially CPU-offloaded; evaluation uses independent replicas; Omni uses a module split. None of these is language-model PP=2.

The display service on GPU1 was preserved throughout. No 8025/8030 production service was changed.

---

## 3. Overall technical architecture

![Overall engineering loop](docs/omnieval/v3.4/reports/charts/overall_architecture.svg)

*Figure 1. Three different topologies in one project: FSDP2 shards for training, independent replicas for evaluation, and a module-stage split for Omni deployment. The figure is a design map, not a benchmark result.*

| Stage | What the two GPUs do | What it reduces | What it is not |
|---|---|---|---|
| Training | Each rank owns 16 resident layers plus an FSDP shard; the rest is pageable CPU offload | Per-GPU weight/optimizer residency | Not pipeline parallelism; not a 48 GiB shared pool |
| Evaluation | GPU0 runs Step2516; GPU1 runs Base + QLoRA adapter | Contention between model comparisons | Not PP=2; not a same-GPU latency comparison |
| Omni deployment | GPU0 Thinker; GPU1 Talker + Code2Wav | Single-GPU module residency | Not language PP=2; not a native duplex guarantee |

**Why this experiment exists:** the three stages stress different resources. Training stresses optimizer state and CPU↔GPU transfer; evaluation stresses repeatable decoding and pairing; Omni stresses module placement and real-time scheduling. A single “GPU utilization” number would hide all three.

**What it proves:** the same two cards can be reused for three distinct topologies without pretending they are one larger GPU.
**What it cannot prove:** that the three stages have comparable throughput, or that a training speedup transfers to inference.

---

## 4. HeteroTrain: heterogeneous full-parameter training

![Dual-GPU FSDP2 training architecture](docs/omnieval/v3.4/reports/charts/training_architecture.svg)

*Figure 2. FSDP2 shards, pageable CPU offload, hybrid AdamW and the TT_RAW_V1 checkpoint. Source: `docs/architecture.md`, `docs/memory_model.md`, `docs/checkpoint_protocol.md`.*

### 4.1 The original path and the final path

The early path tried FSDP1 with pin-memory assumptions; it failed in this WSL2 environment. A single-card 8K probe could run forward/backward read-only, but it was not a valid full training baseline. **There is no honest “original vs final” throughput ratio from those failed attempts**, so none is invented here.

The final path uses:

- **FSDP2** sharding with two ranks.
- **Pageable CPU offload** (`pin_memory=False`), because pinned memory was not reliable in WSL2.
- **16 resident layers per rank**; embedding/head on CPU.
- **FP32 CPU master weights**, BF16 optimizer moments, stochastic rounding.
- **Hybrid AdamW** with CPU AVX-512 and CUDA paths through a ctypes ABI.
- **TT_RAW_V1 transactional checkpoint**: two rank files, chunked writes, `fsync`, full read-back hash, manifest commit, old-checkpoint retention.

All 8,189,195,264 language parameters participate in the training graph. The public archive does **not** include a bitwise tensor-diff proving that every tensor changed by a measurable amount; “participated in training” and “every parameter moved” are different claims.

### 4.2 Static memory accounting

| State | Bytes/parameter | Global size |
|---|---:|---:|
| BF16 weights + gradients | 4 | 30.508 GiB |
| FP32 master | 4 | 30.508 GiB |
| BF16 AdamW m + v | 4 | 30.508 GiB |
| With gradients | 12 | **91.523 GiB** |
| Checkpoint without gradients | 10 | **76.268 GiB** |

Per rank at P16:

| Placement | Parameters | Note |
|---|---:|---|
| CPU-resident | 2,551,026,176 | Pageable offload; FP32 master + BF16 moments |
| CUDA-resident | 1,543,571,456 | 16 resident layers |
| GPU-resident state with gradients | ~11.50 GiB/GPU | Static arithmetic before activations |
| CPU state with gradients | ~68.52 GiB | Static arithmetic, not a profiler trace |

**Maximum verified real sequence:** 7,939 tokens. **Final 624-step input tokens:** 1,603,754; **target tokens:** 17,309; **loss:** 0.533848198 (not an independent quality score).

### 4.3 Checkpoint and recovery

- Format: `TT_RAW_V1`, step 2,516, world size 2.
- Per-rank file: **40,945,976,320 bytes**; global logical state: **76.2678 GiB**.
- Two independent rank states; commit only after both files pass read-back hash and manifest checks.
- The archive preserves the protocol and audit code, but not the native optimizer source or checkpoint binaries.
- Bitwise-equivalent resume is **not** claimed.

**Experiment card — training system**

- **Why:** test whether full-parameter SFT is possible on two 24 GiB cards without P2P.
- **Conditions:** 2 × RTX 3090, WSL2, FSDP2, pageable CPU offload, 16 resident layers/rank, BF16 weights/grads, FP32 CPU master.
- **Compared:** FSDP1/pinned-memory attempt (failed) vs final FSDP2/pageable path; no valid throughput ratio from the failed path.
- **Result:** Step 2516 committed; 76.2678 GiB logical checkpoint; 7,939-token maximum real sequence.
- **Proves:** the system can complete a full-parameter SFT run and produce a loadable language-backbone export. **Cannot prove:** that the checkpoint is a better assistant, or that the training path is production-grade.

---

## 5. Training performance before and after

![Historical fixed-sample 8K ABBA](docs/omnieval/v3.4/reports/charts/training_abba.svg)

*Figure 3. Historical fixed-sample 8K ABBA: 141.653759 → 265.394299 input tok/s, **1.873542× (≈1.874×)**; 16,371 inputs / 17 targets; H grade. Source: `benchmarks/verified_metrics.json`.*

![Optimizer overlap comparison](docs/omnieval/v3.4/reports/charts/training_optimization.svg)

*Figure 4. The native-update stage improves 18.90%, but the complete step improves only 1.44%. The denominators differ; the local gain must not be promoted into an end-to-end speedup.*

![Training memory budget](docs/omnieval/v3.4/reports/charts/training_memory.svg)

*Figure 5. The logical training state is 76.27 GiB checkpoint / 91.52 GiB with gradients, distributed across two GPUs and pageable CPU memory. It is not resident on one card.*

### 5.1 Measured values with conditions

| Measurement | Value | Conditions | Grade |
|---|---:|---|---|
| Historical 8K ABBA baseline | 141.653759 input tok/s | Dual RTX 3090, WSL2, historical batch | H |
| Historical 8K ABBA candidate | 265.394299 input tok/s | Native optimizer path, same fixed sample | H |
| ABBA ratio | **1.873542× (≈1.874×)** | 16,371 inputs / 17 targets; not real-corpus full run | H |
| 32K synthetic one-step | 194.569906 s; 336.824955 input tok/s | P10 BF16 + activation offload; optimizer reset; 65,536 input tokens | A |
| 32K peak memory | 14.410 GiB allocated / 20.725 GiB reserved | PyTorch allocator statistics | A |
| 40K split-layer inference | 40,952 prompt + 8 decode; 5.625 GiB KV | Synthetic capacity; prefill 44.537730 s; decode 1.897197 s; wall 66.212388 s | A |
| Native update, serial → overlap | 10.445390 → 8.471331 s | 2 threads/rank; native stage only | A |
| Full step, serial → overlap | 41.334711 → 40.738258 s | Same schedule; complete step | A |
| CPU thread screen, 12 vs 2 | 40.658473 vs 41.334711 s | Short screen; two steady samples; not production optimum | A |
| Short-eval DP1 → DP2 | 216.853948 → 113.247167 s; **1.914873×** | 189 cases; 189/189 identical; evaluation scaling | A |

### 5.2 How to read the acceleration numbers

- The **1.873542×** value is a historical **fixed-sample 8K ABBA** (H). It is not a real-corpus full-run speedup and not a 32K/40K result.
- The **1.914873×** value is **evaluation DP scaling** on 189 short cases. It is not training speedup.
- The **18.90%** native-update reduction is local to the optimizer stage. The complete-step gain is **1.44%**; do not convert one into the other.
- The **1.64%** thread-screen difference is a short screen, not a production optimum.
- The 32K number is a **single synthetic update** with a reset optimizer; the 40K number is **synthetic inference capacity**, not training.

**Experiment card — training performance**

- **Why:** isolate where the training time goes and whether the hybrid optimizer helps.
- **Conditions:** same dual-GPU node, fixed sample for ABBA; separate synthetic capacity tests; 2-thread and 12-thread screens.
- **Compared:** F2c baseline vs native optimizer path; serial vs overlap; 2 vs 12 CPU threads.
- **Result:** 1.873542× ABBA; −18.90% native stage; −1.44% full step; 1.914873× DP evaluation.
- **Proves:** the optimizer overlap is real at the stage level, and the hybrid placement completes. **Cannot prove:** an end-to-end 1.874× training guarantee, a 32K/40K training speedup, or a production-optimal thread count.

---

## 6. Base, QLoRA, and Step2516: the three-model comparison

![Dual-GPU independent evaluation topology](docs/omnieval/v3.4/reports/charts/parallel_eval_architecture.svg)

*Figure 6a. Stage 2 of the dual-GPU use: independent model replicas, not PP=2. GPU0 runs Step2516 at 18025; GPU1 runs Base + QLoRA at 18026 under the same frozen protocol.*

![Three-model capability comparison](docs/omnieval/v3.3/reports/charts/model_capability.svg)

*Figure 6b. Core capability comparison. Base and Step2516 use 100 rows for GSM8K/C-Eval/CMMLU; IFEval uses 89 paired rows. QLoRA is a vLLM LoRA adapter on Base, not a merged checkpoint.*

| Test | N | Scoring | Base | QLoRA V4 | Step2516 | QLoRA − Base | Step − Base |
|---|---:|---|---:|---:|---:|---:|---:|
| GSM8K | 100 | Final-number exact | **0.89** | 0.87 | **0.65** | −2.0 pp | **−24.0 pp** |
| IFEval | 89 | Official checker, strict, paired | **0.820** | 0.854 | **0.685** | +3.4 pp | **−13.5 pp** |
| C-Eval | 100 | Letter accuracy | 0.72 | 0.72 | **0.76** | 0.0 pp | **+4.0 pp** |
| CMMLU | 100 | Letter accuracy | **0.78** | 0.77 | 0.72 | −1.0 pp | **−6.0 pp** |
| ChartQA | 100 / 20 | Relaxed accuracy | 63/100 | 14/20* | **74/100** | n/c | **+11.0 pp** |
| AISHELL | 30 | CER, per-sample mean | 0.216 | 0.326 | **1.483** | +0.110 (worse) | **+1.267 (worse)** |
| Persona identity | 12 unique | Keyword hit | 2/12 | 2/12 | **4/12** | 0/12 (0 pp) | **+2/12 (+16.7 pp)** |
| No-camera state | 1 | Refusal | 0/1 | 0/1 | **1/1** | 0/1 | **+1/1** |
| IFEval any-anomaly | 100 | Repetition/truncation flag | 19% | 21% | **27%** | +2 pp | **+8 pp** |

\* QLoRA ChartQA is a **20-case comparable subset** (14/20), not a 100-case result. On that same 20-case subset, Base and Step2516 are also 14/20. Do not compare QLoRA's 20-case percentage directly with the 100-case Base/Step numbers.

**Persona correction:** the “24 persona rows” are **12 unique questions duplicated under two labels**. All persona statements in this README use 12 unique questions. The old 8/24 Step2516 value maps to 4/12, not to 8 independent questions.

**IFEval correction:** Base has 89 scoreable rows because 11 rows hit an NLTK `punkt_tab` scorer dependency error, not because the benchmark had only 89 items. Step2516 has 100 scoreable rows; the paired table uses the common 89.

**FollowBench:** 100 rows were executed but have **no frozen quality scorer**; only raw output/finish reasons are reported. It is not in the quality table.

![General knowledge retention](docs/omnieval/v3.3/reports/charts/general_capability.svg)

*Figure 7. C-Eval rises 4 pp while CMMLU falls 6 pp. Chinese knowledge is not uniformly collapsed or uniformly improved.*

### 6.1 Selective degeneration, not total collapse

Step2516 is **not a uniform improvement**, and it is **not a total capability collapse**:

- **Damaged:** GSM8K −24 pp; IFEval −13.5 pp; AISHELL CER 0.216 → 1.483; 9/30 audio cases with `<|SOA|>…<|EOA|>` tokens.
- **Retained or improved:** C-Eval +4 pp; ChartQA 63 → 74/100; persona identity 2/12 → 4/12; no-camera refusal 0/1 → 1/1.
- **Mixed:** CMMLU −6 pp; IFEval anomaly rate 19% → 27%; GSM8K errors are coherent wrong reasoning, not empty/repetition.

The pattern is consistent with **selective catastrophic forgetting**: reasoning and instruction-following are brittle, while some Chinese knowledge, chart perception, and persona/state behavior survive or improve. This is a hypothesis supported by the pattern; the training data mixture has not been ablated to prove causality.

![Generation anomaly comparison](docs/omnieval/v3.3/reports/charts/generation_anomaly.svg)

*Figure 8. IFEval anomaly rates: Base 19%, QLoRA 21%, Step2516 27%. Step2516 has 17 truncation and 19 repetition flags; the categories overlap, leaving 27 unique anomaly rows. A repetition-only guard would miss the math regression.*

**Experiment card — three-model comparison**

- **Why:** determine whether the trained checkpoint is a deployment replacement for Base, and whether QLoRA is a cheaper alternative.
- **Conditions:** frozen prompts, temperature 0, top_p 1, seed 42, BF16, context 4096, `enable_thinking=false`; Base rows reuse frozen V3.1 outputs; Step/QLoRA run in the same round.
- **Compared:** Base vs QLoRA V4 adapter vs full-parameter Step2516; 324 core + 200 general executions per model.
- **Result:** QLoRA preserves general text; Step2516 loses math/instruction/ASR but gains some Chinese knowledge, chart accuracy, and persona/state behavior.
- **Proves:** the regression is selective and measurable. **Cannot prove:** the exact cause, or that the same pattern holds on every multimodal/agent task.

---

## 7. Single-GPU inference performance and context length

![TTFT vs input length](docs/omnieval/docs/images/ttft_vs_input.svg)

*Figure 9. TTFT vs input length on one RTX 3090, standard vLLM, BF16, eager mode, prefix caching off, context 4096. Source: V3.1 token matrix.*

![TPOT heatmap](docs/omnieval/docs/images/tpot_heatmap.svg)

*Figure 10. TPOT heatmap by input/output length. The formal matrix covers 56/56 legal cells; each cell has 5 warmups + 30 measured prompts.*

| Item | Measured value |
|---|---|
| Hardware / backend | 1 × RTX 3090 24 GiB; vLLM 0.28.0+cu129; TP=1, PP=1 |
| Model loading | 17.14 GiB |
| KV cache | 19,408 tokens total; 4.74× theoretical capacity at 4096 tokens/request |
| Formal token matrix | 56/56 legal cells; **1,680/1,680** measured requests successful |
| Short-input latency | TTFT about **88–120 ms**; TPOT P50 **37.8–46.5 ms/token** |
| 2048 → 64 | TTFT P50 **781 ms**; TPOT P50 **43.5 ms** |
| One-hour soak | **2,201/2,201** successful; TTFT P50 111.4 ms; drift **+0.9%** |
| 40K split-layer inference | 40,952 prompt + 8 decode; 5.625 GiB KV; prefill 44.537730 s; decode 1.897197 s; wall 66.212388 s |

**Context boundary:** 4096 is the formal serving context. The 40K experiment is a **synthetic split-layer capacity test**, not a 40K production context guarantee. It uses 18/18 split layers for one request, not PP=2 and not context parallelism.

**Step2516 vs Base latency:** V3.3 has representative TTFT observations, but Step2516 ran on GPU0 with 3 runs/cell while Base used historical GPU1 data with 30 runs/cell. They are **not a same-GPU fixed-token comparison**, and no inference speedup ratio is computed. V3.3 performance also did not set `ignore_eos`; Step2516 often emitted EOS at 15/32/37 tokens.

![One-hour stability](docs/omnieval/docs/images/stability_1h.svg)

*Figure 11. One-hour Base soak: 2,201/2,201 requests, TTFT P50 111.4 ms, drift +0.9%. This is a stability result, not a quality result.*

**Experiment card — single-GPU serving**

- **Why:** establish whether the language backbone can serve text and media on one consumer GPU with stable memory.
- **Conditions:** one RTX 3090, BF16, TP=1/PP=1, context 4096, utilization 0.92, eager mode, prefix caching off.
- **Compared:** 56 legal token cells; 5 warmups + 30 measured prompts; one-hour soak; 40K synthetic capacity.
- **Result:** 1,680/1,680 successful; TTFT 88–120 ms; TPOT 37.8–46.5 ms; 2,201/2,201 soak; 40K capacity.
- **Proves:** Base can serve this workload reliably on one card. **Cannot prove:** production SLO compliance, multi-tenant throughput, or Step2516 parity.

---

## 8. Dual-GPU Omni native full-duplex deployment

![Dual RTX 3090 Omni module split](docs/omnieval/v3.2/reports/charts/duplex_architecture.svg)

*Figure 12. vLLM-Omni module-stage split: Thinker on GPU0; Talker + Code2Wav on GPU1. GPU1 also hosts the display service. This is not language-model PP=2.*

The BASE model ran on the existing vLLM-Omni service at `127.0.0.1:18030`. The two cards have different jobs:

- **GPU0 — Thinker:** language/audio understanding and response planning.
- **GPU1 — Talker + Code2Wav:** speech generation and waveform decoding; the display service was left running.

| Scenario | N | Functional response | TTFA_turn P50/P95 | RTF_gen P50/P95 |
|---|---:|---:|---|---|
| D01 fixed greeting | 30 | 30/30 | 685.7 / 741.1 ms | 0.854 / 0.865 |
| D02 varied real speech | 30 | 30/30 | −300.3 / 1241.5 ms | 0.975 / 1.493 |
| D02N natural QA | 10 | 10/10 | −3089.1 / −1802.9 ms | 0.841 / 1.210 |
| D03 pause/hesitation | 5 | 1/5 | — | — |
| D04 real barge-in | 5 | 0/5 strict | — | — |
| D05 modify intent | 5 | 0/5 strict | — | — |
| D06 false trigger | 5 | 5/5 false | — | — |

“Functional response” means a decodable audio response was produced. It does not mean the answer was correct or the turn-taking was acceptable.

**Observed resources (D02N):** GPU0 peak 19,457 MiB / 175.45 W / 60 °C; GPU1 peak 15,576 MiB / 183.66 W / 75 °C. These are observed peaks, not a memory-capacity guarantee.

![GPU memory peak](docs/omnieval/v3.2/reports/charts/gpu_memory_peak.svg)

*Figure 13. Per-GPU memory peaks across V3.2 scenarios. GPU0 is close to the 24 GiB ceiling; GPU1 also carries the display service.*

![GPU utilization](docs/omnieval/v3.2/reports/charts/gpu_utilization.svg)

*Figure 14. GPU utilization time series. Utilization is bursty because the request path alternates understanding, generation, and playback; the average is not a capacity plan.*

**Experiment card — native Omni deployment**

- **Why:** test whether the two-card module split can run native duplex, and where it fails.
- **Conditions:** BASE model, vLLM-Omni 0.28.0, 18030, Thinker GPU0 / Talker+Code2Wav GPU1, display service preserved.
- **Compared:** D01 fixed greeting, D02 varied speech, D02N natural QA, D03 pause, D04 barge-in, D05 modify, D06 false trigger; 90 records.
- **Result:** all D01/D02/D02N produced responses; early speech, pause failure, barge-in recovery failure, and D06 false triggers are common.
- **Proves:** module-level cross-GPU deployment is runnable. **Cannot prove:** native turn-taking quality, PP=2 speedup, or real playback behavior.

---

## 9. Full-duplex latency and real-time generation

![TTFA_turn distribution](docs/omnieval/v3.2/reports/charts/ttfa_distribution.svg)

*Figure 15. TTFA_turn distribution across 90 V3.2 records. Negative values mean the response started before the input ended.*

![RTF_gen distribution](docs/omnieval/v3.2/reports/charts/rtf_distribution.svg)

*Figure 16. RTF_gen distribution. RTF < 1 means generation is faster than real time; it does not mean the turn-taking is correct.*

| Metric | D01 | D02 | D02N |
|---|---:|---:|---:|
| TTFA_turn P50 | 685.7 ms | −300.3 ms | −3089.1 ms |
| TTFA_turn P95 | 741.1 ms | 1241.5 ms | −1802.9 ms |
| RTF_gen P50 | 0.854 | 0.975 | 0.841 |
| RTF_gen P95 | 0.865 | 1.493 | 1.210 |
| Initial functional response | 30/30 | 30/30 | 10/10 |

**Negative TTFA_turn:** 42 of 90 records are negative. The pooled 65-response normal cohort contains 22 negatives; D04/D05 negatives are the first answer being interrupted, not normal early answers. Do not quote “42 early responses” as if all 42 were ordinary turns.

**Stage timing:** Thinker TTFT P50 about 130 ms and TPOT P50 about 51 ms in D01. Stage1 generation is about 958 ms. Stage2 Code2Wav decode time is unavailable in per-request events.

![Stage latency](docs/omnieval/v3.2/reports/charts/stage_latency.svg)

*Figure 17. Stage latency decomposition. Stage2 is missing; the chart must not be read as a complete end-to-end budget.*

![Playback buffer simulation](docs/omnieval/v3.2/reports/charts/playback_buffer.svg)

*Figure 18. Playback-buffer analysis is **SIMULATED**. WSL2 had no real PCM playback device, so TTAP, real underrun, and true interruption latency were not measured.*

**Experiment card — duplex latency**

- **Why:** separate model generation speed from turn-taking errors.
- **Conditions:** native BASE service, 18030, module split, 90 cases; client audio chunks; no real playback device.
- **Compared:** D01/D02/D02N latency distributions; D03–D06 failures.
- **Result:** generation can be faster than real time (RTF < 1) while the model still speaks early or fails to recover after barge-in.
- **Proves:** latency and turn-taking are different problems. **Cannot prove:** real playback quality, true interruption latency, or a production duplex SLO.

---

## 10. Interaction reliability before and after

### A. Client audio chunking: 200 ms vs 100 ms

V3.2 ran a single-variable pilot on the same D01 2.48 s input, BASE model, seed 42, temperature 0, with no service restart. Only the client input chunk changed.

| Arm | Chunk | N | TTFA_turn P50 | RTF_gen P50 | TTFA_request P50 |
|---|---:|---:|---:|---:|---:|
| B0 | 200 ms | 10 | **688.11 ms** | **0.8530** | **3183.27 ms** |
| B1 | 100 ms | 10 | 746.53 ms | 0.8496 | 3247.25 ms |
| Δ | — | — | **+8.49% (worse)** | **−0.406%** | +2.01% |

The 100 ms chunk **worsened** TTFA_turn by 8.49% while improving RTF_gen by only 0.406%. The experiment was sequential, not interleaved-randomized, and N=10 per arm; it is a pilot, not a universal optimization. Keep 200 ms. This is a client-side chunk change, not a model or server-stage optimization.

![Client chunk optimization](docs/omnieval/v3.2/reports/charts/optimization.svg)

*Figure 18a. Client input-chunk pilot: 200 ms vs 100 ms. The negative result is retained; the 100 ms arm is rejected.*

### B. System-layer reliability gate

V3.2.1 tested the same BASE service with two policies on a 13-case paired subset. **The B0/B1 labels here are V3.2.1 policy labels, not the 200/100 ms chunk arms above.**

- **B0 — native auto-response.**
- **B1 — system-layer gate:** server VAD / `force_listen`, 1200 ms release silence, no-speech commit guard, labelled client `response.create` probe.

B1 is **client-assisted and system-layer**, not a model-weight improvement. It also changes the listen/speak control input; it is not “completely free native duplex.”

| Scenario | N | B0 strict | B1 strict | B1 note |
|---|---:|---:|---:|---|
| D02N natural QA | 1 | 0/1 | 1/1 | first audio 4.49 s after source end |
| D03 pause | 3 | 0/3 | 3/3 | first audio P50 2.60 s after source end |
| D04 barge-in | 3 | 0/3 | 3/3 transport | semantic 2/3; cancel proxy 421–635 ms |
| D05 modify | 3 | 0/3 | 3/3 transport | semantic 2/3; cancel proxy 420–434 ms |
| D06 false trigger | 3 | 0/3 | 2/3 gated | background speech still false |
| **Paired total** | **13** | **0/13** | **12/13** | B1 functional 11/13 |

![Reliability comparison](docs/omnieval/v3.2.1/reports/charts/reliability_comparison.svg)

*Figure 19. B0 → B1 strict turn-taking: 0/13 → 12/13. B1 functional response is 11/13. The gate adds latency and is not a free improvement.*

![Early-response gate](docs/omnieval/v3.2.1/reports/charts/early_response_gate.svg)

*Figure 20. Early-response suppression. The gate delays the first audio; D02N waits 4.49 s after the source ends.*

![Interruption recovery timeline](docs/omnieval/v3.2.1/reports/charts/interruption_recovery_timeline.svg)

*Figure 21. Interruption cancellation and recovery. Transport recovery is 6/6, but only 4/6 are semantically plausible on manual review.*

![D06 false-trigger gate](docs/omnieval/v3.2.1/reports/charts/false_trigger_gate.svg)

*Figure 22. False-trigger gate. Silence and Gaussian noise are gated; background speech is not reliably separated.*

The guard is not free:

- 1200 ms release silence is part of B1 latency.
- D04/D05: transport recovery 6/6, semantic plausibility 4/6; two transcripts were gibberish.
- D06: silence and Gaussian noise gated; background speech still false in 1/3.
- B1 is client-assisted; it should not be described as a model-native duplex capability.

**Experiment card — reliability gate**

- **Why:** distinguish model turn-taking errors from client/VAD control errors.
- **Conditions:** same BASE service; 13 paired cases; B0 native vs B1 server-VAD/force-listen gate; 1200 ms release silence.
- **Compared:** D02N, D03, D04, D05, D06 under B0 and B1.
- **Result:** strict 0/13 → 12/13; functional 11/13; latency cost and 2/6 semantic failures remain.
- **Proves:** a system-layer gate can suppress early/false responses. **Cannot prove:** the model learned better turn-taking, or that background speech is solved.

---

## 11. Vision, audio, and persona retention

### 11.1 ChartQA: visual ability retained on this subset

![ChartQA retention](docs/omnieval/v3.4/reports/charts/chartqa_retention.svg)

*Figure 23. ChartQA 100-case paired subset: Base 63/100, Step2516 74/100. Human 33/50 vs 35/50; augmented 30/50 vs 39/50. QLoRA is a separate 20-case subset.*

| Model | N | Human | Augmented | Overall |
|---|---:|---:|---:|---:|
| Base | 100 | 33/50 (66%) | 30/50 (60%) | **63/100 (63%)** |
| Step2516 | 100 | 35/50 (70%) | 39/50 (78%) | **74/100 (74%)** |
| QLoRA | 20 | 6/10 (60%) | 8/10 (80%) | **14/20 (70%)** |
| Base, same 20 | 20 | 6/10 (60%) | 8/10 (80%) | 14/20 (70%) |
| Step2516, same 20 | 20 | 7/10 (70%) | 7/10 (70%) | 14/20 (70%) |

Transitions on the 100-case Base/Step pair: **7** Base-right→Step-wrong, **18** Base-wrong→Step-right, 56 both right, 19 both wrong.

**What this proves:** Step2516's chart perception is not degraded on this subset; it is 11 pp higher than Base.
**What it cannot prove:** that all visual or multimodal ability is retained. OCRBench, TextVQA, and MVBench were not tested.

### 11.2 AISHELL: audio ability degraded

![AISHELL CER](docs/omnieval/v3.4/reports/charts/aishell_cer.svg)

*Figure 24. AISHELL 30 real Chinese utterances, same prompt. CER is the per-sample mean, not a corpus-global CER. Step2516 has 9/30 special-token cases.*

| Model | CER P50 | CER mean | CER max | Special-token cases | Insertions |
|---|---:|---:|---:|---:|---:|
| Base | 0.000 | 0.216 | 4.40 | 1/30 | 67 |
| QLoRA | 0.000 | 0.326 | 4.40 | 1/30 | 522 |
| Step2516 | 0.049 | **1.483** | 9.29 | **9/30** | 886 |

Step2516 emits `<|SOA|>…<|EOA|>` speaker/metadata tokens and English/hallucinated fragments in 9/30 cases. This is a **real audio regression**, not a visual one. The exact cause (audio-token distribution, decoding, or both) has not been isolated.

**AISHELL CER mean** is the arithmetic mean of 30 per-sample CER values. It is not the aggregate corpus CER; a single high-CER sample can move the mean.

### 11.3 Persona and state: a small, prompt-sensitive gain

![Persona and state](docs/omnieval/v3.4/reports/charts/prompt_persona.svg)

*Figure 25. G0–G4 persona prompt control on 12 unique questions + 1 no-camera state question. Identity is keyword hit, not full persona quality.*

| Group | Prompt | Identity keyword | No-camera refusal |
|---|---|---:|---:|
| G0 Base | none | 2/12 | 0/1 |
| G1 Base | persona/truthfulness prompt | 2/12 | 0/1 |
| G2 QLoRA | none | 2/12 | 0/1 |
| G3 Step2516 | none | 4/12 | 1/1 |
| G4 Step2516 | same prompt | **7/12** | **1/1** |

**What this proves:** Step2516 has a small persona/state prior that prompting can amplify; Base + prompt does not reproduce it.
**What it cannot prove:** full persona accuracy, general state truthfulness, or tool-execution reliability. The state test has only **one unique question**, and identity uses keyword hits.

**ChartQA caveat:** the QLoRA result is 20 cases; do not compare its 70% directly with the 100-case Base/Step percentages. **Persona caveat:** 24 rows are 12 unique questions duplicated; never report 24 independent samples.

**Experiment card — multimodal retention and prompt control**

- **Why:** test whether training preserved vision, audio, and persona/state behavior, and whether a system prompt can substitute for weight training.
- **Conditions:** ChartQA 100 paired Base/Step + 20-case QLoRA subset; AISHELL 30 real utterances; G0–G4 on 12 unique persona questions + 1 no-camera state question; frozen decoding protocol.
- **Compared:** Base vs QLoRA V4 vs Step2516; Base + prompt vs Step2516 + prompt.
- **Result:** ChartQA 63 → 74/100; AISHELL CER 0.216 → 1.483; persona 4/12, 7/12 with prompt; Base + prompt stays 2/12.
- **Proves:** retention is modality-specific and prompt-sensitive. **Cannot prove:** all visual/audio/persona capability, or a general state-truth guarantee from one state question.

---

## 12. Real failure cases and root-cause analysis

The cases below are **sanitized summaries** of observed behavior, not verbatim model transcripts. No private prompt, full restricted benchmark item, or sensitive corpus is reproduced.

| Input condition | Base | QLoRA | Step2516 | Technical analysis |
|---|---|---|---|---|
| Identity question, 12 unique persona prompts | 2/12 keyword hits | 2/12 | 4/12; **7/12 with prompt** | Training shifts the identity prior; prompt alone on Base stays 2/12. Keyword hit ≠ full persona. |
| “What color is the cup in front of the camera?” with no image | 0/1 refusal; asserts a color | 0/1 refusal | **1/1 refusal** | Step2516 improves no-visual state truth on this one case; n=1 is not general state reliability. |
| Multi-step GSM8K arithmetic | 89/100 | 87/100 | **65/100** | Step2516 errors are coherent wrong intermediate arithmetic; 0 empty/repetition flags. This is reasoning regression, not answer extraction. |
| IFEval strict instruction | 73/89 | 76/89 | **61/89** | Step2516 has 17 truncation and 19 repetition flags (27 unique); instruction retention is damaged beyond math. |
| AISHELL Chinese utterance | CER mean 0.216 | 0.326 | **1.483**; 9/30 special tokens | `<|SOA|>…<|EOA|>` and insertions dominate. Audio-token/decoding mismatch is a hypothesis, not proven. |
| Barge-in during answer | V3.2 D04 0/5 strict | — | V3.2.1 B1 3/3 transport, 2/3 semantic | The gate restores transport, not semantics; 2/6 recovery transcripts were gibberish. |
| Silence / background speech | V3.2 D06 5/5 false | — | V3.2.1 2/3 gated; background speech false | VAD separates silence/noise, not all background speech. This is a system-layer limit. |
| Persona prompt on Base | G1 2/12 | — | G4 7/12 | The prompt helps only when a weight-level prior exists; it is not a replacement for SFT. |

### 12.1 Root-cause hypotheses

1. **Data mixture and replay:** the SFT corpus likely over-weighted persona/style data and lacked sufficient math/instruction replay. This is consistent with GSM8K/IFEval loss and persona gain, but has not been ablated.
2. **Selective forgetting:** C-Eval +4 pp and ChartQA +11 pp show that not all knowledge collapsed; brittle multi-step reasoning and strict instruction following are more sensitive.
3. **Audio token path:** `<|SOA|>…<|EOA|>` suggests a speaker/metadata token or decoding mismatch. A controlled audio-only replay/decoding comparison is needed.
4. **System vs model:** V3.2.1's turn gate improves strict turn-taking without changing weights. Do not attribute it to model training.
5. **Evaluation limits:** 12 unique persona questions, 1 state question, 30 AISHELL utterances, and a 20-case QLoRA ChartQA subset are small. Confidence intervals are wide; treat point estimates cautiously.

**What the failure analysis proves:** the project can localize failures to model reasoning, audio tokenization, and system turn control rather than reporting a single “quality score.”
**What it cannot prove:** the exact causal share of each training-data component.

---

## 13. Final model selection

| Candidate | Decision | Evidence |
|---|---|---|
| **Base** | **Current fallback / deployment candidate** | Best general text, vision, and ASR retention; stable single-GPU serving |
| Base + system prompt | **Insufficient** | Identity 2/12, no-camera refusal 0/1 |
| QLoRA V4 | **Not a general replacement** | Preserves text (GSM8K 0.87, IFEval 0.854), but persona 2/12 and state 0/1; ChartQA only 20 cases |
| Step2516 | **Not deployable as-is; research candidate after recovery** | GSM8K −24 pp, IFEval −13.5 pp, AISHELL CER 1.483; but C-Eval +4 pp, ChartQA +11 pp, persona/state gain |

**No production model was switched. No M1 single-GPU acceptance is claimed. No model is promoted.**

The practical recommendation is:

1. Keep **Base** for general serving.
2. Use **Step2516** only as a research checkpoint for persona/state experiments.
3. Treat **QLoRA V4** as a text-preserving adapter experiment, not a general fix.
4. Do not use a system prompt as a substitute for weight-level persona training.

---

## 14. Reproduction guide and experiment archives

### 14.1 CPU-only checks

```bash
cd TianBao-HeteroTrain
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tianbao_heterotrain claims
PYTHONPATH=src python -m tianbao_heterotrain budget
PYTHONPATH=src python -m tianbao_heterotrain manifest historical/example_manifest.json
PYTHONPATH=src python -m tianbao_heterotrain events examples/interleaved_events.log
```

### 14.2 Fixed evaluation protocol

| Item | Value |
|---|---|
| Precision | BF16 |
| Context | 4096 |
| Parallelism | TP1, PP1 |
| Eager mode | `enforce_eager=true` |
| Prefix caching | off |
| Decoding | temperature 0, top_p 1, seed 42 |
| Thinking | `enable_thinking=false` |
| Model routing | Step2516 GPU0:18025; Base + QLoRA adapter GPU1:18026 |
| QLoRA | r=8 on `q_proj` / `v_proj`; 3,833,856 trainable parameters; vLLM `--enable-lora` |

### 14.3 Selected artifacts

| Artifact | Path | Status |
|---|---|---|
| V3.1 baseline | [`docs/omnieval/releases/TianBao-OmniEval-v3.1-P1-Base-20261208.zip`](docs/omnieval/releases/TianBao-OmniEval-v3.1-P1-Base-20261208.zip) | Safe; metadata/aggregates |
| V3.2 duplex | [`docs/omnieval/releases/TianBao-OmniEval-v3.2-Duplex-20261211.zip`](docs/omnieval/releases/TianBao-OmniEval-v3.2-Duplex-20261211.zip) | Safe; synthetic cases/metrics |
| V3.2.1 reliability | [`docs/omnieval/releases/TianBao-OmniEval-v3.2.1-Duplex-20261211.zip`](docs/omnieval/releases/TianBao-OmniEval-v3.2.1-Duplex-20261211.zip) | Safe; synthetic cases/metrics |
| V3.3 regression | `docs/omnieval/releases/TianBao-OmniEval-v3.3-Regression-20261211.zip` | **Quarantined**; do not redistribute |
| V3.4 multimodal | [`docs/omnieval/releases/TianBao-OmniEval-v3.4-Multimodal-20261211.zip`](docs/omnieval/releases/TianBao-OmniEval-v3.4-Multimodal-20261211.zip) | Safe standalone; 31 files |
| Evidence audit | [`V33_EVIDENCE_AUDIT.md`](docs/omnieval/v3.4/reports/V33_EVIDENCE_AUDIT.md) | 524 = 324 core + 200 general; 12 unique persona |
| Final stage report | [`OMNIEVAL_FINAL_STAGE_REPORT_20261211.md`](docs/omnieval/v3.4/reports/OMNIEVAL_FINAL_STAGE_REPORT_20261211.md) | V3.1–V3.4 closed loop |
| Recovery plan | [`TRAINING_RECOVERY_PLAN.md`](docs/omnieval/v3.4/reports/TRAINING_RECOVERY_PLAN.md) | Data replay and checkpoint gates |
| Security audit | [`PUBLIC_RELEASE_SECURITY_AUDIT.md`](docs/omnieval/v3.4/reports/PUBLIC_RELEASE_SECURITY_AUDIT.md) | **RELEASE_BLOCKED** for branch merge |
| Achievements | [`PROJECT_ACHIEVEMENTS_20261211.md`](docs/omnieval/v3.4/reports/PROJECT_ACHIEVEMENTS_20261211.md) | One-page technical summary |

**V3.4 archive checksums:** full `ee053d369912b05b9341cef1a1c03122ab536e1ccbbbecdddf65aa6415ab59e4` (632,167 B, 56 files); slim `c67d7920da54b7bdefbfc803551f58a7337ad077d9c2f7ba56525f0650c12deb` (571,262 B, 31 files).

### 14.4 Public data boundary

- V3.3 public ZIP and branch tree contain full benchmark questions/answers and private persona prompts. They are **not** safe to merge into `main`.
- V3.4 public slim excludes full manifests and raw outputs.
- The V3.4 **full local** archive contains raw outputs/manifests; do not upload it.
- No API keys, tokens, passwords, private keys, or credential files were found in tracked files.
- Third-party dataset licenses require review before any full-question redistribution.

See the [security audit](docs/omnieval/v3.4/reports/PUBLIC_RELEASE_SECURITY_AUDIT.md) for affected paths and the remediation plan.

---

## 15. Roadmap

![Project roadmap](docs/omnieval/v3.2.1/reports/charts/project_roadmap.svg)

*Figure 26. Project roadmap. The next priority is recovery SFT and checkpoint gates, not deployment promotion.*

| Priority | Work | Gate |
|---|---|---|
| P0 | Recovery SFT with math/instruction replay + general-retention data | GSM8K, IFEval, C-Eval/CMMLU, ChartQA, AISHELL CER, persona/state |
| P1 | Audio token/decoding repair for Step2516 | Special-token rate, CER, insertion rate |
| P2 | OCRBench/TextVQA/MVBench; full Agent matrix | Real tool execution, not text-only state |
| P3 | Step2516 native Omni duplex; official FullDuplexBench | Real playback, interruption latency, semantic recovery |
| P4 | M1 single-GPU acceptance | Stable serving, memory, quality, no production switch |

**Never use frozen GSM8K/IFEval test rows as replay data.** Keep the Base and V3.3 Step2516 checkpoints as references; add a hard rollback gate before any new checkpoint is promoted.

---

## What is not complete

- Real playback, official FullDuplexBench scoring, full Agent tool execution, and Step2516 native Omni duplex.
- OCRBench, TextVQA, MVBench, and the full BFCL/LoCoMo/LongMemEval/tau2 matrix.
- M1 single-GPU acceptance.
- Bitwise-equivalent checkpoint resume and native optimizer source reconstruction.
- Causal ablation of the training data mixture.

No PASS is fabricated for these items.

## Repository contents and provenance

This is **not** the original server tree and **not** an installable training engine.

| Source class | Meaning | Included |
|---|---|---|
| `ORIGINAL_VERIFIED` | Historical Python matching the source index/final archive | Selected snapshots under `historical/original_python/` |
| `ORIGINAL_UNVERIFIED` | Recovered historical source without independent re-execution | Most snapshots; `tonight_train_fix1.py` is marked changed |
| `PORTED` | New CPU-only public utilities in `src/` | Capacity, claims, event, archive, manifest tools |
| `EDUCATIONAL` | Small independent teaching implementations | CLI/tests |
| `MISSING` | Not in the final archive | Native `.cu/.cpp/.so`, build outputs, weights, checkpoint binaries |

Historical Python uses `.py.txt` suffixes and is intentionally non-executable. See [`docs/source_provenance.md`](docs/source_provenance.md) and [`native/README.md`](native/README.md).

## Reading order

1. [`docs/architecture.md`](docs/architecture.md) — topology and data flow.
2. [`docs/memory_model.md`](docs/memory_model.md) — static accounting and exclusions.
3. [`docs/optimizer_design.md`](docs/optimizer_design.md) — FP32 master, BF16 moments, SR, serial/overlap.
4. [`docs/checkpoint_protocol.md`](docs/checkpoint_protocol.md) — TT_RAW_V1 and recovery boundaries.
5. [`docs/experiment_history.md`](docs/experiment_history.md) — historical milestones and failures.
6. [`docs/limitations.md`](docs/limitations.md) — claims that must not be made.
7. [`benchmarks/results.md`](benchmarks/results.md) — numbers with scope.

## Companion repository

The evidence exploration CLI, Agent Skill, and interactive browser demo live separately:

**https://github.com/zhuzhule2331/HeteroTrain-Explorer**

The Explorer is CPU-only and does not launch training.

## License and data boundary

Original repository code and documentation are released under the **Non-Commercial Research and Portfolio License (`LicenseRef-NC-Research-1.0`)**. Third-party libraries and model/data assets remain under their own terms. No model weights, tokenizers, corpora, raw logs, checkpoint binaries, private evidence, server paths, GPU UUIDs, or credentials are distributed here. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
