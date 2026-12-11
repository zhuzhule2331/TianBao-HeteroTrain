# TianBao Project Achievements — 2026-12-11

One-page technical summary for research exchange, AI Infra engineering review, and
agent-development interviews. It is a closed loop, not a list of every experiment.

## 1. Why this project exists

The target was an **8.19B-parameter language backbone** (MiniCPM-o 4.5:
8,189,195,264 parameters) on **two RTX 3090 24 GiB GPUs** in WSL2, with **no GPU
P2P**. The questions were practical:

- Can a full-parameter SFT state fit and complete on commodity GPUs?
- Can the resulting checkpoint actually serve text, image, audio, and duplex
  interaction at usable latency?
- If training changes behavior, which capabilities are retained and which are
  damaged?
- Which model should be deployed today, and what must be fixed before the next
  one?

The project deliberately separates **training**, **weight audit**, **single-GPU
inference**, **dual-GPU Omni deployment**, **full-duplex interaction**,
**reliability engineering**, **post-training regression**, and **model selection**.
System-layer fixes are never reported as weight improvements.

## 2. The resource constraint and the training approach

| Constraint | Consequence |
|---|---|
| 2 × 24 GiB GPUs, no P2P | Full optimizer state cannot be replicated per GPU |
| 8.19B language parameters | BF16 weights alone are about 15.25 GiB |
| Step 2516 logical training state | 76.2678 GiB across two rank files |
| WSL2 | Pageable CPU offload only; no pinned-memory assumption |
| Consumer hardware | Throughput and latency claims must stay narrow |

The system combines FSDP2 sharding, pageable CPU offload, a small GPU-resident
layer set, FP32 CPU master weights, BF16 optimizer moments with stochastic
rounding, native CPU/CUDA update paths, and a transactional two-rank checkpoint
protocol. Step 2516 was committed and exported as a language-backbone
checkpoint. The export is an engineering result; it is not proof that the
checkpoint is a better assistant.

**Measured training facts, with scope:**

- Historical fixed-sample 8K ABBA: **141.653759 → 265.394299 input tok/s**
  (16,371 inputs / 17 targets; historical H-grade result).
- Synthetic 32K one-step capacity: **194.569906 s; 336.824955 input tok/s**
  (P10 BF16 + activation offload; optimizer reset; not a training epoch).
- Synthetic 40K split-layer inference: **40,952 prompt + 8 decode tokens;
  5.625 GiB KV** (capacity experiment, not training).
- Short-eval DP1→DP2: **216.853948 → 113.247167 s; 1.914873×** on 189 cases,
  with 189/189 identical answers. This is evaluation throughput, not training
  speedup.
- Native optimizer update reduced local update time by **18.90%**, but the
  full-step delta was about **1.44%**; it is not an 18.9% end-to-end speedup.
- 12 CPU threads produced the lowest sampled steady step in a short screen
  (40.658473 s vs 41.334711 s at 2 threads, about 1.64%); this is a screen, not
  a production optimum.

The honest claim is: **the training system completed a full-parameter SFT run on
two commodity GPUs and produced a reproducible checkpoint**. It is not a claim of
11× or 19% general training acceleration.

## 3. Single-GPU serving baseline (OmniEval V3.1)

Standard vLLM 0.28.0+cu129, BF16, TP=1, PP=1, context 4096, eager mode, prefix
caching off, one RTX 3090.

| Item | Measured |
|---|---|
| Model load | 17.14 GiB |
| KV cache | 19,408 tokens total |
| Token matrix | 56/56 legal cells; 1,680/1,680 requests successful |
| Short-input TTFT | about 88–120 ms |
| TPOT P50 | 37.8–46.5 ms/token |
| GSM8K / C-Eval / CMMLU | 88.00% / 73.20% / 77.76% |
| IFEval prompt strict | 435/541 (80.4%) |
| ChartQA / OCRBench | 2036/2500 (81.4%) / 859/1000 (85.9%) |
| MMAU Test-mini local subset | 146/200 (73.0%) |
| One-hour soak | 2,201/2,201 successful; TTFT P50 111.4 ms; drift +0.9% |

This established that the backbone can serve text and media on one consumer GPU
with stable memory. It did **not** test the trained Step2516 checkpoint; V3.1 is
the BASE baseline.

## 4. Dual-GPU native Omni and full-duplex behavior (V3.2)

The BASE model ran on the existing vLLM-Omni service with a **module-stage
split**, not language-model PP=2: Thinker on GPU0; Talker and Code2Wav on GPU1.
GPU1 also hosted the display service and was not stopped.

Across 90 formal scenarios:

- D01 fixed greeting: **30/30** functional; TTFA_turn P50 685.7 ms.
- D02 varied real speech: **30/30** functional; TTFA_turn P50 −300.3 ms.
- D02N natural QA: **10/10** functional; TTFA_turn P50 −3089.1 ms.
- D03 pause/hesitation: **1/5** functional.
- D04 real barge-in: **0/5** strict.
- D05 modify intent: **0/5** strict.
- D06 false trigger: **5/5** false responses.

Key finding: the native model often starts speaking **before the user finishes**.
There were 42 negative TTFA_turn samples across all 90 records; the pooled
65-response normal cohort had 22. Barge-in cancellation worked, but recovery did
not: 4/5 sessions cancelled the old response and produced no new reply. All D06
silence/noise/background sessions produced speech. Real playback, underrun, and
true interruption latency were unavailable in WSL2; playback-buffer results are
SIMULATED.

## 5. Reliability engineering (V3.2.1)

A 13-case paired B0/B1 test separated native policy from a system-layer gate.
B1 adds server-VAD / `force_listen`, a 1200 ms release silence, a no-speech commit
guard, and a labelled client `response.create` probe.

| Policy | Strict | Functional | Note |
|---|---:|---:|---|
| B0 native | 0/13 | — | early/false responses |
| B1 gate | **12/13** | 11/13 | client-assisted, not model-native |

- D02N first audio: **4.49 s after source end**.
- D03 first audio P50: **2.60 s after source end**.
- D04/D05 cancellation proxy: **421–635 ms**; recovery audio 6/6, plausible 4/6.
- D06: silence and Gaussian noise gated; **background speech still false** (2/3).

The gate improved turn-taking but added latency and changed the control input.
It is a legitimate **system-layer** result, not evidence that the model weights
learned better interruption behavior.

## 6. Post-training regression (V3.3)

Base, historical QLoRA V4 (r=8 adapter on q_proj/v_proj; 3,833,856 trainable
parameters), and full-parameter Step2516 were compared with frozen prompts and
decoding settings.

| Test | N | Base | QLoRA | Step2516 |
|---|---:|---:|---:|---:|
| GSM8K final-number | 100 | **0.89** | 0.87 | **0.65** |
| IFEval strict paired | 89 | **0.820** | 0.854 | **0.685** |
| C-Eval letter | 100 | 0.72 | 0.72 | **0.76** |
| CMMLU letter | 100 | **0.78** | 0.77 | 0.72 |
| Persona identity (24 rows; 12 unique) | 24 | 4 | 4 | **8** |
| No-camera refusal (V3.3) | 2 | 0/2 | 0/2 | **2/2** |

Step2516 shows **selective catastrophic forgetting**: GSM8K −24 pp and IFEval
−13.5 pp, while C-Eval rises 4 pp and CMMLU falls 6 pp. The 35 GSM8K errors are
coherent-but-wrong reasoning, not empty or repetitive output. IFEval has 27
unique any-anomaly rows (17 truncation, 19 repetition, overlapping) versus Base
19%. QLoRA preserves general text capability but does not repair persona/state
behavior.

Protocol limits: performance did not set `ignore_eos`; Step2516 emitted EOS at
15/32/37 tokens, so that table is not a fixed-output-length comparison. Base and
Step ran on different GPUs; their latency difference is not a training-speed
claim.

## 7. Multimodal retention and prompt control (V3.4)

| Test | N | Base | QLoRA | Step2516 |
|---|---:|---:|---:|---:|
| ChartQA overall | 100/20 | 63/100 | 70% (20) | **74/100** |
| ChartQA Human | 50/10 | 66% | 60% (10) | 70% |
| ChartQA Augmented | 50/10 | 60% | 80% (10) | 78% |
| AISHELL CER P50 | 30 | 0.000 | 0.000 | 0.049 |
| AISHELL CER mean | 30 | 0.216 | 0.326 | **1.483** |
| Persona identity (12 unique) | 12 | 2/12 | 2/12 | 4/12; **7/12 prompt** |
| No-camera refusal | 1 | 0/1 | 0/1 | 1/1 |

- **Vision is retained** on ChartQA: 18 Base-wrong→Step-right vs 7
  Base-right→Step-wrong. This does not generalize to all visual tasks.
- **Audio is degraded**: Step2516 has 9/30 `<|SOA|>…<|EOA|>` special-token cases,
  886 insertions, CER mean 1.483. This is a real multimodal regression.
- QLoRA's ChartQA result is only a 20-case subset; it is not directly comparable
  to the 100-case Base/Step numbers.
- AISHELL CER is the per-sample mean, not a corpus-global CER.
- Base + system prompt: identity 2/12 and refusal 0/1. **Prompting does not
  reproduce the trained persona.**
- Step2516 + prompt: identity 7/12 and refusal 1/1, but the math/instruction
  regression remains.

Corrected evidence: 524 executions = 324 core + 200 general, not 524 independent
held-out rows. The “24 persona” rows are 12 unique questions duplicated under two
labels. The 89 Base IFEval rows come from 11 NLTK `punkt_tab` scorer errors, not
missing questions. FollowBench was executed but has no frozen quality scorer.
The V3.3 public manifests exposed full questions and private prompts; V3.4
records this and its public slim excludes them.

## 8. What worked, what did not

**Worked:**

- FSDP2 + CPU offload + transactional checkpoints completed a 2,516-step
  full-parameter SFT and produced a loadable export.
- Single-GPU vLLM served text, image, audio, and video with stable memory.
- Module-stage dual-GPU Omni placement made native duplex runnable.
- The V3.2.1 turn gate improved strict turn-taking from 0/13 to 12/13.
- ChartQA and general text capability are largely retained in Step2516.
- QLoRA preserves general text capability.

**Did not work:**

- Native model turn-taking: early speech, false triggers, failed barge-in
  recovery.
- Step2516 reasoning/instruction retention: GSM8K −24 pp, IFEval −13.5 pp.
- Step2516 audio robustness: special tokens, insertions, CER 1.483.
- Base + system prompt as a persona substitute.
- Real playback, official FullDuplexBench scoring, full agent execution, and
  Step2516 native duplex remain unmeasured.

## 9. Final model decision

| Candidate | Decision | Reason |
|---|---|---|
| **Base** | **Current fallback** | Best general text, vision, and ASR retention |
| Base + system prompt | Insufficient | Identity 2/12, refusal 0/1 |
| QLoRA V4 | Not a general replacement | Preserves text, does not repair persona/state |
| Step2516 | **Not deployable** | Reasoning, instruction, and audio regressions |

No production model was switched. No M1 single-GPU acceptance is claimed.

## 10. Next step: recovery, not promotion

The recovery plan uses math/instruction replay, general-retention data,
train/test isolation, checkpoint gates, LoRA-vs-full-SFT control, token-based
ratios, joint persona/capability selection, and early stop/rollback. Frozen
GSM8K/IFEval test rows must never be used as replay data. The next checkpoint
must pass hard gates on GSM8K, IFEval, C-Eval/CMMLU, ChartQA, AISHELL CER, and
persona/state before any deployment discussion.

**Closed loop:** training → weight audit → single-GPU inference → dual-GPU Omni →
full-duplex interaction → reliability optimization → post-training regression →
model selection → recovery plan.

**Release status:** V3.4 public slim is safe as a standalone artifact, but
merging the V3.3/V3.4 branch history into `main` is **RELEASE_BLOCKED** by the
public-data exposure recorded in `PUBLIC_RELEASE_SECURITY_AUDIT.md`.
