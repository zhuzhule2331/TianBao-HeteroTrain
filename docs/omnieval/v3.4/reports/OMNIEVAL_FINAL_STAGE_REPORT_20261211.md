# TianBao OmniEval — Final Stage Report (2026-12-11)

**Status: PARTIAL FINAL DELIVERY.** The chain is complete through V3.4 core
multimodal checks, but not every planned multimodal/agent test was executed.
No model is promoted. No production port or GPU1 display service was touched.
V3.1–V3.3 published artifacts remain frozen; V3.4 is an independent increment.

## 1. Historical QLoRA

P2 reviewed V1–V4. The selected historical adapter is QLoRA V4
(`personality_qlora_20261123_215800`, 3,833,856 trainable parameters, r=8 on
q_proj/v_proj). The prior runs used different protocols and cannot be merged into
a strict performance table. V3.4 reran the adapter only on the shared V3.3/V3.4
protocols.

## 2. Full-parameter HeteroTrain

The language backbone is 8,189,195,264 parameters. FSDP2 pageable CPU offload,
16 resident layers per rank, FP32 CPU master, BF16 moments with stochastic
rounding, heterogeneous AdamW, transactional TT_RAW_V1 checkpointing. Final
experimental SFT step: 2516. That is a training-system result, not a claim that
Step2516 is a better deployment model.

## 3. Single-GPU Base inference

P1 BASE on one RTX 3090: 56/56 token-matrix cells, 1,680/1,680 measured requests,
TTFT about 88–120 ms for short inputs, TPOT P50 37.8–46.5 ms; GSM8K 88.0%,
C-Eval 73.2%, CMMLU 77.76%, IFEval strict 80.4%, ChartQA 81.4%, OCRBench 85.9%,
MMAU 73.0%, one-hour soak 2,201/2,201. These are the frozen reference numbers.

## 4. Dual-GPU native Omni

Stage0 Thinker on GPU0; Stage1 Talker + Stage2 Code2Wav on GPU1. No NVLink/P2P.
The service was run on 18030 with BASE. Stage2 per-request timing is not exposed;
no fake Stage2 number is reported.

## 5. Full-duplex performance

V3.2 EXP-DUPLEX-01: 90 cases, 88 functional responses. D01 fixed greeting 30/30,
TTFA_turn P50/P95 685.7/741.1 ms, RTF_gen 0.854/0.865. D02 varied real speech
30/30 but 18/30 spoke before commit. D02N 10/10 early. D04/D05 barge/modify:
0/5 strict recovery. D06: 5/5 false triggers. TTAP and real playback unavailable.

## 6. Reliability guard

V3.2.1 paired 13 cases: B0 0/13 strict, B1 12/13 transport, 11/13 functional.
D02N first audio 4.49 s after source end; D03 2.60 s. D04/D05 new audio 6/6,
manual semantic 4/6. D06 2/3 gated; background speech still false. B1 is
client-assisted (server VAD, `force_listen`, 1200 ms release, no-speech commit
guard), not model-native. Real speaker stop remains UNAVAILABLE.

## 7. Three-model text regression

V3.3, 524 executions per model (324 core + 200 general; **not** 524 independent
held-out):

| Test | Base | QLoRA | Step2516 |
|---|---:|---:|---:|
| GSM8K | 0.89 | 0.87 | **0.65** |
| IFEval paired 89 | 0.820 | 0.854 | **0.685** |
| C-Eval | 0.72 | 0.72 | 0.76 |
| CMMLU | 0.78 | 0.77 | 0.72 |
| Persona identity (12 unique) | 2/12 | 2/12 | 4/12 |
| No-camera state refusal | 0/1 | 0/1 | 1/1 |

Step2516 has a selective catastrophic reasoning/instruction regression, while
C-Eval/CMMLU are mixed/preserved. QLoRA preserves general text capability; it
does not fix persona/state.

**V3.3 audit correction:** the 24 “held-out persona rows” are 12 unique questions
duplicated under two labels. IFEval Base has 89 scoreable rows because 11 Base
rows hit an NLTK `punkt_tab` scorer dependency error, not because those questions
do not exist. See `V33_EVIDENCE_AUDIT.md`.

## 8. Degeneration

Step2516 GSM8K 100 rows: 0 empty/repetition/template flags; 35 coherent-but-wrong
reasoning answers. IFEval: 17 truncation + 19 repetition flags, 27 unique
any-anomaly (overlap). Base IFEval 19%, QLoRA 21%. A repetition-only guard would
miss the math regression.

## 9. V3.4 multimodal retention

ChartQA (same 100 Base IDs; 50 Human/50 Augmented):

| Model | N | Human | Augmented | Overall |
|---|---:|---:|---:|---:|
| Base | 100 | 0.66 | 0.60 | 0.63 |
| Step2516 | 100 | 0.70 | 0.78 | **0.74** |
| QLoRA | 20 | 0.60 | 0.80 | 0.70 on 20 |

On the 20-case comparable subset, Base/Step/QLoRA are all 14/20; QLoRA changes
no ChartQA answer. Step2516 visual accuracy is **not degraded** on this subset;
it is higher than Base on the 100-case selection (+11 pp, with 18 base-wrong ->
model-right vs 7 base-right -> model-wrong).

AISHELL real Chinese speech (30):

| Model | CER P50 | CER mean | max | special-token cases | insertions |
|---|---:|---:|---:|---:|---:|
| Base | 0.000 | 0.216 | 4.4 | 1 | 67 |
| QLoRA | 0.000 | 0.326 | 4.4 | 1 | 522 |
| Step2516 | 0.049 | **1.483** | 9.29 | **9** | 886 |

Step2516 audio is **degraded**, with `<|SOA|>...<|EOA|>` speaker/metadata tokens
and English/hallucinated spans. This is not a visual failure; it is a real
audio-output regression.

OCRBench/TextVQA/MVBench were **NOT_TESTED** in V3.4 due time. No pass is claimed.

## 10. Base + system prompt

G0 Base no prompt: identity 2/12, no-camera refusal 0/1.
G1 Base + frozen prompt: identity 2/12, refusal 0/1 (no meaningful gain).
G2 QLoRA no prompt: 2/12, 0/1.
G3 Step2516 no prompt: 4/12, 1/1.
G4 Step2516 + same prompt: **7/12**, 1/1.

The system prompt improves Step2516 identity but Base+prompt does not reach the
same identity behavior. Prompt is not a replacement for the weight-level persona
in this test. No true tool execution environment was present; this is
model-side state behavior only, not Agent task success.

## 11. Resources and deployment trade-off

Two RTX 3090, 24 GiB each, no P2P. Base/QLoRA on GPU1; Step2516 on GPU0. The
fixed protocol was BF16/4096/TP1/PP1/eager/prefix-cache-off. Different GPUs mean
latency differences are not training effects. V3.3 performance did not force
output length; `ignore_eos` was not set, and Step2516 often emitted EOS at 15–37
tokens. No speedup claim is made.

## 12. Model selection

- **Current tentative deployment / fallback:** Base, optionally with a system
  prompt; it is the safest general and ASR model in these results.
- **Research candidate:** Step2516 only for the persona/state behavior, after a
  recovery SFT that restores GSM8K/IFEval and fixes AISHELL special tokens.
- **Not recommended for deployment:** Step2516 as-is. QLoRA V4 is not a general
  replacement and does not fix held-out persona/state.
- **Do not switch production**; no model was promoted. M1 single-GPU acceptance
  is not claimed.

## 13. Recovery plan

See `TRAINING_RECOVERY_PLAN.md`: math/instruction replay, general retention data,
token-based mixture accounting, checkpoint gates, LoRA-vs-full same-data control,
early stopping/rollback, and a hard rule not to train on frozen formal test rows.

## 14. Limits and unfinished

- 100-row text/ChartQA screens, not full official suites.
- 20-case QLoRA ChartQA, 30-case AISHELL.
- No OCRBench/TextVQA/MVBench/full Agent matrix/Step2516 Omni.
- Persona: 12 unique questions; 24 rows are duplicates.
- V3.3 public manifests contained third-party questions/private persona prompts;
  V3.4 public slim excludes full manifests. V3.3 is not silently rewritten.
- Real playback, actual speaker stop, Stage2 per-request timing remain unavailable.
