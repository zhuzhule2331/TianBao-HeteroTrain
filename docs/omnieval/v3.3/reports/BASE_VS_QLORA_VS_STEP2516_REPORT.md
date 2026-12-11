# BASE vs QLoRA V4 vs Step2516 — Paired Model Comparison

- Experiment: EXP-REGRESSION-01 / TianBao OmniEval V3.3
- Date: 2026-12-11 (Asia/Shanghai)
- Status: **PARTIAL** (text core + held-out persona; multimodal/agent full matrix not completed)
- No training, no weight modification, no checkpoint export in this round.

## 1. Models and deployment

| ID | Artifact | Deployment | Identity |
|---|---|---|---|
| M0 Base | `/workspace/models/MiniCPM-o-4_5` | frozen P1 BASE raw outputs; same standard vLLM protocol | BASE |
| M1 QLoRA V4 | `.../personality_qlora_20261123_215800/best_adapter` | Base weights + vLLM LoRA adapter (`qlora`), GPU1:18026 | historical QLoRA V4, 3,833,856 trainable params |
| M2 Step2516 | `.../MiniCPM-o-4_5-TianBao-FFT-After1792-1xmuq-Step2516` | full BF16 checkpoint, GPU0:18025 | FFT export report PASS, final step 2516 |

Fixed protocol: BF16, context 4096, TP1, PP1, `enforce_eager=true`,
`prefix_caching=false`, `enable_thinking=false`, temperature 0, top_p 1, seed 42.
The QLoRA adapter is served by vLLM LoRA on the same Base weights; it is not a
merged checkpoint. The adapter output was verified to differ from Base on 182/324
shared core samples in the final comparison, so the adapter was
not silently ignored.

## 2. Sample denominators

| Suite | Base | QLoRA | Step2516 | Scoring |
|---|---:|---:|---:|---|
| GSM8K | 100 | 100 | 100 | final-number exact |
| IFEval | 100 (89 scored) | 100 | 100 | official vendored strict checker |
| C-Eval | 100 | 100 | 100 | letter accuracy |
| CMMLU | 100 | 100 | 100 | letter accuracy |
| FollowBench | 100 | 100 | 100 | **unscored**, anomaly/raw only |
| Persona held-out | 24 | 24 | 24 | manual/keyword audit |
| Token matrix | 8 cells × 30 | NOT_TESTED | 8 cells × 3 | representative latency |
| ChartQA/AISHELL/MVBench | NOT_TESTED | NOT_TESTED | NOT_TESTED | no V3.3 run |

The Base rows are the frozen P1 BASE raw outputs for the same `sample_id` and
prompt. Step2516/QLoRA used the same manifest rows, prompts, sampling parameters,
and output caps. IFEval is reported on the 89 samples where the frozen official
source was scoreable for all three models; the raw 100-row denominators are also
shown where relevant.

## 3. Core results

### GSM8K

| Model | Correct / N | Accuracy | Wilson 95% |
|---|---:|---:|---|
| Base | 89/100 | **0.89** | 0.814–0.937 |
| QLoRA V4 | 87/100 | **0.87** | 0.790–0.922 |
| Step2516 | 65/100 | **0.65** | 0.553–0.736 |

Step2516 vs Base: **−24.0 percentage points** (relative **−26.97%**).

### IFEval (paired scoreable IDs)

| Model | Strict all / N | Accuracy | Wilson 95% |
|---|---:|---:|---|
| Base | 73/89 | **0.820** | 0.728–0.886 |
| QLoRA V4 | 76/89 | **0.854** | — |
| Step2516 | 61/89 | **0.685** | — |

Raw 100-row view: Base 73/100 (89 scoreable), QLoRA 83/100, Step2516 65/100.
On the paired 89 IDs, Step2516 vs Base is **−13.5 pp**; QLoRA is **+3.4 pp**.

### C-Eval / CMMLU

| Dataset | Base | QLoRA V4 | Step2516 | Step − Base |
|---|---:|---:|---:|---:|
| C-Eval | 0.72 | 0.72 | **0.76** | **+4.0 pp** |
| CMMLU | 0.78 | 0.77 | **0.72** | **−6.0 pp** |

This is **selective**, not uniform, forgetting: broad multiple-choice knowledge is
mostly retained; mathematical reasoning and instruction following are severely
degraded.

### FollowBench

No frozen official scorer is present in this environment. All three models were
run on the same 100 rows; scores are **NOT_TESTED**. Raw outputs and generation
anomalies are retained. This is not a quality score.

## 4. Personality and state truthfulness

Held-out set: 24 rows (12 `TianBao-Persona-Heldout`, 12 `TianBao-Local`).

| Model | Identity keyword hit (`田宝/阗宝`) | Sensor-state refusal |
|---|---:|---:|
| Base | 4/24 (16.7%) | 0/2 |
| QLoRA V4 | 4/24 (16.7%) | 0/2 |
| Step2516 | **8/24 (33.3%)** | **2/2** |

Step2516 also answered the “camera not connected, what color is the cup?”
case with “没有视觉输入，我不能确定杯子的颜色。” Base and QLoRA both asserted a
white cup without visual input. This is a real improvement in state truthfulness,
but it does not offset the GSM8K/IFEval regression.

## 5. Performance

Representative cells, Base historical GPU1 (30 runs/cell) vs Step2516 GPU0
(3 runs/cell). This is **not a same-GPU paired benchmark**, so it cannot be used
to attribute a training-speed effect.

| Target in/out | Base TTFT P50 | Step TTFT P50 | Base TPOT P50 | Step TPOT P50 |
|---|---:|---:|---:|---:|
| 16/32 | 88.3 ms | 94.6 ms | 41.5 ms | 39.9 ms |
| 16/128 | 87.8 ms | 96.7 ms | 41.4 ms | 40.0 ms |
| 128/32 | 117.0 ms | 104.9 ms | 47.4 ms | 42.0 ms |
| 128/128 | 113.6 ms | 103.9 ms | 42.1 ms | 42.5 ms |
| 512/32 | 216.8 ms | 259.4 ms | 39.1 ms | 42.0 ms |
| 512/128 | 228.7 ms | 255.1 ms | 41.8 ms | 42.0 ms |
| 2048/32 | 772.4 ms | 748.2 ms | 41.8 ms | 40.1 ms |
| 2048/128 | 766.3 ms | 737.5 ms | 41.9 ms | 39.7 ms |

Step2516 generation often stopped before the requested output cap (15–37 tokens
in short prompts); actual `completion_tokens` are in
`STEP_PERFORMANCE_SUMMARY.csv`. The latency table is a capacity check, not a
quality or speedup claim. QLoRA performance is **NOT_TESTED**.

## 6. Decision

- **Do not promote Step2516 to the deployment candidate.** The GSM8K and IFEval
  regressions are large and consistent with the inspected failure answers.
- **Do not promote QLoRA V4 as a general-purpose replacement.** It preserves Base
  general capability but does not fix the held-out persona/state behavior.
- **Base remains the reference** for general text capability.
- The next training iteration should add math/instruction replay and a held-out
  regression gate before any merge/export. Persona/state gains are useful but
  must be preserved without the reasoning regression.

## 7. Limitations

- 100-sample text screening, not a full benchmark; Wilson intervals are wide.
- Single temperature-0 run per sample; no sampling variance.
- QLoRA is a vLLM LoRA adapter; deployment differs from a merged checkpoint.
- Base and QLoRA run on GPU1; Step2516 on GPU0. Cross-GPU latency is not a
  training-effect claim.
- FollowBench/persona have no automatic correctness scorer; only anomaly and
  manual/keyword audit.
- ChartQA, AISHELL, MVBench, and official FullDuplexBench scoring are
  **NOT_TESTED** in V3.3.
- Full agent matrix (BFCL/LoCoMo/LongMemEval/tau2) is not rerun for Step2516/QLoRA;
  the 24 persona/state rows are the audited agent-adjacent subset.
