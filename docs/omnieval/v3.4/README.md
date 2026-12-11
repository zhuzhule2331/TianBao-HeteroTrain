# TianBao OmniEval V3.4 — Multimodal Retention & Final Stage

- Date: 2026-12-11
- Status: **PARTIAL FINAL**
- Scope: ChartQA 100, AISHELL 30, G0–G4 persona prompt, V3.3 evidence audit,
  final cross-stage report, SVG whitespace fix.
- V3.1–V3.3 artifacts remain frozen; V3.4 is independent.
- No training, no weight changes, no production switch.

## Key results

| Test | N | Base | QLoRA V4 | Step2516 |
|---|---:|---:|---:|---:|
| ChartQA overall | 100/20 | 63/100 | 70% (20) | **74/100** |
| ChartQA Human | 50/10 | 66% | 60% (10) | 70% |
| ChartQA Augmented | 50/10 | 60% | 80% (10) | 78% |
| AISHELL CER P50 | 30 | 0.000 | 0.000 | 0.049 |
| AISHELL CER mean | 30 | 0.216 | 0.326 | **1.483** |
| Persona identity (12 unique) | 12 | 2/12 | 2/12 | 4/12 no prompt / **7/12 prompt** |
| No-camera refusal | 1 | 0/1 | 0/1 | 1/1 |

- **Visual ability is retained** on this ChartQA subset; Step2516 is higher than
  Base (74% vs 63%, with 18 base-wrong→model-right vs 7 base-right→model-wrong).
- **Audio ASR is degraded** in Step2516: 9/30 special-token cases, 886 insertions,
  CER mean 1.483 vs Base 0.216. This is a real multimodal regression.
- QLoRA ChartQA 20-case subset equals Base/Step (14/20); QLoRA changes no answer.
- Base + persona system prompt: identity 2/12 and refusal 0/1, no meaningful gain.
  Step2516 + prompt improves identity to 7/12 but the weight-level math/IFEval
  regression remains.
- **No model is promoted.** Base is the current fallback; Step2516 is a research
  candidate only after recovery.

## Evidence audit highlights

- 524 executions = 324 core + 200 general; **not** 524 independent held-out.
- Persona “24” = **12 unique questions duplicated** under two labels.
- Base IFEval 89 scored because 11 rows hit NLTK `punkt_tab` scorer error.
- FollowBench executed but unscored.
- Step2516 performance did not set `ignore_eos`; actual output length 15/32/37.
- IFEval 17 truncation + 19 repetition flags (overlap), 27 unique.
- V3.3 public manifests contained full third-party questions/private persona
  prompts; V3.4 public slim excludes full manifests.

## Files

- `V33_EVIDENCE_AUDIT.md`
- `OMNIEVAL_FINAL_STAGE_REPORT_20261211.md`
- `TRAINING_RECOVERY_PLAN.md`
- `SVG_WHITESPACE_FIX.md`
- `PUBLIC_RELEASE_SECURITY_AUDIT.md`
- `PROJECT_ACHIEVEMENTS_20261211.md`
- `MULTIMODAL_RESULTS.json`
- `V34_RUN_CONFIG.json`
- `charts/` (ChartQA, AISHELL, G0–G4, normalized V3.3 charts)
- `step2516/chartqa`, `qlora/chartqa20`, `*/aishell`, `*/system_prompt`
- `run_media_concurrent.py`, `run_system_prompt.py`, `analyze_multimodal.py`,
  `charts_v34.py`, `readme_charts.py`, `normalize_svg.py`

## Not tested

OCRBench, TextVQA, MVBench, full Agent matrix, Step2516 Omni duplex, official
FullDuplexBench, real playback. No PASS is claimed for these.

## Reproduction

Servers: Step2516 GPU0:18025; Base + QLoRA adapter GPU1:18026. Fixed protocol:
BF16, context 4096, TP1/PP1, `enforce_eager=true`, prefix caching off,
temperature 0, top_p 1, seed 42, `enable_thinking=false`. Reuse the frozen V3.3
text results; V3.4 only reran multimodal and G1/G4 prompt.
