# TianBao OmniEval V3.3 — Post-training Regression and Model Comparison

- Date: 2026-12-11 (Asia/Shanghai)
- Status: **PARTIAL**: 100-sample text core + 24 held-out persona/state; no multimodal or full agent matrix.
- Models: Base, historical QLoRA V4 (LoRA adapter), Step2516 (full BF16 checkpoint).
- No training, no checkpoint modification, no model promotion.

## Headline

| Test | N | Base | QLoRA | Step2516 |
|---|---|---:|---:|---:|
| GSM8K | 100 | 0.89 | 0.87 | **0.65** |
| IFEval strict (paired) | 89 | 0.820 | 0.854 | **0.685** |
| C-Eval | 100 | 0.72 | 0.72 | 0.76 |
| CMMLU | 100 | 0.78 | 0.77 | 0.72 |
| Persona identity keyword | 24 | 4/24 | 4/24 | 8/24 |
| No-camera state refusal | 2 | 0/2 | 0/2 | 2/2 |

**Step2516 is not a deployment candidate.** Its GSM8K and IFEval regressions are
large and selective; C-Eval/CMMLU are mixed. Persona/state improved but does not
offset the reasoning loss. QLoRA preserves general capability but does not fix
the held-out persona/state behavior.

## Files

- `BASE_VS_QLORA_VS_STEP2516_REPORT.md`
- `TRAINING_REGRESSION_REPORT.md`
- `GENERATION_DEGENERATION_REPORT.md`
- `PERSONALITY_AGENT_RELIABILITY_REPORT.md`
- `MODEL_COMPARISON_SUMMARY.json`
- `PAIRED_MODEL_RESULTS.csv`
- `FAILURE_CASES.jsonl` (full archive only in public release)
- `BASE_PERFORMANCE_REFERENCE.csv`
- `STEP_PERFORMANCE_SUMMARY.csv`
- `GPU_TELEMETRY.csv`
- `charts/` (model capability, general knowledge, persona/state, anomaly, TTFT, GPU)
- `step2516/core/raw_outputs.jsonl`, `step2516/general/...`
- `qlora/core/raw_outputs.jsonl`, `qlora/general/...`, `qlora/holdout/...`
- `base_holdout/core/raw_outputs.jsonl`
- `run_v33_parallel.py`, `analyze_v33_final.py`, `charts_v33.py`
- `V33_CORE_MANIFEST.jsonl`, `V33_GENERAL_MANIFEST.jsonl`, `V33_HOLDOUT_MANIFEST.jsonl`
- `V33_RUN_CONFIG.json`, `MODEL_IDENTITY.json`

## Reproduction

The two vLLM servers are launched with BF16, context 4096, TP1/PP1,
`enforce_eager=true`, prefix caching off, gpu_memory_utilization 0.92:

```bash
# Step2516 on GPU0:18025
# Base+QLoRA LoRA on GPU1:18026
python run_v33_parallel.py --manifest V33_CORE_MANIFEST.jsonl --out-dir step2516/core \
  --base-url http://127.0.0.1:18025 --model step2516 --concurrency 6
python run_v33_parallel.py --manifest V33_CORE_MANIFEST.jsonl --out-dir qlora/core \
  --base-url http://127.0.0.1:18026 --model qlora --concurrency 12
python analyze_v33_final.py
python charts_v33.py
```

## Limits

- 100-row text screening, not a full benchmark; Wilson intervals are wide.
- Base raw outputs are frozen P1 data reused by sample ID; QLoRA is an adapter,
  not a merged checkpoint.
- Base/QLoRA on GPU1 and Step2516 on GPU0; latency is not a same-GPU training claim.
- FollowBench and persona have no automatic correctness scorer; raw/manual audit.
- ChartQA, AISHELL, MVBench, full BFCL/LoCoMo/LongMemEval/tau2, and official
  FullDuplexBench scoring are **NOT_TESTED**.
- No real playback and no Omni duplex in V3.3; the Omni service was stopped to
  free the GPUs for this standard-vLLM regression.
