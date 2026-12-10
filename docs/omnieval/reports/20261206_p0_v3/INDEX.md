# P0 Artifact Index — OmniEval V3

- Run: `20261206_p0_v3`
- Scope: P0 read-only audit; no model load, no server start, no training.

## Primary reports

| Report | File |
|---|---|
| P0 gate | `P0_GATE_REPORT.md` |
| Environment | `environment_inventory.md` |
| Capability matrix | `capability_matrix.md` |
| Model inventory | `model_inventory.json` |
| Tensor audit | `model_tensor_audit.json` |
| Dataset audit | `DATASET_AUDIT_REPORT.md` |
| Dataset registry | `validated_registry.json` |
| Leakage | `DATA_LEAKAGE_REPORT.md` |
| Code reuse inventory | `CODE_REUSE_INVENTORY.md` |
| P1 matrix | `P1_EXECUTION_MATRIX.md`, `p1_execution_matrix.json` |
| CPU tests | `METRICS_UNIT_TEST.log` |
| Audio alignment | `AUDIO_ALIGNMENT.md`, `AUDIO_ALIGNMENT.json` |
| Video alignment | `VIDEO_ALIGNMENT.json` |
| Frozen manifest | `../manifests/FROZEN_MANIFEST_V3.json` |
| P1 manifests | `../manifests/p1_*.jsonl`, `../manifests/p1_audio_aligned.jsonl` |
| P1 formal runbook | `../../reports/20261207_p1_formal/RUNBOOK.md` |

## Raw evidence

- `evidence/` — system/GPU/ports, Python/pip, vLLM/vLLM-Omni CLI, model files, Omni duplex source, deploy config, training closeout.
- `manifest_validation.json` — corrected V3 media validation.
- `manifest_validation_source_defect.json` — original image locator defect summary (1,775 failures).
- `manifest_validation_failures.jsonl` — corrected-run failures (0 lines expected).
- `manifest_validation_failures_source_defect.jsonl` — preserved only if present; may be empty because the failed run's individual file was truncated by the rerun.
- `model_tensor_audit.json` — 1,414-tensor BASE vs FFT comparison.
- `overlap_results.json`, `overlap_hits.jsonl`, `overlap_flags.jsonl` — admitted-pool audit.
- `plan_contact_results.json`, `plan_contact_flags.jsonl` — actual plan/selected/parent plan audit.
- `p1_selection_summary.json` — P1 selections and excluded overlap candidates.
- `p1_manifest_build.log`, `manifest_validation_v3.log`, `model_tensor_audit.log`, `overlap_audit.log`, `plan_contact_audit.log`, `p0_steps.status` — run logs.

## Important corrections

- QLoRA V4 path is `personality_qlora_20261123_215800`, not `...212519`.
- Export `updated_tensors=399` is a considered-set count; 386 LLM tensors are bytewise changed, 13 normalization tensors are unchanged, and all non-LLM tensors are identical.
- Frozen `image_real.jsonl` has 1,775 broken locators; use `image_real_v3.jsonl` and `chartqa_test_v3.jsonl`.
- `p1_audio.jsonl` has 168/200 VoiceBench/sd-qa rows pointing at the wrong Parquet row; use `p1_audio_aligned.jsonl` for formal audio. The original is unchanged.
- Native duplex is source-confirmed, not runtime-tested on this host.
