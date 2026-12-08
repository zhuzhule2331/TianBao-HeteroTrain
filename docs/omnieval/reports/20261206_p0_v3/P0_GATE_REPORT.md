# P0 Gate Report — TianBao OmniEval V3

- Report time: 2026-12-06
- Scope: P0 only (read-only environment/model/data audit, frozen manifests, data loader, model registry, test configuration, metrics interfaces, CPU unit tests, P1 execution matrix).
- Explicitly not executed: any model load, any vLLM/Omni server start, any GPU benchmark, any training/continuation/export, any 8025/8030 change, any dual-GPU run.

## 1. Gate conclusion

| Gate | Conclusion | Evidence |
|---|---|---|
| P0 environment | **PASS_WITH_UNVERIFIED** | Two Python environments and CLIs captured; native duplex is source-confirmed but not runtime-tested on this 3090 host. |
| P0 model identity | **PASS_WITH_DISCREPANCY** | BASE/FFT config, tokenizer, index identical; shard SHA256 match the export; 386/399 `llm.*` tensors byte-changed, 13 norm tensors byte-identical; all 1,015 non-LLM tensors identical (1,028 unchanged total including 13 LLM norms); no NaN/Inf. |
| P0 data audit | **PASS_WITH_PARTIALS** | Corrected V3 manifests: 23,848 rows, 9,290 media rows, 0 media failures; 19 BFCL empty-prompt schema errors; 1,775 source image locator failures repaired in derived manifests. |
| P0 loader/registry/config/metrics | **PASS** | `omnieval_v3/core/` + `configs/`; 38 CPU unit tests pass. |
| P0 frozen manifest | **PASS** | `FROZEN_MANIFEST_V3.json` with source/derived hashes and P1 selections. |
| P0 leakage audit | **PASS_WITH_FLAGS** | 291 exact/290 near in admitted pool; actual Step2516 plan contact only in `text_real` diagnostic (241/239); 2 non-diagnostic admitted candidates excluded from P1; 24 holdout rows clean. |
| P1 BASE single-GPU | **READY_FOR_SMOKE_ON_GPU1; NOT_STARTED** | GPU1 has 23,448 MiB (~22.9 GiB) free; port 18025 free; data/code/config frozen; 4096 is provisional until P1.0 smoke. |

**P0 did not start P1.** The next action is a user-approved P1.0 smoke on GPU1.

## 2. Environment summary

| Item | Value |
|---|---|
| Host | WSL2, `HOST`, kernel 6.18.58.1 |
| GPU | 2× RTX 3090 24 GiB, driver 572.83, CUDA runtime 12.8; PCIe SYS, no NVLink |
| GPU0 / GPU1 at capture | 0 MiB / 1,128 MiB used; 0% / 8% util |
| RAM / disk | 94 GiB, 85 GiB available; 488 GiB disk free |
| Standard vLLM | `/workspace/.venv/bin/python`, Python 3.12.14, torch 2.13.0+cu129, vLLM 0.28.0+cu129, transformers 5.16.1 |
| vLLM-Omni | `/workspace/.venv-omni/bin/python`, Python 3.12.14, torch 2.13.0+cu129, vLLM 0.28.0+cu129, vllm-omni 0.28.0, transformers 5.14.1 |
| Ports | 8025/8030/18025/18030: none listening; production services untouched |
| Native duplex | `/v1/duplex`, `/v1/realtime?duplex=1`, `session_mode: duplex` in local 2-GPU config; installed source has MiniCPM-o adapter; **no local runtime session tested** |
| Single-GPU Omni | **BLOCKED**: no reviewed single-GPU stage budget |
| PP=2 | **UNVERIFIED**: no PP hooks found in MiniCPM model source; no local PP run |

Full evidence: `environment_inventory.md`, `capability_matrix.md`, `evidence/`.

## 3. Model identity and tensor audit

| Check | Result |
|---|---|
| BASE / FFT `config.json` SHA256 | identical `b0c03cf9...` |
| BASE / FFT `model.safetensors.index.json` SHA256 | identical `e578de05...` |
| BASE / FFT tokenizer files | identical |
| Tensor count | 1,414 each |
| `llm.*` tensors | 399; **386 changed, 13 byte-identical** |
| `apm.*` / `vpm.*` / `tts.*` / `resampler.*` / `audio_projection_layer.*` | 1,015 tensors; **all byte-identical to BASE** |
| Non-finite values in changed tensors | 0 NaN, 0 Inf |
| FFT shard SHA256 | match `fft_export_report.json` |
| BASE shard SHA256 | match prior P0D evidence |
| Export report | `status=PASS`, `final_step=2516`, `updated_tensors=399`, `updated_elements=8,189,195,264`, `model_load_tested=false`, `quality_evaluated=false`, `production_promoted=false`, `full_corpus_epoch=false` |

Interpretation:

- The export report's `updated_tensors=399` / `updated_elements` counts the **considered LLM tensor set**, not bytewise-different tensors. The actual bytewise-changed set is 386 tensors / 8,189,149,952 elements; 13 normalization tensors (45,312 elements) are exactly unchanged.
- This is a labeling discrepancy, not evidence of a corrupted export. Non-language inheritance is proven at tensor-byte level: all 1,015 non-LLM tensors are identical; 1,028 tensors are unchanged in total, including the 13 LLM norm tensors.
- FFT2516 was **not loaded** in P0. `model_load_tested=false` remains true; P3 must smoke-load it.

QLoRA correction:

- QLORA_V4 = `/workspace/loratrain/runs/personality_qlora_20261123_215800/best_adapter` (persona_identity_v4_sft).
- The earlier P0D entry `...212519` is the v3 data run. Both are historical adapters; neither is a full model, and neither has a current same-protocol score.

Full machine data: `model_inventory.json`, `model_tensor_audit.json`.

## 4. Data audit summary

| Metric | Value |
|---|---:|
| Manifest rows | 23,848 |
| Rows with media | 9,290 |
| Media decoded/probed | 9,390 items |
| Media decode/probe failures (corrected V3) | 0 |
| Schema errors | 19 (BFCL empty prompt) |
| Source `image_real` locator failures | 1,775 / 3,000 |
| Repaired image rows verified by SHA256 | 3,000 / 3,000 |
| ChartQA rows verified by SHA256 | 2,500 / 2,500 |
| P1 selected rows | 12,166 across 11 suites (overlapping subsets where noted) |

Key data readiness:

- Text: ShareGPT, LongBench, IFEval, GSM8K, CEval, CMMLU are READY; LongBench_v2 is data-ready but 0/300 quality rows fit 4096; FollowBench is PARTIAL (judge missing).
- Image: ChartQA 2,500 complete; TextVQA/DocVQA/InfographicVQA/OCRBench/OCRBench_v2 READY after locator repair.
- Audio: AISHELL 200 manifest rows (full test 7,176; P1 target 500 gap 300); FLEURS 100+100; VoiceBench real 400; ESC50 100; MMAU 200.
- Video: AVQA 100+14 probe; Egocentric 19; MVBench 200 of 1,388 matched; StreamingBench 300 of 2,125 QA (75 videos); Video-MME 90 QA (30/900 videos); official assets 7.
- Duplex: FullDuplexBench v1.0+v1.5 890 sessions; V3 and CANDOR BLOCKED.
- Agent: BFCL 481 usable (19 invalid); tau2 200 frozen (50 selected, runtime unverified); LoCoMo 200; LongMemEval 200; TianBao persona heldout 12.
- TianBao-Bench: 66 local cases vs 1,500 target; 1,434 gap; no fabricated cases.

Full report: `DATASET_AUDIT_REPORT.md`, `validated_registry.json`, `manifests/FROZEN_MANIFEST_V3.json`.

## 5. Leakage audit summary

- Admitted pool: 291 exact / 290 near matches; 290/288 are the intentionally diagnostic `text_real` local training rows.
- Non-diagnostic admitted candidates: BFCL `bfcl_live_irrelevance_0056` (generic “capital of France”) and CMMLU `cmmlu_test_jurisprudence_0267` (Jaccard 0.8333). Both were **excluded from P1 main quality**.
- Actual Step2516 plan/selected/parent plan: 241 exact / 239 near, **all in `text_real` diagnostic**; zero in text_quality, text_context, agent_heldout, image, audio, video, duplex.
- 24 explicit holdout rows: 0 plan contact; 0 eval-only self-matches.
- `private_long.exact_eval_overlap=165` was excluded before admission; public candidate license remains unverified.

Full report: `DATA_LEAKAGE_REPORT.md`, `overlap_results.json`, `plan_contact_results.json`.

## 6. CPU metric and engineering tests

`METRICS_UNIT_TEST.log`: **38 tests, OK**.

Coverage:

- TTFT, TPOT (N_out=0/1/2, reverse timestamps), ITL, inter-chunk gap.
- TTFA request, TTFA turn (negative allowed), RTF_gen, RTF_stream.
- Audio metrics: empty, zero samples, mixed generation, non-monotonic order, duration, gaps.
- Error rate / Wilson interval (0/1000 upper ≈0.383%).
- Repetition candidates and n-gram ratios.
- Agent terminal state: success, allowed failure, false completion, unauthorized action, duplicate execution, success without receipt, missing contract.
- Recorder: resume, partial trailing line, config-hash mismatch, atomic run state.
- Manifest: schema, duplicate IDs, missing media, Parquet row/name resolution.
- Model registry: complete/missing shards, expected incomplete export, missing YAML.

Files: `omnieval_v3/core/{metrics,recorder,registry,manifest}.py`, `omnieval_v3/tests/`.

## 7. P1 readiness and executable matrix

### 7.1 Conditions

| Condition | Status |
|---|---|
| GPU1 available for this project | PASS at capture: 23,448 MiB (~22.9 GiB) free, 1,128 MiB used by non-project workload; do not kill it |
| Test port 18025 free | PASS |
| BASE model complete | PASS, 4 shards, 18.67 GiB |
| Tokenizer/chat template | PASS, MiniCPMOTokenizerFast, 151,748 vocab |
| Frozen text/image/audio/video manifests | PASS |
| Corrected image locators | PASS, 3,000/3,000 SHA-verified |
| CPU metrics/tests | PASS, 38/38 |
| GPU1 model load at 4096 | **NOT YET TESTED** |
| Omni native duplex | **BLOCKED** for single-GPU P1 |
| PP=2 | **NOT AUTHORIZED** |

### 7.2 P1.0 smoke (first action, not run)

```bash
cd /workspace/benchmark
MODEL_ID=BASE GPU=1 PORT=18025 CTX=4096 bash omnieval_v3/scripts/start_vllm.sh
# second terminal
curl -s http://127.0.0.1:18025/v1/models
# 5 streaming chat requests; record TTFT/finish_reason/usage; do not start formal matrix yet
```

If 4096 fails to load or OOMs, the correct fallback is 2048 with the failure logged, not silently changing the claim. If 4096 loads but KV headroom is unsafe, record it and use 2048 for P1.1; 4096 remains a capacity probe.

### 7.3 Token matrix

70 cells per context; 56 legal at 4096, 63 at 8192, 70 at ≥16384 (template safety 64). See `P1_EXECUTION_MATRIX.md` and `p1_execution_matrix.json`. `SKIPPED_CAPACITY` is retained.

### 7.4 P1 suite readiness

| Suite | Rows | Status |
|---|---:|---|
| text performance | 500 | READY |
| text quality | 2,840 | READY; 2,346 executable at 4096 |
| real context | 300 | READY (4096-fit subset) |
| image | 3,000 | READY (corrected locators) |
| ChartQA | 2,500 | READY |
| audio input | 1,100 | READY |
| video | 716 | READY; native video decode smoke required first |
| agent | 762 | PARTIAL: BFCL/tau2/LoCoMo/LongMemEval text-side; real tool execution not integrated |
| duplex | 100 | BLOCKED single-GPU; needs Omni |
| text_real diagnostic | 324 | DIAGNOSTIC ONLY |
| holdout | 24 | READY as explicit holdout |

### 7.5 What P1 cannot claim on GPU1 alone

- Native audio output.
- Native full-duplex.
- Omni Thinker/Talker/Code2Wav stage profiling.
- PP=2.
- 32K/40K capacity (separate probes; 4096 initial).

## 8. Failures, skips, and blockers

1. **Native duplex runtime**: installed source and config support it, but no local 3090 session was run. `SOURCE_CONFIRMED_NOT_RUNTIME_TESTED`.
2. **Single-GPU Omni**: no reviewed single-GPU stage budget. `BLOCKED`.
3. **PP=2**: no PP hooks found in the MiniCPM model source; vLLM flag exists but is not proof. `UNVERIFIED`.
4. **Video native decode**: model code has video handling, but the historical vLLM `video_url` response behaved like a single image. P1 must run a real MP4 smoke. `UNVERIFIED`.
5. **Source image locators**: 1,775 rows failed; repaired in derived manifest. Source manifest remains frozen/defective; P1 must use the derived file.
6. **BFCL empty prompts**: 19 rows invalid; P1 selects 300 of 480 usable.
7. **AISHELL P1 budget**: only 200 frozen rows vs 500 target; gap 300 (full test has 7,176; expansion is a P1 data task).
8. **LongBench_v2 at 4096**: 0/100 executable; needs higher context or SKIPPED_CAPACITY.
9. **TianBao-Bench**: 66/1,500; 1,434 gap; no fabrication.
10. **tau2 runtime**: frozen data exists; isolated DB/state-assertion runner not verified.
11. **FullDuplexBench V3 / CANDOR**: network/license blocked.
12. **Charades / OVO**: annotations/missing videos; not media tests.
13. **FFT2516**: export PASS but not loaded; 13 norm tensors byte-identical; `model_load_tested=false` until P3.
14. **Historical QLoRA**: not comparable to new protocol; 0.587 s historical interface mean is not a TTFT result.

## 9. What P0 did not do

- No training, continuation, retraining, export, or checkpoint modification.
- No model load into GPU.
- No vLLM/Omni server start.
- No 8025/8030 modification.
- No dual-GPU/PP=2 run.
- No large download; no CANDOR bypass; no media fabrication.
- No claim that downloaded data is READY without decode/probe.
- No claim that source-level duplex support is a working local duplex result.

## 10. Artifact index

| Artifact | Path |
|---|---|
| Environment inventory | `reports/20261206_p0_v3/environment_inventory.md` |
| Capability matrix | `reports/20261206_p0_v3/capability_matrix.md` |
| Model inventory / tensor audit | `reports/20261206_p0_v3/model_inventory.json`, `model_tensor_audit.json` |
| Dataset audit | `reports/20261206_p0_v3/DATASET_AUDIT_REPORT.md` |
| Validated registry | `reports/20261206_p0_v3/validated_registry.json` |
| Leakage report | `reports/20261206_p0_v3/DATA_LEAKAGE_REPORT.md` |
| Code reuse inventory | `reports/20261206_p0_v3/CODE_REUSE_INVENTORY.md` |
| Frozen manifest | `manifests/FROZEN_MANIFEST_V3.json` |
| P1 manifests | `manifests/p1_*.jsonl` |
| P1 execution matrix | `reports/20261206_p0_v3/P1_EXECUTION_MATRIX.md`, `p1_execution_matrix.json` |
| CPU test log | `reports/20261206_p0_v3/METRICS_UNIT_TEST.log` |
| Raw evidence | `reports/20261206_p0_v3/evidence/` |
| Configs | `configs/models.yaml`, `backends.yaml`, `test_matrix.yaml`, `acceptance.yaml` |

## 11. Decision

**P0 is complete for the read-only audit, frozen data/manifest, model identity, and CPU metric contracts. P1 BASE single-GPU is ready to start with a GPU1 smoke, but it is not started and does not have a verified 4096 load yet.**

Do not start FFT2516, PP=2, Omni multi-stage, or any production promotion until:
1. P1.0 smoke passes on GPU1;
2. P1 BASE is frozen;
3. the user reviews M1 and explicitly selects a candidate for P5.
