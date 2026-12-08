# P0 Summary — Assets, Audit, and Frozen Inputs

P0 was a read-only audit: no model load, no GPU benchmark, no training, no production-port change. Full reports are in `reports/20261206_p0_v3/`.

## Gate conclusions

| Gate | Conclusion |
|---|---|
| Environment | PASS_WITH_UNVERIFIED — two isolated Python environments captured; Omni duplex source-confirmed, not runtime-tested |
| Model identity | PASS_WITH_DISCREPANCY — BASE/FFT config/tokenizer/index identical; shard hashes match; tensor-byte differences quantified |
| Data audit | PASS_WITH_PARTIALS — 23,848 rows, 9,290 media rows, 0 media failures, 19 BFCL empty-prompt schema errors |
| Loader/registry/config/metrics | PASS — 38/38 CPU tests |
| Frozen manifest | PASS — hashes and P1 selections recorded |
| Leakage audit | PASS_WITH_FLAGS — admitted-pool and actual-plan contact separated |
| P1 readiness | READY_FOR_SMOKE at P0 close; formal P1 later completed |

## Environment

| Item | Value |
|---|---|
| GPU | 2 × RTX 3090 24 GiB; PCIe SYS, no NVLink |
| Standard vLLM | Python 3.12.14, torch 2.13.0+cu129, vLLM 0.28.0+cu129, transformers 5.16.1 |
| vLLM-Omni | Python 3.12.14, vllm-omni 0.28.0, transformers 5.14.1 |
| Native duplex | Source-confirmed in vLLM-Omni; **not runtime-tested** on this 3090 host; standard vLLM has no duplex route |
| Single-GPU Omni | BLOCKED — reviewed deploy config requires two GPUs |
| PP=2 | UNVERIFIED — model source has no PP hooks; no local PP run |

## Model identity and tensor audit

| Check | Result |
|---|---|
| BASE / FFT tensors | 1,414 each |
| `llm.*` tensors | 399; **386 byte-changed**, 13 byte-identical |
| 13 LLM norm tensors | 45,312 elements, exactly unchanged |
| Non-LLM tensors | 1,015; all byte-identical |
| NaN / Inf in changed tensors | 0 / 0 |
| FFT shard SHA256 | match export report |
| Export report | `status=PASS`, `final_step=2516`, `updated_tensors=399`, `updated_elements=8,189,195,264`, `model_load_tested=false`, `quality_evaluated=false`, `production_promoted=false` |

The export's `updated_tensors=399` is a considered-set count; the bytewise-changed count is 386. This is a labeling discrepancy, not a corrupted export. Byte change does not mean every element changed.

## Data audit

| Metric | Value |
|---|---:|
| Manifest rows | 23,848 |
| Media rows | 9,290 |
| Decoded/probed media items | 9,390 |
| Media failures after correction | 0 |
| Schema errors | 19 (BFCL empty prompt) |
| Source image locator failures repaired | 1,775 / 3,000 |
| Image rows SHA-verified | 3,000 / 3,000 |
| ChartQA rows SHA-verified | 2,500 / 2,500 |
| Later audio locator repair | 168 / 200 VoiceBench sd-qa |

P1 selected 12,166 rows across 11 suites (overlapping subsets where noted). Missing media was never treated as READY.

## Leakage audit

- Admitted pool: 291 exact / 290 near matches; 290/288 are the intentionally diagnostic `text_real` local training rows.
- Two non-diagnostic admitted candidates were excluded from P1: BFCL `live_irrelevance_0056` and CMMLU `jurisprudence_0267`.
- Actual Step2516 plan/selected/parent plan: 241 exact / 239 near, **all in `text_real` diagnostic**; zero in formal quality/context/agent/image/audio/video/duplex manifests.
- 24 explicit holdout rows: 0 plan contact.
- `training_overlap=unknown` remains unknown for standard benchmarks; this is positive-evidence detection, not proof of no overlap.

## CPU tests

38/38 tests passed: TTFT, TPOT edge cases, ITL, inter-chunk gap, TTFA, RTF, audio duration/gaps, Wilson interval, repetition, agent terminal state, recorder resume/partial line/config hash, manifest locators, registry shard validation.

## P0 blockers carried forward

1. Native duplex runtime not tested.
2. No single-GPU Omni stage budget.
3. PP=2 unverified.
4. Video native decode was unverified at P0; P1 later ran real video bytes.
5. Source image locators defective; derived V3 manifests used.
6. 19 BFCL empty prompts.
7. AISHELL 200-row frozen subset vs 500 target.
8. LongBench_v2 0/300 at 4096.
9. TianBao-Bench 66/1,500.
10. tau2 runtime unverified.
11. FullDuplexBench V3 / CANDOR blocked.
12. FFT2516 not loaded; P3 required.
