# Data Leakage Report — OmniEval V3 P0

- Generated: 2026-12-06
- Scope: training-vs-evaluation text overlap for the frozen evaluation manifests.
- Sources: `overlap_results.json` (admitted pool) and `plan_contact_results.json` (actual Step2516 plan/selected rows).
- Methods: NFKC normalized exact hash; 5-gram token shingles; deterministic MinHash (32 permutations, 4×8 bands); Jaccard ≥ 0.8; head and tail shingles for long contexts.
- Limitations: near-duplicate detection is candidate flagging, not a semantic proof. Text is capped at 2,000 tokens for shingling. Images/audio/video are checked by SHA/ffprobe separately, not by text overlap.

## 1. Two different questions

1. **Admitted-pool overlap**: does the 20,201-row admission pool contain evaluation text? This is a risk screen.
2. **Actual plan contact**: does the current/parent training plan or the 2,000 selected rows contain it? This is the stronger evidence of training exposure.

The admitted pool is not the same as the consumed training samples. Reporting only the first would overstate exposure; reporting only the second would hide candidates that could be selected later.

## 2. Admitted-pool result

| Metric | Value |
|---|---:|
| Unique training documents indexed | 19,447 |
| Benchmark prompts indexed | 22,394 |
| Exact normalized matches | 291 |
| Near-duplicate matches (Jaccard ≥ 0.8) | 290 |
| Explicit held-out self-matches | 0 |

Source breakdown of the unique training documents:

```json
{"private_current": 12326, "private_long": 94, "public_candidate": 6737,
 "persona_identity_v4_sft": 244, "agent_mock_preview": 46}
```

Matches by manifest:

| Manifest | Exact | Near | Interpretation |
|---|---:|---:|---|
| `text_real.jsonl` | 290 | 288 | Local persona/mock training diagnostic rows; expected self-overlap |
| `agent_heldout.jsonl` | 1 | 1 | BFCL `live_irrelevance` “What is the capital of France?” |
| `text_quality.jsonl` | 0 | 1 | CMMLU jurisprudence question, Jaccard 0.8333 |
| `text_context.jsonl` | 0 | 0 | No LongBench/LongBench_v2 match in the admitted pool |
| Image/audio/video/duplex | 0 | 0 | No text-prompt match found |

The two non-diagnostic candidates are retained in `overlap_hits.jsonl` and are **excluded from P1 main quality**:

- `bfcl_live_irrelevance_0056` (exact/near, generic phrase)
- `cmmlu_test_jurisprudence_0267` (near 0.8333)

The exclusion is recorded in `p1_selection_summary.json` under `excluded_overlap_candidates`.

## 3. Actual Step2516 plan contact

Plan sources:

| Source | Rows | Unique after dedup |
|---|---:|---:|
| Current `training/plan.json` | 3,584 | 2,056 unique documents across all sources |
| `training/selected_rows.jsonl` | 2,000 | 1,991 duplicate texts of the plan; 9 additional |
| Parent `night_long_sft_vowd8ooa/plan.json` | 1,584 | 1,499 duplicate texts |

Result against 22,394 benchmark prompts:

| Metric | Value |
|---|---:|
| Exact matches | 241 |
| Near-duplicate matches | 239 |
| Exact matches by manifest | `text_real.jsonl`: 241 |
| Near matches by manifest | `text_real.jsonl`: 239 |

**No exact or near match was found in `text_quality`, `text_context`, `agent_heldout`, `image_real`, `audio_real`, `video_real`, or `duplex_sessions` against the actual plan.** The only actual-plan overlap is the local `text_real` diagnostic set, which is explicitly `training_overlap=true` and is never used as a quality benchmark.

Specifically:

- The BFCL “capital of France” and CMMLU jurisprudence admitted-pool candidates are **not** in the current plan, selected rows, or parent plan.
- The 24 explicit holdout rows (`p1_holdout.jsonl`) have **0** plan contact.
- The 12 `TianBao-Persona-Heldout` rows and 12 `text_real` heldout rows are clean with respect to the actual plan.

## 4. Documented exclusions and known provenance limits

- `admission.json` records `private_long.exact_eval_overlap=165`; those rows were excluded from the admitted pool before training, not counted as admitted.
- `future_protocol_excluded=5,684`; these were reserved/excluded by the training protocol.
- Public candidates are marked `license_verified=false` and `original_train_allowed=false`. This is a **publication/licensing risk**, distinct from benchmark leakage. Local research use must not be represented as clearance to publish weights or data.
- `training_overlap=unknown` remains unknown for standard benchmarks. This audit is positive-evidence detection, not a proof of no overlap.
- The plan audit covers the current recovery plan, its selected rows, and the recorded parent plan. It does not reconstruct every historical training run; earlier checkpoints may have seen other public text.

## 5. Conclusion

For the frozen evaluation prompts:

- **No proven Step2516 actual-plan overlap** with formal quality, context, image, audio, video, duplex, or agent benchmarks.
- **Two admitted-pool candidates** (one BFCL generic phrase, one CMMLU near-duplicate) are excluded from P1 main quality as a precaution; they were not selected into the actual plan.
- **The only actual-plan overlap is the intentionally diagnostic `text_real` set**, which must stay diagnostic.
- The 24 explicit holdout rows are clean in both the admitted pool and the actual plan.

## 6. Artifacts

- `overlap_results.json`, `overlap_hits.jsonl`, `overlap_flags.jsonl`
- `plan_contact_results.json`, `plan_contact_flags.jsonl`
- `p1_selection_summary.json` (`excluded_overlap_candidates`)
- `datasets/audit/20261205_p0b/DATA_LEAKAGE_REPORT.md` (prior P0B baseline; this report supersedes its training index for V3 purposes)
