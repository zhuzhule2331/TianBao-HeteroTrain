# Data Leakage Summary — OmniEval V3

This summary separates two questions that are often conflated:

1. **Admitted-pool overlap** — risk screen over the 20,201-row training admission pool.
2. **Actual Step2516 plan contact** — stronger evidence that a benchmark prompt appeared in the current/parent training plan.

## Method

- NFKC exact hash on normalized text.
- 5-gram token shingles with 32 MinHash permutations, 4×8 bands, Jaccard ≥ 0.8.
- Head and tail shingles for long contexts; 2,000-token shingling cap.
- Images/audio/video are checked separately by SHA/decode/probe, not by text overlap.

## Admitted-pool result

| Metric | Value |
|---|---:|
| Unique training documents indexed | 19,447 |
| Benchmark prompts indexed | 22,394 |
| Exact normalized matches | 291 |
| Near-duplicate matches | 290 |
| Explicit heldout self-matches | 0 |

Matches by manifest:

| Manifest | Exact | Near | Interpretation |
|---|---:|---:|---|
| `text_real.jsonl` | 290 | 288 | Local persona/mock training diagnostic rows; expected self-overlap |
| `agent_heldout.jsonl` | 1 | 1 | BFCL generic "capital of France" |
| `text_quality.jsonl` | 0 | 1 | CMMLU jurisprudence, Jaccard 0.8333 |
| `text_context.jsonl` | 0 | 0 | No LongBench/LongBench_v2 match |
| Image/audio/video/duplex | 0 | 0 | No text-prompt match |

The two non-diagnostic candidates were excluded from P1 main quality: `bfcl_live_irrelevance_0056` and `cmmlu_test_jurisprudence_0267`.

## Actual Step2516 plan contact

| Metric | Value |
|---|---:|
| Exact matches | 241 |
| Near-duplicate matches | 239 |
| Exact/near by manifest | `text_real.jsonl` only |
| Formal quality/context/agent/image/audio/video/duplex | **0** |
| 24 explicit holdout rows | 0 plan contact |

The current plan, selected rows, and recorded parent plan all point to the same conclusion: the only actual-plan overlap is the intentionally diagnostic local `text_real` set.

## Interpretation limits

- Near-duplicate detection is candidate flagging, not semantic proof.
- The audit does not reconstruct every historical training run.
- Public candidates are marked `license_verified=false` / `original_train_allowed=false`; this is a publication/licensing risk, not benchmark leakage.
- `private_long.exact_eval_overlap=165` was excluded before admission.
- `training_overlap=unknown` remains unknown for standard benchmarks.

## Conclusion

No proven actual Step2516 plan overlap with formal quality, context, image, audio, video, duplex, or agent benchmarks. The only actual-plan overlap is the diagnostic `text_real` set. The 24 explicit holdout rows are clean.
