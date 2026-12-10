# Dataset Audit Report — OmniEval V3 P0

- Generated: 2026-12-06
- Scope: read-only audit of the frozen `v20261205_p0b` manifests and the local 47.8+ GiB data tree.
- Source audit: `datasets/audit/20261205_p0b/` (P0B). This report adds a fresh V3 media validation and a derived locator repair.
- Raw manifests: `/workspace/benchmark/datasets/manifests/v20261205_p0b/`
- V3 derived manifests: `/workspace/benchmark/omnieval_v3/manifests/`

## 1. What “downloaded” means here

The original download report records 40 tasks: 32 SUCCESS, 7 MANUAL_REQUIRED, 1 SKIPPED_OR_FAILED; 47.803 GiB; 477 new files. P0B then scanned 625 original files / 47.972 GiB, added AVQA remediation (~0.170 GiB), and safely extracted 26 archives (~25 GiB). A successful download is **not** a READY sample. This P0 re-checks manifest resolution and media decoding/probing.

## 2. Fresh V3 validation

Method:

1. Load every frozen manifest and check required fields, duplicate `sample_id`s, non-empty prompts (or media), and modality shapes.
2. Resolve every `media_paths` / `media_locator` reference.
3. Decode images with PIL; decode audio with soundfile; probe video/audio containers with ffprobe.
4. Record every failure with manifest, sample_id, dataset, stage, and error. Do not convert failures into READY.

Results:

| Metric | Value |
|---|---:|
| Manifest rows scanned | 23,848 |
| Rows with media | 9,290 |
| Media decoded/probed | 9,390 (9,290 rows; some rows have two media items) |
| Media reference/decode failures | 0 in the corrected V3 manifests |
| Schema errors | 19 (BFCL `chatable` rows with empty prompt and no media) |
| Source-manifest image failures (before repair) | 1,775 reference failures in `image_real.jsonl` |
| Corrected image rows verified by image SHA256 | 3,000 / 3,000 |
| ChartQA rows verified by image SHA256 | 2,500 / 2,500 |

### 2.1 Important defect found: image Parquet locators

The frozen P0C `image_real.jsonl` wrote a dataset-global row index into a per-file `#row=` locator. For multi-shard datasets this points past the end of the named shard. Fresh validation found:

| Dataset | Rows in manifest | Reference failures in source manifest |
|---|---:|---:|
| TextVQA | 500 | 430 |
| DocVQA | 500 | 454 |
| InfographicVQA | 500 | 436 |
| OCRBench | 1,000 | 0 |
| OCRBench_v2 | 500 | 455 |
| **Total** | **3,000** | **1,775** |

Repair (derived, original untouched):

- `preparation/repair_image_locators.py` maps the global index to the correct `(file, local_row)` using the same sorted-file enumeration and verifies the decoded image SHA256 against the manifest's recorded `image_sha256`.
- All 3,000 `image_real` rows and all 2,500 ChartQA rows verified. The corrected files are:
  - `omnieval_v3/manifests/image_real_v3.jsonl`
  - `omnieval_v3/manifests/chartqa_test_v3.jsonl`
- Per-dataset repair reports: `omnieval_v3/manifests/locator_repairs/image_repair_*.json`.
- The frozen source remains unchanged; P1/P3 must use the derived corrected manifests (the P1 builder's `--override-manifest` does this).
- Logging limitation: the individual source-defect failure JSONL was truncated when the corrected validation rerun opened the same output path. The source-defect summary (`manifest_validation_source_defect.json`), per-dataset counts, and repair reports are preserved. No source data was modified or lost.

### 2.2 Schema defect found: empty BFCL prompts

19 `BFCL` `chatable` rows in `agent_heldout.jsonl` have `messages=[]`, no question, and no media. They are not executable. The V3 validator marks them `empty prompt and no media`; P1 selects from the remaining 481 BFCL rows (target 300). The source manifest is not rewritten.

## 3. Frozen manifest counts

| Manifest | Rows | Primary role | V3 notes |
|---|---:|---|---|
| `text_performance.jsonl` | 1,000 | performance | 996 usable; 4 ShareGPT rows have empty prompts |
| `text_quality.jsonl` | 3,201 | quality | LongBench 500, LongBench_v2 300, IFEval 541, FollowBench 360, GSM8K 500, CEval 500, CMMLU 500 |
| `text_context.jsonl` | 8,921 | performance/context | LongBench 8,418 + LongBench_v2 503; many exceed 4096 |
| `text_real.jsonl` | 324 | training diagnostic / heldout | 312 training-overlap=true; 12 heldout |
| `chartqa_test.jsonl` | 2,500 | quality | complete official test; 1,250 Human + 1,250 Augmented; locators verified |
| `image_real.jsonl` | 3,000 | quality | TextVQA/DocVQA/Infographic/OCRBench/OCRBench_v2; locators repaired |
| `audio_real.jsonl` | 1,100 | quality | AISHELL/FLEURS/VoiceBench real subset/ESC50/MMAU |
| `video_real.jsonl` | 1,786 | quality | AVQA/Egocentric/MVBench/StreamingBench/Video-MME/official |
| `duplex_sessions.jsonl` | 890 | duplex | Full-Duplex-Bench v1.0 + v1.5 |
| `agent_heldout.jsonl` | 1,112 | quality/heldout | BFCL 500 (19 invalid), tau2 200, LoCoMo 200, LongMemEval 200, persona heldout 12 |
| `avqa_modality_probe.jsonl` | 14 | modality smoke | Sound/View probe; not a statistical ablation |

## 4. Per-dataset readiness and usable volume

### Text

| Dataset | Available raw | Frozen manifest | V3 status | Note |
|---|---:|---:|---|---|
| ShareGPT | 94,145 conversations | 1,000 | READY (996 usable) | performance load; not a quality benchmark |
| LongBench | 8,418 | 500 quality + 8,418 context | READY | 106/500 quality rows fit 4096 with 128 new tokens; long rows are capacity probes |
| LongBench_v2 | 503 | 300 quality + 503 context | READY_WITH_CAPACITY_GAP | 0/300 quality rows fit 4096; must use higher context or SKIPPED_CAPACITY |
| IFEval | 541 | 541 | READY | all fit 4096 |
| FollowBench | 1,852 | 360 (P1 200) | PARTIAL_READY | official multi-level judge not integrated |
| GSM8K | 1,319 | 500 | READY | math is a high-risk regression area |
| CEval | 12,342 | 500 | READY | official test split |
| CMMLU | 11,582 | 500 | READY | official test split |
| Local persona/mock | 324 | 324 | DIAGNOSTIC | 312 training-overlap=true; only 12 heldout |

### Image

| Dataset | Available | Manifest | Status |
|---|---:|---:|---|
| ChartQA | 2,500 | 2,500 | READY; 1,509 unique images; locators verified |
| TextVQA | 10,734 | 500 | READY after locator repair |
| DocVQA | 10,537 | 500 | READY after locator repair |
| InfographicVQA | 6,089 | 500 | READY after locator repair |
| OCRBench | 1,000 | 1,000 | READY |
| OCRBench_v2 | 10,000 | 500 | READY after locator repair |

### Audio

| Dataset | Available | Manifest | Status |
|---|---:|---:|---|
| AISHELL-1 test | 7,176 | 200 | READY; P1 target 500 has a 300-row gap in the frozen manifest |
| FLEURS zh | 945 | 100 | READY; real human |
| FLEURS en | 647 | 100 | READY; real human |
| VoiceBench real subsets | 7,083 (sd-qa+wildvoice) | 400 | READY; synthetic TTS subsets excluded from `audio_real` |
| ESC-50 | 2,000 | 100 | READY; real environmental sounds |
| MMAU test-mini | 1,000 | 200 | READY; real_or_unknown provenance |

### Video

| Dataset | Available | Manifest | Status |
|---|---:|---:|---|
| AVQA | 100 core + 14 probe | 100 + 14 | READY; all core 100 are `Both` modality, so V/A ablation is probe-only |
| Egocentric | 19 videos | 19 | READY; lowercase directory is byte-identical duplicate |
| MVBench | 1,388 matched QA (6/20 tasks complete + 2 partial) | 200 | PARTIAL_READY; 14 task packs missing |
| StreamingBench | 75 videos / 2,125 QA | 300 QA | PARTIAL_READY; 25 Proactive + 50 RT videos; remaining videos absent |
| Video-MME | 30 videos / 90 QA (chunk 01) | 90 | PARTIAL_READY; only 30/900 videos |
| MiniCPM official assets | 7 valid | 7 | READY for smoke; real/synthetic demo provenance |

### Duplex, Agent, Memory

| Dataset | Available | Manifest | Status |
|---|---:|---:|---|
| Full-Duplex-Bench v1.0+v1.5 | 890 sessions | 890 (P1 100) | READY for data; native duplex runtime untested on this host |
| Full-Duplex-Bench V3 | 0 | 0 | BLOCKED (Google Drive unreachable) |
| CANDOR | 0 | 0 | BLOCKED (license) |
| BFCL | 5,251 | 500 (481 usable) | READY for AST/no-tool; 19 empty prompt rows invalid |
| tau2-bench | 2,556 | 200 | READY data; isolated runtime/state assertion unverified |
| LoCoMo | 1,986 | 200 | READY data; LLM-judge evaluator |
| LongMemEval | 500×3 variants | 200 | READY data; oracle-context vs system-memory must be separated |
| TianBao-Bench | 66 local (12 heldout + 54 mock) | 66 | BLOCKED vs 1,500 target; no fabricated cases |

## 5. P1 selection (seed 42)

Built by `preparation/build_p1_manifests.py` from the frozen manifests, with corrected image locators:

| Suite | Rows | Executable at 4096 |
|---|---:|---:|
| `p1_text_performance` | 500 | 500 |
| `p1_text_quality` | 2,840 | 2,346 |
| `p1_real_context` | 300 | 300 (selected from fit-4096 rows) |
| `p1_image` | 3,000 | media-dependent |
| `p1_image_chartqa` | 2,500 | media-dependent |
| `p1_audio` | 1,100 | media-dependent |
| `p1_video` | 716 | media-dependent |
| `p1_duplex` | 100 | BLOCKED on single-GPU standard vLLM |
| `p1_agent` | 762 | 762 text-side; real tool execution partial |
| `p1_text_real_diagnostic` | 324 | 324 diagnostic only |
| `p1_holdout` | 24 | explicit `training_overlap=false` only |

At 4096, LongBench has only 106/500 executable quality rows and LongBench_v2 has 0/100. P1 must record those as `SKIPPED_CAPACITY`, not failures, or run them at a higher context after a capacity probe.

## 6. Gaps, licenses, and authenticity

- **Licenses**: eval data licenses are recorded per manifest, but not independently re-verified in this P0. Training admission marked public data `license_verified=false` and `original_train_allowed=false`; this remains a publication risk, separate from local research use.
- **VoiceBench**: synthetic TTS subsets and real/unknown subsets must stay separate. Only `sd-qa` and `wildvoice` enter the real audio manifest.
- **Full-Duplex-Bench**: v1.0 real/synthetic and v1.5 simulated overlap must stay separate. V3 and CANDOR are absent; no substitution.
- **AVQA**: core 100 are all `Both`; the 14 Sound/View probe is smoke-only.
- **Egocentric**: duplicate directory verified byte-identical; only one copy in the manifest.
- **Charades/OVO**: annotations only / missing videos; not counted as media tests.
- **TianBao-Bench**: 66 local cases vs 1,500 target; 1,434 gap. No cases were invented.
- **Training overlap**: see `DATA_LEAKAGE_REPORT.md` separately. `training_overlap=unknown` is not a no-leakage claim.

## 7. Reproduction

```bash
cd /workspace/benchmark
/workspace/.venv/bin/python -I omnieval_v3/preparation/validate_manifests.py \
  --manifest-dir omnieval_v3/manifests/v3_validation_source --data-root datasets \
  --out-dir omnieval_v3/reports/20261206_p0_v3 \
  --decode-images --decode-audio --ffprobe-videos
```

Derived manifests and hashes are recorded in `omnieval_v3/manifests/FROZEN_MANIFEST_V3.json` and `p1_selection_summary.json`.
