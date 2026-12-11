# Final Release Checklist — 2026-12-11

- Branch: `docs/omnieval-v3.4-multimodal`
- Base commit: `aff961c` (V3.4 archive)
- Status: **RELEASE_BLOCKED** for merging V3.3/V3.4 history into `main`.
- No Git write was executed by the assistant.

## Safe to publish as standalone artifacts

| Artifact | Status | Note |
|---|---|---|
| `TianBao-OmniEval-v3.1-P1-Base-20261208.zip` | SAFE | Metadata only; no Q/A fields |
| `TianBao-OmniEval-v3.2-Duplex-20261211.zip` | SAFE | Synthetic cases; metrics only |
| `TianBao-OmniEval-v3.2.1-Duplex-20261211.zip` | SAFE | Synthetic cases; metrics only |
| `TianBao-OmniEval-v3.4-Multimodal-20261211.zip` | SAFE standalone | 31 files; no manifests/raw |
| V3.4 reports, aggregates, charts, code | SAFE | No private corpus or secrets |
| V3.3 aggregate scores CSV, reports, charts | SAFE | Scores only; no raw answers |

## Quarantine / must not publish

| Artifact | Reason |
|---|---|
| `TianBao-OmniEval-v3.3-Regression-20261211.zip` | Contains full `V33_*_MANIFEST.jsonl` |
| `docs/omnieval/v3.3/data/V33_CORE_MANIFEST.jsonl` | Full third-party questions/answers |
| `docs/omnieval/v3.3/data/V33_GENERAL_MANIFEST.jsonl` | Full third-party questions |
| `docs/omnieval/v3.3/data/V33_HOLDOUT_MANIFEST.jsonl` | Private persona prompts/answers |
| V3.4 full local archive | Raw outputs, full manifests, media paths |
| Any merge of V3.3/V3.4 into `main` | Inherits the V3.3 exposure |

## Verified checks

| Check | Result |
|---|---|
| Root CPU unittest | 9/9 OK |
| `claims` | exit 0 |
| `budget` | exit 0 |
| `manifest historical/example_manifest.json` | exit 0 |
| `events examples/interleaved_events.log` | exit 0 |
| README relative links | 55 per language, 0 broken |
| README embedded charts | 28 per language |
| V3.4 SVG XML parse | 15/15 OK |
| V3.4 SVG trailing-space lines | 0 |
| V3.3 historical SVG trailing lines | 7,131 (not rewritten) |
| Release ZIP integrity | 5/5 OK |
| Release SHA256SUMS | 5/5 OK |
| V3.4 full archive | 632,167 B; `ee053d36…59e4`; 56 files |
| V3.4 slim archive | 571,262 B; `c67d7920…2deb`; 31 files |
| Repo V3.4 release ZIP | same SHA as slim |
| README showcase charts | 27 per language; 6 new SVGs are repo-only addenda |
| Published V3.4 archive | unchanged; does not contain the new README charts |
| Secret scan | 0 API keys/tokens/passwords/private keys |
| File-content email/phone scan | 0 matches |

## Required user actions

1. Do **not** merge `docs/omnieval-v3.3-regression` or
   `docs/omnieval-v3.4-multimodal` into `main`.
2. Publish only the standalone V3.4 slim ZIP and the sanitized reports.
3. Decide on the V3.3 replacement ZIP; do not overwrite the published V3.3.
4. Decide on the personal Git author metadata; no history rewrite by assistant.
5. Review third-party dataset licenses before redistributing any full item.
6. Commit the three post-audit files with the commands below.

```bash
cd /home/student_server/llm/TianBao-HeteroTrain
git status
git add README.md README.zh-CN.md \
  docs/omnieval/v3.4/README.md \
  docs/omnieval/v3.4/code/readme_charts.py \
  docs/omnieval/v3.4/reports/PUBLIC_RELEASE_SECURITY_AUDIT.md \
  docs/omnieval/v3.4/reports/PROJECT_ACHIEVEMENTS_20261211.md \
  docs/omnieval/v3.4/reports/FINAL_RELEASE_CHECKLIST_20261211.md \
  docs/omnieval/v3.4/reports/charts/overall_architecture.svg \
  docs/omnieval/v3.4/reports/charts/training_architecture.svg \
  docs/omnieval/v3.4/reports/charts/parallel_eval_architecture.svg \
  docs/omnieval/v3.4/reports/charts/training_abba.svg \
  docs/omnieval/v3.4/reports/charts/training_optimization.svg \
  docs/omnieval/v3.4/reports/charts/training_memory.svg
git diff --cached --check
git commit -m "docs(eval): add public security audit and final achievements"
git push origin docs/omnieval-v3.4-multimodal
```

## Unresolved

- Real playback, official FullDuplexBench, full Agent execution, Step2516 native
  duplex, OCRBench/TextVQA/MVBench, M1 single-GPU acceptance.
- Step2516 recovery SFT and checkpoint gates.
- V3.3 public package remediation and license review.
