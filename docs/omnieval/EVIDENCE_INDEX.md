# Evidence Index — P1 Formal Run

Run: `20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096`

## Formal run root

`results/20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096/` (full local package only)

| Artifact | Path | What it proves |
|---|---|---|
| Server launch environment | `launch_env.txt` | GPU/port/context/eager/prefix-cache settings |
| Server log | `server.log`, `server_launcher.log`, `server_final_tail.log` | model load, KV cache, request lifecycle, shutdown |
| Run config | `run_config.json` | model ID, GPU, port, dtype, context, utilization, KV/capacity |
| GPU before/after | `gpu_before_concurrency.csv`, `gpu_after_concurrency.csv`, `gpu_final.csv`, `gpu_before_stop.csv`, `gpu_after_stop.csv` | memory and utilization snapshots |
| Process snapshots | `processes_before_stop.txt`, `processes_after_stop.txt` | server/engine PIDs and clean stop |
| Progress | `progress.log` | suite start/end and return codes |
| Formal report | `P1_FORMAL_REPORT.md`, `P1_FORMAL_SUMMARY.json` | aggregate results |
| Runbook | `reports/20261208_p1_formal/RUNBOOK.md` | exact reproduction commands |

## Suite evidence

| Suite | Key files |
|---|---|
| P1.0 smoke | `p1_smoke/summary.json`, `raw_requests.jsonl`, `P1_SMOKE.md`, `server_models.json`, `health.json` |
| P1.1 token matrix | `p1_token_matrix/token_matrix_summary.json`, `token_matrix_rows.jsonl`, `cell_in*_out*.json`, `cell_in*_out*.log`, `P1_TOKEN_MATRIX.md` |
| P1.2 text quality | `p1_text_quality/summary.json`, `summary_rescored.json`, `raw_outputs.jsonl`, `raw_outputs_rescored.jsonl`, `P1_TEXT_QUALITY.md` |
| P1.3 real context | `p1_real_context/summary.json`, `raw_outputs.jsonl`, `P1_REAL_CONTEXT.md` |
| P1.4 image | `p1_image/summary.json`, `summary_rescored.json`, `raw_outputs.jsonl`, `raw_outputs_rescored.jsonl`, `P1_IMAGE.md` |
| P1.4 ChartQA | `p1_image_chartqa/summary.json`, `summary_rescored.json`, `raw_outputs.jsonl`, `raw_outputs_rescored.jsonl`, `P1_CHARTQA.md` |
| P1.5 video | `p1_video/summary.json`, `raw_outputs.jsonl`, `P1_VIDEO.md` |
| P1.6 audio | `p1_audio/summary.json`, `raw_outputs.jsonl`, `P1_AUDIO.md` |
| P1.8 agent | `p1_agent/summary.json`, `raw_outputs.jsonl`, `P1_AGENT.md` |
| P1.9 stability | `p1_stability/stability_summary.json`, `stability_requests.jsonl`, `gpu_samples.jsonl` |

## P0 evidence

`reports/20261206_p0_v3/` contains the environment inventory, capability matrix, model inventory/tensor audit, dataset audit, validated registry, leakage report, code-reuse inventory, P1 execution matrix, and 38-test CPU log. The full local package also contains `overlap_hits.jsonl`, `overlap_flags.jsonl`, `plan_contact_flags.jsonl`, and `evidence/`.

## Data-integrity evidence

- `manifests/image_real_v3.jsonl`, `manifests/chartqa_test_v3.jsonl` — repaired image locators, SHA-verified.
- `manifests/p1_audio_aligned.jsonl` — repaired VoiceBench/sd-qa locators (168/200) and source references.
- `reports/20261206_p0_v3/AUDIO_ALIGNMENT.md` / `.json`.
- `reports/20261206_p0_v3/VIDEO_ALIGNMENT.json`.

## Public slim package

The slim package includes the aggregate summaries, the derived v3.1 report, P1 source code, selected P0 reports, CSVs, and charts. It intentionally excludes raw request JSONL, full manifests, media, server logs, and private model outputs.
