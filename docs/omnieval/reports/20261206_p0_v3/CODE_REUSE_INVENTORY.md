# Existing Code / Benchmark / Agent Reuse Inventory

- Generated: 2026-12-06
- Purpose: record what P0 actually reused, what it only referenced, and what it deliberately did not duplicate.

## 1. Reused directly (read-only)

| Asset | Path | Use in V3 |
|---|---|---|
| Frozen P0C manifests | `datasets/manifests/v20261205_p0b/*.jsonl` | source data for V3 validation, P1 selection, overlap audit |
| Prior P0B audit | `datasets/audit/20261205_p0b/` | dataset inventory/statistics, license/authenticity notes, prior leakage baseline |
| Existing locator grammar | `preparation/dataset_loader.py` | `parquet:`/`tar:`/`file:` contract; V3 adds cached resolution for scale |
| Download registry/logs | `datasets/DATASET_REGISTRY.json`, `datasets/logs/20261204_203001/` | provenance and download status; not treated as READY proof |
| Model export/closeout evidence | `loratrain/runs/master_adamw/.../state.json`, `training_report.json`, `fft_export_report.json`, ckpt manifest | model identity, 399-tensor/8.19B-element claim, shard hashes |
| QLoRA V4/V3 metrics | `runs/personality_qlora_20261123_215800`, `...212519` | historical motivation only; V4 path corrected |
| TianBao memory implementation/tests | `Qtt/tianbao/core/memory`, `tests/test_memory_*` | prior 54-test evidence; not integrated with the chat server |
| TianBao StateStore/action executor | `Qtt/tianbao/core/state_store.py`, `action_executor.py` | future isolated Agent fixture; no model tool bridge exists |
| FullDuplexBench evaluator code | `datasets/duplex/FullDuplexBench_code/` | official session evaluator reference; V3 data blocked |
| tau2-bench code/data | `datasets/agent/tau2_bench/` | state-assertion reference; runtime not verified in P0 |
| vLLM `bench serve` | `.venv/bin/vllm bench serve` | official performance cross-check; flags verified |
| vLLM-Omni duplex evaluator source | `vllm_omni/entrypoints/cli/benchmark/omni_duplex_eval.py` | reference implementation; local `vllm-omni bench` does not expose the subcommand |
| MiniCPM smoke ideas | `MiniCPM/minicpm_tests/test_all.py` | P1.0 text/image/audio/video smoke patterns; not a benchmark result |

## 2. Referenced, not treated as current results

| Asset | Why not used as result |
|---|---|
| `MiniCPM_BENCHMARK_PLAN_V2.md` | historical plan; V3 supersedes execution order |
| `bench/exp02_*`, `exp03_*`, `exp04_*` | earlier vLLM performance experiments; different model/config/time |
| `vlm_teaching_lab/perf_lab` ChartQA audit | Qwen3-VL-8B, not MiniCPM; only evaluator/data-prep ideas reusable |
| Historical QLoRA 0.587 s interface mean | not a current TTFT measurement |
| Historical 189-question DP 1.9× | DP evaluation, not PP; not a V3 baseline |
| Prior P0D `...212519` QLoRA entry | wrong run for V4; corrected to `...215800` |

## 3. Deliberately not duplicated

- No new ChartQA/TextVQA/DocVQA/OCR scorer: use official scripts/rules where available.
- No new data download: reuse 47.8+ GiB; only targeted AVQA remediation already existed.
- No new training/eval framework: V3 adds only the missing contracts (`core/metrics.py`, `core/recorder.py`, `core/registry.py`, cached `core/manifest.py`) and P1 selection.
- No second vLLM benchmark client for official throughput: V3 uses `vllm bench serve` for cross-check; the self-built runner is for per-event case evaluation and model comparison.
- No synthetic duplex substitute: native duplex remains blocked until a real Omni session is measured.

## 4. Why the new P0 code is justified

| New file | Justification |
|---|---|
| `core/manifest.py` | existing loader reopens Parquet row groups per row; V3 audit needs cached row-group offsets and one-pass tar handling |
| `core/metrics.py` | TTFT/TPOT/TTFA/RTF/gap/Wilson/agent-terminal contracts must be CPU-testable before GPU work |
| `core/recorder.py` | atomic JSONL, resume, crash-tail handling, config-hash keying |
| `core/registry.py` | read-only model identity/shards/adapter validation |
| `preparation/validate_manifests.py` | full media decode/probe audit with per-sample failures |
| `preparation/repair_image_locators.py` | fixes a real P0C locator defect in a derived manifest without touching source |
| `preparation/compute_token_lengths.py` | actual tokenizer/chat-template length buckets for P1 capacity |
| `preparation/build_p1_manifests.py` | deterministic, traceable P1 selection with overlap exclusions |
| `preparation/overlap_audit.py`, `plan_contact_audit.py` | separates admitted-pool risk from actual plan contact |
| `preparation/model_audit.py` | tensor-byte inheritance/NaN/Inf/shard verification |

## 5. Agent implementation reality

- The model chat template supports `<tools>/<tool_call>`, but the standard vLLM server has no tool parser configured.
- `Qtt/tianbao/backend/llm_client.py` is a text chat client; `app_web.py` does not import `core/memory` and has no tool bridge.
- The memory subsystem is real and tested, but standalone; it is not evidence of model-level memory capability.
- Therefore P1.8 can run BFCL-style model-output checks and no-tool/clarification checks, but **real tool execution / terminal-state reliability is not a P1 model claim** until an isolated executor fixture is integrated.
