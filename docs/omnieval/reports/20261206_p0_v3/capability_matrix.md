# Capability Matrix — OmniEval V3 P0

- Generated: 2026-12-06
- Status vocabulary: `SUPPORTED` (local evidence), `SOURCE_CONFIRMED_NOT_RUNTIME_TESTED`, `UNVERIFIED`, `TEMPLATE_ONLY`, `BLOCKED`, `NOT_RUNNING`, `NOT_AUTHORIZED`.
- P0 did not load a model or start a server. “Historical” means an earlier local log exists; it is not a P0 remeasurement.

| Capability | Status | Evidence | P1 impact |
|---|---|---|---|
| Standard vLLM text generation | SUPPORTED_HISTORICAL | 2026-11-27 vLLM log: 17.14 GiB model load, `/v1/chat/completions` on 8025 | P1.0 smoke will re-execute on GPU1/18025 |
| Standard vLLM streaming text | SUPPORTED_HISTORICAL | `minicpm_tests/test_all.py` streaming test; vLLM SSE route | P1 measures first visible content chunk; not token-level ITL |
| Image input | SUPPORTED_HISTORICAL | `20261114_164256` image_objects/image_ocr/two_images OK, synthetic images | P1.4 uses real ChartQA/TextVQA/DocVQA/OCR images |
| Audio input / ASR | SUPPORTED_HISTORICAL | `20261114_164256` audio_asr/audio_semantics OK; vLLM audio deps installed | P1.6 uses AISHELL/FLEURS/VoiceBench |
| Video input (native decode) | UNVERIFIED | 2026-11-14 `video_url` request returned 200 but model answered as if it saw one image; model code has `video_url` normalization in `utils.py` | P1.5 must run a real MP4 smoke before any video score |
| Text→audio (native Omni) | SOURCE_CONFIRMED_NOT_RUNTIME_TESTED | Omni history shows `output_unit_type=audio` / `audio_duration_s`; installed MiniCPM Talker/Code2Wav stages exist | Not available on standard vLLM; no single-GPU Omni profile |
| Audio→text+audio single turn | SOURCE_CONFIRMED_NOT_RUNTIME_TESTED | Omni chat returned text+audio choices historically | Needs Omni; P1 standard-vLLM cannot claim it |
| Native audio full-duplex | SOURCE_CONFIRMED_NOT_RUNTIME_TESTED | `/v1/duplex` and `/v1/realtime?duplex=1` routes; `session_mode: duplex`; `experimental/fullduplex/minicpmo45/`; H20 design validation only | BLOCKED for single-GPU P1; must not be simulated by ASR→LLM→TTS |
| Omni two-GPU stage split | CONFIGURED_NOT_RUNTIME_TESTED | `minicpmo_4_5_2gpu_3090.yaml`: Thinker GPU0, Talker/Code2Wav GPU1 | P5 only after M1 and explicit authorization |
| Omni single-GPU | BLOCKED | No reviewed single-GPU stage budget/config | Do not claim; language/image/audio-input can still run on standard vLLM |
| PP=2 language pipeline | UNVERIFIED | vLLM has `--pipeline-parallel-size`; MiniCPM model source has no PP hooks found by grep; no local PP run | P5 only, after M1; not P1 |
| LoRA adapter serving | UNVERIFIED | QLoRA V4 adapter exists (15.3 MB); no vLLM `--enable-lora` run | P2 archival only; optional retest needs approval |
| FFT2516 load | NOT_LOADED | 4 shards + PASS export; `model_load_tested=false` | P3 must smoke-load; not P1 |
| Tool calling (model template) | TEMPLATE_ONLY | Chat template contains `<tools>/<tool_call>`; standard server has no tool parser; TianBao app has no tool bridge | BFCL raw-output AST path may run; real tool execution is PARTIAL/BLOCKED |
| TianBao long-term memory | STANDALONE_IMPLEMENTED_NOT_INTEGRATED | `Qtt/tianbao/core/memory` SQLite+Qdrant Local+embedding; prior 54 tests; `app_web.py` does not import it | P4/P6 need integration; not a P1 model capability |
| TianBao StateStore / action executor | IMPLEMENTED_STANDALONE | `core/state_store.py`, `core/action_executor.py`; no LLM tool bridge | Agent terminal-state tests need an isolated fixture |
| Agent real execution | BLOCKED | No production tool parser/bridge; no isolated device fixture in P0 | P1.8 can only do BFCL AST/no-tool and model-side checks |
| Multi-turn memory (LoCoMo/LongMemEval) | DATA_READY_MODEL_UNVERIFIED | 200+200 frozen cases; evaluator is LLM-judge | P1 can run oracle-context language subset; system memory requires integration |
| Tau2-bench state assertion | DATA_READY_RUNTIME_UNVERIFIED | 200 frozen rows; tau2 code archived; no isolated DB runner | P1.8 limited to runnable subset, else PARTIAL |
| Native video + audio sync | NOT_CLAIMED | Omni DESIGN explicitly excludes audio/video synchronization | P6 only after real-video P1/P3 |
| 32K/40K single-GPU context | UNVERIFIED_CAPACITY_PROBE | Config max 40960; historical 16K/24K synthetic passed, 32K/40K hit memory gate | P1 starts at 4096; higher contexts are separate probes |
| 8025/8030 production services | NOT_RUNNING / DO_NOT_TOUCH | no listener; P0 did not start them | P1 uses 18025/18030 only |

## 1. The three claims that must not be conflated

1. **Native full-duplex** = the model/runtime receives input while producing output, with listen/speak state, interruption, and cleanup. `/v1/duplex` or `/v1/realtime?duplex=1` on vLLM-Omni is the candidate path. It is not proven on this host.
2. **Omni two-GPU stage split** = Thinker/Talker/Code2Wav placed on different GPUs. This is not language-model PP=2 and does not prove PP speedup.
3. **Serialized voice pipeline** = ASR → LLM → external TTS (8030). This is a comparison baseline only; it must never be called native duplex.

## 2. P1 single-GPU consequence

On GPU1 with standard vLLM, the executable P1 core is:

- text performance/quality/context,
- real images,
- real video (only after a native-decode smoke),
- audio input/ASR,
- BFCL-style model-side agent checks,
- stability.

Not executable on GPU1 alone:

- native audio output,
- native duplex,
- Omni stage profiling,
- PP=2.

Those are `BLOCKED` or deferred, not silently replaced.
