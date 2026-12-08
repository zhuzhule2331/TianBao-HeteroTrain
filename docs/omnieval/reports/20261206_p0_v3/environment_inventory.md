# Environment Inventory — OmniEval V3 P0

- Generated: 2026-12-06 (Asia/Shanghai)
- Protocol: `omnieval-v3`
- Scope: read-only environment/CLI/source inspection. **No model was loaded; no vLLM/Omni server was started; no GPU benchmark was run.**
- Evidence directory: `/workspace/benchmark/omnieval_v3/reports/20261206_p0_v3/evidence/`

## 1. Host and GPU

| Item | Observed value |
|---|---|
| Host | `HOST` |
| Kernel | `6.18.58.1-microsoft-standard-WSL2` x86_64 |
| GPU | 2 × NVIDIA GeForce RTX 3090, 24,576 MiB each |
| Driver / CUDA runtime | 572.83 / 12.8 (nvidia-smi); PyTorch wheels are cu129 |
| Topology | GPU0↔GPU1 = `SYS` (PCIe + host bridge); no NVLink |
| GPU0 at capture | 0 MiB used, 0% util, 41 °C, 220 W cap |
| GPU1 at capture | 1,128 MiB used, 8% util, 68 °C, 200 W cap |
| GPU compute processes | nvidia-smi did not show a compute PID at capture; the earlier PID 176538 was gone. WDDM visibility is limited; do not infer that 1,128 MiB is free for a new model. |
| CPU | Intel Xeon Silver 4216, 32 cores / 64 threads (WSL view) |
| RAM / swap | 94 GiB / 32 GiB; 85 GiB available, swap unused at capture |
| Disk | `/dev/sdd` 1,007 GiB, 488 GiB available (100 GiB reserve satisfied) |
| Listening ports | none of 8025, 8030, 18025, 18030 |
| Production services | 8025/8030 not started or modified. P0 never touches them. |

## 2. Python environments

### 2.1 Standard vLLM environment

- Path: `/workspace/.venv/bin/python`
- Python: 3.12.14
- torch: 2.13.0+cu129
- vLLM: 0.28.0+cu129
- transformers: 5.16.1
- safetensors 0.8.0, numpy 2.3.5, pyarrow 26.0.1, soundfile 0.14.0, av 19.0.2, httpx 0.28.1, websockets 17.1
- `vllm-omni`: not installed (expected; this is the standard backend).
- CLI: `/workspace/.venv/bin/vllm`
- `vllm bench serve` supports the flags used by the frozen matrix: `--backend`, `--base-url`, `--endpoint`, `--model`, `--dataset-name`, `--num-prompts`, `--random-input-len`, `--random-output-len`, `--max-concurrency`, `--request-rate`, `--seed`, `--percentile-metrics`, `--metric-percentiles`, `--save-result`, `--save-detailed`, `--result-dir`, `--result-filename`.
- `vllm serve` supports `--no-enable-prefix-caching` and `--enforce-eager`; these are recorded as explicit variables, not silent defaults.

### 2.2 vLLM-Omni environment

- Path: `/workspace/.venv-omni/bin/python`
- Python: 3.12.14
- torch: 2.13.0+cu129
- vLLM: 0.28.0+cu129
- vllm-omni: 0.28.0
- transformers: 5.14.1
- safetensors 0.8.0, numpy 2.3.5, soundfile 0.14.0, librosa 1.0.1, av 19.0.2, httpx 0.28.1, websockets 17.4
- `pyarrow`: not installed in the Omni environment; data preparation must use the standard/`.venv-download` environment.
- CLI: `/workspace/.venv-omni/bin/vllm-omni`
- Launch form actually supported by the installed CLI: `vllm-omni serve <model> --omni --deploy-config <yaml> --served-model-name ... --trust-remote-code --host 127.0.0.1 --port 18030`.

### 2.3 Other environments (not used for P0 inference)

| Environment | Path | Use |
|---|---|---|
| Download/audit | `/workspace/benchmark/.venv-download` | existing download/audit dependencies; not an inference backend |
| Training | `/workspace/miniconda/envs/model_loratrain_env/bin/python` | historical training/eval reference; no training in this project |
| TianBao memory | `/workspace/.venvs/tianbao-memory` (Python 3.11.15) | memory subsystem tests; not a model server |
| Conda base | `/workspace/miniconda` | not used |

## 3. Native full-duplex: installed-source evidence

This is the most important P0 correction. The installed `vllm-omni 0.28.0` **does contain** a MiniCPM-o 4.5 native duplex path, but P0 did **not** start it. The correct status is `SOURCE_CONFIRMED_NOT_RUNTIME_TESTED`, not “no support” and not “verified working”.

Evidence:

- `vllm_omni/entrypoints/openai/api_server.py` registers WebSocket routes:
  - `/v1/duplex` (line 1760)
  - `/v1/realtime` (line 1721)
  - `/v1/realtime/video` (line 1704)
  - `/v1/realtime/robot/openpi` (line 1743)
- `vllm_omni/entrypoints/openai/duplex_capability.py` enables duplex routes only when a stage or deploy config has `session_mode: duplex`.
- The local reviewed deploy config `/workspace/llm/MiniCPM-Omni/config/minicpmo_4_5_2gpu_3090.yaml` has `session_mode: duplex`, `duplex_session.max_sessions: 1`, and three stages: Thinker GPU0, Talker GPU1, Code2Wav GPU1.
- `vllm_omni/experimental/fullduplex/minicpmo45/` contains `adapter.py`, `serving_adapter.py`, `runtime.py`, `stage0.py`, `session.py`, `data_plane.py`, `policy.py`, `input.py`, `compat.py`.
- `vllm_omni/experimental/fullduplex/DESIGN.md` states the runtime was validated on an **H20 CUDA host**, with two-session admission evidence. It explicitly does **not** claim video input or audio/video synchronization, production fairness, arbitrary capacity, or failure recovery.
- The installed CLI does **not** expose `vllm-omni bench omni-duplex-eval` (it returns `invalid choice`); the module exists at `vllm_omni/entrypoints/cli/benchmark/omni_duplex_eval.py` but the local `bench` entry point only lists latency/mm-processor/serve/startup/sweep/throughput. Do not claim a working duplex-eval CLI until it is invoked successfully.
- Standard vLLM has **no** `/v1/duplex` or `/v1/realtime` route. Native duplex cannot be claimed on the standard backend.

Consequences:

1. P1 single-GPU standard-vLLM can test language, image, real video, and audio **input**, but not native audio output or native duplex.
2. The only reviewed Omni deploy config uses **two GPUs**. There is no reviewed single-GPU Omni stage budget in this P0. A single-GPU Omni claim is therefore `BLOCKED`.
3. Native duplex on this 3090 host is unverified. It must not be reported as working until a real `/v1/duplex` or `/v1/realtime?duplex=1` session is captured with input timestamps, output audio/text events, listen/speak transitions, cancel behavior, and cleanup.
4. A serialized ASR→LLM→TTS or external TTS service (8030) is not native duplex and must be labelled separately.

## 4. Model and checkpoint identities (read-only)

| ID | Path | Kind | Status |
|---|---|---|---|
| BASE | `/workspace/models/MiniCPM-o-4_5` | merged full BF16, 4 shards | complete; historical load evidence only |
| FFT2516 | `/workspace/models/MiniCPM-o-4_5-TianBao-FFT-After1792-1xmuq-Step2516` | merged full BF16, 4 shards | complete; export PASS; not loaded in P0 |
| QLORA_V4 | `/workspace/loratrain/runs/personality_qlora_20261123_215800/best_adapter` | LoRA r=8, alpha=16, q_proj/v_proj | historical adapter; not a full model |
| QLORA_V3_HISTORICAL | `/workspace/loratrain/runs/personality_qlora_20261123_212519/best_adapter` | LoRA | earlier run; reference only |
| TRAIN_STATE | `/workspace/loratrain/runs/master_adamw/tianbao_scale_v2_fast_1m6vde5g/morning_long_recover_nsipeazy/training/ckpt_002516` | TT_RAW_V1 2-rank state | never load into vLLM |

Important correction to the prior P0D registry: the V3-document QLoRA path is **`personality_qlora_20261123_215800`** (persona_identity_v4_sft). The earlier `...212519` is the v3 data run. Both are archived; neither is a candidate for the new unified scores without a same-protocol retest.

Model metadata (hashes computed in this P0; full tensor audit in `model_tensor_audit.json`):

- BASE and FFT2516 have identical `config.json` SHA256 `b0c03cf9...`, identical `model.safetensors.index.json` SHA256 `e578de05...`, identical `tokenizer.json` `6d55eb34...`, and identical `tokenizer_config.json` `cb1325fd...`.
- Both index files contain 1,414 tensors: 399 `llm.*`, 367 `apm.*`, 437 `vpm.*`, 194 `tts.*`, 13 `resampler.*`, 4 `audio_projection_layer.*`.
- FFT2516 export report: `status=PASS`, `final_step=2516`, `updated_tensors=399`, `updated_elements=8,189,195,264`, `model_load_tested=false`, `quality_evaluated=false`, `production_promoted=false`, `full_corpus_epoch=false`, `checkpoint_binary_rehashed=true`, `trajectory_equivalence_tested=false`.
- The checkpoint manifest is `TT_RAW_V1`, complete, step 2516, world 2; each rank file is 40,945,976,320 bytes with a recorded SHA256.

## 5. Services and ports

- No listener on 8025, 8030, 18025, 18030 at capture.
- P0 did not start, stop, or reconfigure any service.
- The production MiniCPM start script (`/workspace/llm/MiniCPM/start.sh`) historically used GPU0, port 8025, `max_model_len=2048`, `gpu_memory_utilization=0.92`, `max_num_seqs=1`, `--enforce-eager`.
- The Omni start script (`/workspace/llm/MiniCPM-Omni/start.sh`) historically used GPU0+GPU1, port 8025, the 2-GPU stage config.
- The P0 test launcher uses port 18025 (standard) and 18030 (Omni), loopback only, and refuses to start if the port is occupied.

## 6. What P0 did not verify

- It did not load BASE or FFT2516 into GPU memory.
- It did not send any HTTP/WebSocket request to a model server.
- It did not verify PP=2, Omni stage execution, native duplex, audio output, video decoding, LoRA serving, or 32K/40K capacity.
- It did not verify claimed model quality. All quality numbers in the V3 document remain historical claims until P1/P3.
- It did not establish that 1,128 MiB of GPU1 memory is available to a new process; WDDM process accounting is incomplete.

## 7. Reproduction

```bash
cd /workspace/benchmark
bash omnieval_v3/scripts/preflight.sh omnieval_v3/reports/20261206_p0_v3/evidence
```

Raw evidence files: `system.txt`, `python_standard.txt`, `python_omni.txt`, `pip_freeze_standard.txt`, `pip_freeze_omni.txt`, `vllm_serve_help*.txt`, `vllm_bench_serve_help*.txt`, `vllm_omni_help.txt`, `vllm_omni_serve_omni_help.txt`, `omni_duplex_source_evidence.txt`, `omni_deploy_config_sha256.txt`, `model_*.txt`, `training_closeout_evidence.txt`.
