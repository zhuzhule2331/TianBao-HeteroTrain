# REPRODUCIBILITY — TianBao OmniEval V3.2 Duplex

## 1. Environment

- Host: WSL2, Linux 6.18, 2 × RTX 3090 24 GiB, no NVLink/P2P.
- Omni Python: `/workspace/llm/.venv-omni/bin/python`
- Standard vLLM Python: `/workspace/llm/.venv/bin/python`
- vLLM-Omni: `0.28.0+cu129`
- Model: `/workspace/models/MiniCPM-o-4_5` (BASE)
- Deploy config: `/workspace/MiniCPM-Omni/config/minicpmo_4_5_2gpu_3090.yaml`
- Deploy SHA256: `4b72777e53be3db02ceaded94be39a66efee51c14ed219ac249019047f91c50f`

## 2. Start service

```bash
export PATH="/workspace/llm/.venv-omni/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0,1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace/MiniCPM-Omni/third_party/Step-Audio2
vllm-omni serve /workspace/models/MiniCPM-o-4_5 \
  --omni \
  --deploy-config /workspace/MiniCPM-Omni/config/minicpmo_4_5_2gpu_3090.yaml \
  --served-model-name minicpm-o-4_5 \
  --trust-remote-code \
  --host 127.0.0.1 --port 18030
```

- Do not omit `PYTHONPATH`; Stage2 Code2Wav needs bundled `cosyvoice2`.
- Do not use production ports 8025/8030.
- GPU1 hosts the display service; do not stop it.

## 3. Client protocol

- URL: `ws://127.0.0.1:18030/v1/realtime?duplex=1`
- Use `autostart=False`; first `session.update` carries `ref_audio`.
- A one-shot client is in `code/duplex_runner.py`; it reuses
  `vllm_omni.experimental.fullduplex.client.RealtimeDuplexClient`.
- Input audio must be mono PCM16 16 kHz.
- Output PCM is 24 kHz mono PCM16 in this run.

## 4. Run the experiment

```bash
cd <run_dir>
python3 prepare_inputs.py          # requires .venv (pyarrow/soundfile)
python3 add_cases.py
python3 duplex_runner.py --scenarios D01_fixed_greeting,D02_varied_real_speech --tag formal_D01_D02
python3 duplex_runner.py --scenarios D02N_natural_qa,D03_pause_hesitation,D04_barge_in,D05_modify_intent,D06_false_trigger --tag mixed30b --barge-wait-s 12 --second-response-timeout-s 10 --response-timeout-s 45
python3 analyze_results.py
python3 generate_reports.py
python3 make_v32_report.py
python3 charts.py                  # .venv with matplotlib
python3 optimization_compare.py    # after B1 raw_opt100 exists
```

`duplex_runner.py` skips an existing `raw/<case_id>/result.json` unless `--overwrite` is given. Do not use `--overwrite` on a completed formal cell unless deliberately re-running it.

## 5. Data provenance

- AISHELL1_test: `real_human`, local parquet, 16 kHz mono.
- VoiceBench/sd-qa: `real_or_unknown`; speaker provenance not independently verified.
- D01 greeting: cached TTS, **synthetic_tts**.
- D03: AISHELL real speech with inserted silence, **constructed**.
- D05 second segment: cached TTS, **synthetic_tts**.
- D06 silence/noise generated; background speech is attenuated real AISHELL.
- FullDuplexBench: code present, audio/annotations not downloaded; **not used**.

## 6. Metrics

See `DUPLEX_METRIC_DEFINITIONS.md`. Important:

- `TTFA`, `RTF_stream`, `InterChunkGap` are client-arrival metrics.
- `RTF_gen` uses `response.created`→`response.done` / decoded audio duration.
- `TTAP`, real `PlaybackGap`/underrun, and `InterruptionLatency` are **UNAVAILABLE**
  (no PCM device in WSL2).
- Stage2 Code2Wav time is **UNAVAILABLE** in per-request events.
- No proxy or simulated value is presented as a real device measurement.

## 7. Exclusions

Do not redistribute model weights, checkpoints, full third-party datasets/media,
raw private conversations, server credentials, or virtual environments.
The public slim archive excludes raw model outputs/events and full input audio.
