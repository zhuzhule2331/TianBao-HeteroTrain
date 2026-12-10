# P1 Formal Runbook — BASE single GPU

## Run identity

- Run directory: `results/20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096/`
- Model: BASE `/workspace/models/MiniCPM-o-4_5`
- GPU: physical GPU1 only; GPU0 external workload untouched.
- Port: 18025 loopback; 8025/8030 untouched.
- Server: vLLM 0.28.0+cu129, BF16, max_model_len 4096, gpu_memory_utilization 0.92,
  TP=1, PP=1, `--enforce-eager`, prefix caching off.
- Weights: 17.14 GiB; KV cache 19,408 tokens; 4.74x at 4096.
- `enable_thinking=false` for the main track.

## Start server

```bash
cd /workspace/benchmark/omnieval_v3
STAMP=20261207_130000_P1_FORMAL
RUN=results/${STAMP}_BASE_gpu1_ctx4096
mkdir -p "$RUN"
nohup env STAMP="$STAMP" MODEL_ID=BASE GPU=1 PORT=18025 CTX=4096 \
  ENFORCE_EAGER=1 NO_PREFIX_CACHE=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
  setsid bash scripts/start_vllm.sh > "$RUN/server_launcher.log" 2>&1 &
echo $! > "$RUN/server_launcher.pid"
timeout 480 bash -c 'until curl -sf http://127.0.0.1:18025/v1/models >/dev/null; do sleep 5; done'
```

## Run sequence

```bash
cd /workspace/benchmark/omnieval_v3
RUN_DIR=results/20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096 \
  bash scripts/run_p1_formal_all.sh
```

The sequence writes `progress.log` and one log per suite. It is resumable:
token cells are skipped when the result JSON has the full prompt count; text and
media rows are skipped by `sample_id`; a completed stability hour is skipped only
when `stability_summary.json.pass == true`.

## Suite order and protocol

| Suite | Runner | Protocol |
|---|---|---|
| P1.0 smoke | `suites/run_p1_smoke.py` | 5 streaming chat cases |
| P1.1 token matrix | `suites/run_token_matrix_formal.py` | 56 legal cells at 4096, 30 measured prompts + 5 warmups, concurrency 1, `/v1/completions`, `ignore_eos`, seed 42, temperature 0 |
| P1.2 text quality | `suites/run_p1_formal_text.py` | all 4096-executable rows; CEval/CMMLU/GSM8K official-equivalent; IFEval vendored official checker; LongBench frozen proxies; FollowBench unscored |
| P1.3 real context | `suites/run_p1_formal_text.py` | 300 LongBench 4096-fit rows |
| P1.6 audio input | `suites/run_p1_formal_media.py` | aligned manifest; real audio; CER/WER/keyword/letter proxies; VoiceBench wildvoice unscored |
| P1.4 image | `suites/run_p1_formal_media.py` | 3,000 image rows + 2,500 ChartQA; real images |
| P1.5 video | `suites/run_p1_formal_media.py` | 716 real video rows; 25 MiB cap; 120 s request timeout; large files retained as `SKIPPED_SIZE` |
| P1.8 agent text-side | `suites/run_p1_formal_text.py` | 762 rows; no tool parser, outputs diagnostic and unscored |
| P1.9 stability | `suites/run_stability_1h.py` | 1 hour continuous, varied text plus periodic image/audio |

## Data integrity notes

- `manifests/p1_audio_aligned.jsonl` is derived from `p1_audio.jsonl`.
  VoiceBench/sd-qa had 168/200 wrong Parquet rows; repaired by normalized prompt
  match within the recorded shard. Source references were carried forward.
  The original frozen manifest is unchanged.
- `manifests/p1_image_v3` repairs are unchanged from P0; image SHA-256 was
  verified for all 3,000 image rows and 2,500 ChartQA rows.
- Video alignment audit: AVQA 100/100, Video-MME 90/90, StreamingBench 300/300,
  Egocentric 19/19, MVBench 199/200 exact plus one duplicate-question ambiguity.

## Stop and resume

Stop only this run's process group:

```bash
kill -TERM -- -"$(cat "$RUN/server_launcher.pid")"
```

Do not stop other GPU processes. After a restart, rerun the same `RUN_DIR`
command; completed rows/cells are skipped.

## Scoring honesty

- Media and video official evaluator packages are not installed. Those scores
  are frozen proxies and are labelled as such.
- All text and media results are local P1 subsets, not official full-split scores.
- `BLOCKED` and `PARTIAL` are not converted to `PASS`.
