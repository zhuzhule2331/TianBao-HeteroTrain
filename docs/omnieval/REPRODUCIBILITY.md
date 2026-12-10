# Reproducibility — OmniEval V3.1 P1 BASE

## 1. Hardware and software

| Item | Value |
|---|---|
| Host | WSL2, kernel 6.18.58.1-microsoft-standard-WSL2 |
| GPU | 2 × RTX 3090 24 GiB; formal run used physical GPU1 only |
| Driver / CUDA runtime | 572.83 / 12.8; PyTorch wheels cu129 |
| CPU / RAM | Xeon Silver 4216, 64 logical CPUs; 94 GiB RAM |
| Standard vLLM env | `/workspace/.venv/bin/python`, Python 3.12.14, torch 2.13.0+cu129, vLLM 0.28.0+cu129, transformers 5.16.1 |
| vLLM-Omni env | `/workspace/.venv-omni/bin/python`, Python 3.12.14, vllm-omni 0.28.0 (not used in this run) |
| Base model | `/workspace/models/MiniCPM-o-4_5`, 4 BF16 shards, 18,743,737,228 bytes |
| Data root | `/workspace/benchmark/datasets` |

## 2. Server command actually used

```bash
cd /workspace/benchmark/omnieval_v3
STAMP=20261207_130000_P1_FORMAL
RUN=results/${STAMP}_BASE_gpu1_ctx4096
mkdir -p "$RUN"
nohup env STAMP="$STAMP" MODEL_ID=BASE GPU=1 PORT=18025 CTX=4096 \
  ENFORCE_EAGER=1 NO_PREFIX_CACHE=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
  setsid bash scripts/start_vllm.sh > "$RUN/server_launcher.log" 2>&1 &
timeout 480 bash -c 'until curl -sf http://127.0.0.1:18025/v1/models >/dev/null; do sleep 5; done'
```

Key environment variables:

- `VLLM_WSL2_ENABLE_PIN_MEMORY=1` — required by the V2 model runner in WSL2 (otherwise `UVA is not available`).
- `VLLM_USE_FLASHINFER_SAMPLER=0` — avoids the FlashInfer sampling JIT stall observed on this host.
- `/workspace/.venv/bin` on `PATH` — FlashInfer JIT needs `ninja`.

The server was stopped after the run; no model remains loaded.

## 3. Formal suite command

```bash
cd /workspace/benchmark/omnieval_v3
RUN_DIR=results/20261207_130000_P1_FORMAL_BASE_gpu1_ctx4096 \
  bash scripts/run_p1_formal_all.sh
```

The sequence is resumable:

- Token cells are skipped when a result JSON has the full 30-prompt count.
- Text/media rows are skipped by `sample_id` in `raw_outputs.jsonl`.
- A completed 1-hour stability summary is skipped only when `pass=true`.
- Partial trailing JSONL lines are truncated on resume.

## 4. Data versions

| Asset | Version / hash |
|---|---|
| Frozen evaluation manifest | `manifests/FROZEN_MANIFEST_V3.json` |
| Source manifest version | `v20261205_p0b` |
| P1 manifest build | seed 42, `manifests/p1_*.jsonl` |
| Image locator repair | `image_real_v3.jsonl`, `chartqa_test_v3.jsonl`; 3,000 + 2,500 SHA-verified |
| Audio locator repair | `p1_audio_aligned.jsonl`; 168/200 VoiceBench/sd-qa locators repaired |
| Video alignment audit | AVQA 100/100, Video-MME 90/90, StreamingBench 300/300, Egocentric 19/19, MVBench 199/200 exact + 1 duplicate ambiguity |
| Model export | FFT2516 export PASS, but not loaded in this run |

The full archive includes the manifests and source hashes. The public slim archive includes only dataset statistics and the frozen-manifest metadata, not the full third-party item sets.

## 5. Scoring rules

### Text

- CEval/CMMLU: official-equivalent multiple-choice letter extraction; max 16 new tokens; frozen instruction to output only the option letter.
- GSM8K: final number after `####`, exact match.
- IFEval: vendored official `instruction_following_eval` checker; prompt strict/loose and instruction strict/loose.
- LongBench: frozen task-aware proxies (token F1, ROUGE-L, normalized exact, edit similarity); not the official scorer.
- FollowBench: raw outputs only; no official judge.

### Image

- ChartQA: relaxed accuracy with 5% numeric tolerance; answer extraction after the last `Answer:` / `答案:` marker, else last non-empty line.
- DocVQA/InfographicVQA: ANLS with the same answer extraction.
- TextVQA: single-reference normalized VQA proxy.
- OCRBench/OCRBench_v2: normalized exact or containment proxy on the strict output (extraction lowered scores, so it was not used).

### Audio

- AISHELL/FLEURS: normalized CER (zh) / WER (en).
- ESC50: keyword accuracy.
- MMAU: multiple-choice letter/text accuracy with options loaded from the same Parquet row.
- VoiceBench sd-qa: single-reference accuracy proxy; wildvoice unscored (official judge absent).

### Video

- AVQA/MVBench/Video-MME/StreamingBench: frozen option/letter/normalized-match proxies; official video scorers are not installed.
- 25 MiB per-file cap; larger files are `SKIPPED_SIZE`.

## 6. Archive construction

- Full local package: `TianBao-OmniEval-v3.1-P1-Base-20261208-full.tar.gz`
- Public slim package: `TianBao-OmniEval-v3.1-P1-Base-20261208.zip`
- Checksums: `SHA256SUMS`; per-file manifest: `ARCHIVE_MANIFEST.json`.
- Verification: `tar -tzf`, `unzip -t`, and SHA256 checks.

Excluded from both packages:

- Model weights and checkpoints.
- Raw images/audio/video and downloaded benchmark datasets.
- Python virtual environments, CUDA caches, Hugging Face caches.
- `.git` internals, temporary files, API keys/tokens/passwords, certificates.

Excluded from the public slim package only:

- Raw request/output JSONL, server logs, full third-party manifests, overlap hit rows, and private corpus/model outputs.
- Training metadata that is local-only.

## 7. Re-run caveats

- The exact GPU1 24 GiB memory headroom is host-specific; do not assume the same 0.92 utilization is safe on a different WSL2/display workload.
- Video long-file behavior can vary with decoder and file size; the 25 MiB cap is a reproducibility choice, not a model limit.
- Official full-split scores require the official evaluators and complete splits; this archive does not claim them.
