# TianBao OmniEval V3

Incremental evaluation engineering for MiniCPM-o 4.5 after the HeteroTrain V6
FINAL closeout.  This project **does not train, continue, or re-export** any
checkpoint.  It evaluates the existing BASE and FFT2516 weights, archives the
historical LoRA, and later studies deployment and robot integration.

## Current state

- P0: environment/model/data audit, frozen manifests, CPU metric contracts.
- P1: not started.  First execution is a single-GPU smoke on **GPU1** after the
  user explicitly allows it.  P0 did not load a model or start a server.
- P2–P7: not started.
- 8025/8030: never touched.

## Layout

```text
omnieval_v3/
  configs/        models.yaml, backends.yaml, test_matrix.yaml, acceptance.yaml
  manifests/      FROZEN_MANIFEST_V3.json, token lengths, P1 derived cases
  core/           manifest loader/resolver, metrics, recorder, model registry
  preparation/    read-only audit/build scripts
  scripts/        preflight, start_vllm, start_omni, run_p0_checks
  tests/          CPU unit tests (unittest; no pytest dependency)
  reports/        P0 evidence and phase reports
  results/        future run directories
```

## Reproduce P0

```bash
cd /workspace/benchmark
bash omnieval_v3/scripts/run_p0_checks.sh
```

The wrapper runs read-only environment capture, manifest decoding/probing,
tokenizer length counting, P1 selection, frozen-manifest hashing, model tensor
audit, overlap audit, and CPU unit tests.  It never starts a model server.

## CPU unit tests

```bash
/workspace/.venv/bin/python -I -m unittest discover \
  -s omnieval_v3/tests -v
```

## Start a test server (not run in P0)

```bash
# standard vLLM, single GPU1, loopback test port
MODEL_ID=BASE GPU=1 PORT=18025 CTX=4096 bash omnieval_v3/scripts/start_vllm.sh
```

The launcher refuses an occupied port, a missing model, or less than 20 GiB
free on the selected GPU.  It does not kill other processes.

Omni is a **two-GPU** functional stage split in the only reviewed local config;
`scripts/start_omni.sh` refuses a config without `session_mode: duplex` and is
not part of P1 single-GPU execution.

## Boundaries

- Native duplex is `SOURCE_CONFIRMED_NOT_RUNTIME_TESTED` on this host.
- Standard vLLM has no `/v1/duplex` or `/v1/realtime`.
- Serialized ASR→LLM→TTS is not native duplex.
- A downloaded dataset is not READY until its media is decoded/probed and its
  manifest rows resolve.
- `training_overlap=unknown` is not proof of no overlap.
- Historical LoRA numbers are not comparable to the new protocol.
