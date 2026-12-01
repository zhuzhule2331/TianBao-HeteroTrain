# Reproducibility

## What can be run here

The public repository is a CPU-only inspection toolkit plus historical references.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tianbao_heterotrain claims
PYTHONPATH=src python -m tianbao_heterotrain budget
PYTHONPATH=src python -m tianbao_heterotrain manifest historical/example_manifest.json
```

These tests validate only the public tools. They do not validate the historical training engine, GPU numerics, native kernels, or model quality.

## What cannot be reproduced from this repository

- Full training: no model weights, tokenizer, corpus, training plan, or checkpoint binary.
- Native optimization: no original `.cu/.cpp/.so` or build files.
- 32K/40K experiments: no server, model, or raw test harness; the synthetic inputs are not distributed.
- Exact model outputs: no final weights.

The final private archive can be byte-verified locally if supplied, but it is not part of either Git repository. Verification checks inventory hashes, not model weights.

## Historical reference files

Historical Python is stored with `.py.txt` suffix. It may import PyTorch, Transformers, NCCL, or native libraries that are absent. It is not an installable package. Do not run old installers, supervisors, or training entry points.

## Scope discipline

A reproducible public tool result is not evidence that the training engine was re-run. A successful archive hash check is not model-weight verification. A static budget calculation is not a physical-residency measurement.
