---
name: heterotrain-source-review
description: Review TianBao HeteroTrain source references, evidence claims and public-release candidates without running training, touching a GPU, or publishing anything.
---

# HeteroTrain Source Review

Use when asked to audit this repository's historical source references, compare claims against the final archive, classify provenance, or prepare a public release. Do not start/resume training, access a server, run old installers, or push to Git.

## Workflow

1. Read `benchmarks/claims.json` and `historical/source_index.json`. Confirm grade, scope, baseline, evidence hash and acceptance for every number.
2. Keep A/H/D/N separate. A direct file, a historical ledger, arithmetic, and an unfinished roadmap are not interchangeable.
3. For historical Python, check the source and candidate SHA256; `changed=true` means reference-only, not a verified original. Never rename `.py.txt` to an executable entry point.
4. Treat the native CUDA/C++/AVX sources as `MISSING` unless the exact source and build are recovered. Do not reconstruct a kernel and present it as historical.
5. Reject claims that combine different models, workloads, sequence lengths, placements or time scopes. In particular, do not turn native-update reduction into end-to-end training speedup.
6. For archive verification, use `python -m tianbao_heterotrain verify` on a private copy. It checks inventory bytes only; it does not prove model-weight integrity.
7. Before publication, scan for server paths, UUIDs, credentials, logs, tokens, corpus rows, weights and checkpoint binaries. Keep private evidence outside Git.
8. Output: claim table, provenance class, missing-source list, unresolved risks, and local verification commands. Do not push or create remote resources.
