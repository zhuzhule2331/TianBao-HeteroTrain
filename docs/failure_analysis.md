# Failure Analysis

## Final real-long lab

The 2026-12-01 real-long lab stopped during PREFLIGHT after an intentional SIGTERM. No GPU training worker started. The final state is `COMPLETE_WITH_LIMITATIONS`, `queue_error=FAIL`. The observed call stack was in corpus admission, at a per-token `len(tokenizer)` check. This is an inefficient admission path, but the single stack sample does not prove the full elapsed time.

No real 32K or 40K training result exists. Chunked MLP was not GPU-validated. The 40K inference capacity experiment is synthetic and split-layer; it is not training.

## Memory guards

Several 40K/P16 attempts failed with `GPU_FREE_MEMORY_HARD`, `GPU_FREE_MEMORY_PERSISTENT`, or `CHILD_FAILED`. These are categorized failures, not proof of CUDA OOM or a successful boundary. The final report says the P10 activation-offload 40K test stopped with 817 MiB free and a guard; it is not an OOM conclusion.

## Attribution traps

- Native-update 18.9% reduction is not an 18.9% training speedup; the full-step delta was about 1.44%.
- 32K synthetic one-step is not real 32K continuous training.
- 12 CPU threads being fastest in a short screen does not make it the production setting.
- Allocated/reserved GPU memory does not prove physical residency.
- The historical ABBA is fixed-sample H, not a new re-run.

## Missing native source

The final archive contains no native `.cu`, `.cpp`, `.so` or build system. The Python wrapper and audit snippets are references. The public repository must not present an invented kernel as the historical implementation.

## Checkpoint and quality

TT_RAW_V1 has a transactional manifest and full read-back, but trajectory equivalence was not tested. Final quality is experimental: 86/115 objective, 1/30 math, 3/8 long exact, with `production_promoted=false`.
