# Source Provenance

| Class | Contents | Evidence |
|---|---|---|
| `ORIGINAL_VERIFIED` | Selected Python snapshots with matching archive/source-index hashes | `historical/source_index.json` |
| `ORIGINAL_UNVERIFIED` | Historical Python not independently re-executed; changed candidate | `historical/original_python/` |
| `PORTED` | CPU-only public utilities in `src/` | New code; not historical trainer |
| `EDUCATIONAL` | CLI/test examples | New code |
| `MISSING` | Native CUDA/C++ kernels, build outputs, model weights, checkpoint binaries, full plan | Not in archive |

## Python references

The final archive contains worker, optimizer, supervisor, validation, audit and collection Python. The selected snapshots are non-executable `.py.txt` files. The candidate index records source and candidate SHA256; `tonight_train_fix1.py` has `changed=true` and is additionally redacted in the public copy. Its original candidate hash and public SHA256 are both recorded.

## Native source

The final archive does not include `*.cu`, `*.cpp`, `*.cuh`, `*.so`, CMake/Make build files. Two CPU audit scripts containing inline AVX2/AVX-512 C++ are preserved under `historical/embedded_native/` as `ORIGINAL_UNVERIFIED` references. They are not production optimizer sources.

## Redaction

Server home paths, GPU UUIDs, model paths, corpora, token arrays, raw logs, checkpoint binaries and credentials were excluded from the public repositories. Historical source snapshots were checked for absolute paths and secrets. The public copy of `tonight_train_fix1.py.txt` replaces a placeholder model path with `<MODEL_DIR>` and placeholder UUIDs with `<GPU0_UUID>` / `<GPU1_UUID>`; the original candidate hash remains in `source_index.json`. If a future source recovery finds new private data, quarantine it outside Git before review.

## Public-source rule

Do not add files under `historical/` unless their source hash, provenance, privacy review and license status are recorded. Do not add native kernels unless the original source is recovered and independently reviewed.
