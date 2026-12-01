# Native source status

**MISSING from the final private archive.**

The final archive contains Python wrappers, validation scripts and audit code, but no original `.cu`, `.cpp`, `.cuh`, `.so` or build system for the CPU AVX-512/CUDA optimizer. The repository does not reconstruct a replacement and call it the historical kernel.

## What is preserved

- `historical/embedded_native/g10b1_cpu_audit_fix1.py.txt` — CPU-only audit script with inline C++.
- `historical/embedded_native/g10b2_simd_audit.py.txt` — AVX2/AVX-512 audit microbenchmark with inline C++.

These are `ORIGINAL_UNVERIFIED` references. They are not production optimizer sources and are not executed by the public tests.

## What is not available

- CPU AVX-512 fused optimizer source/build;
- CUDA fused optimizer source/build;
- validation CPU/CUDA native libraries;
- original ABI `.so` files;
- CMake/Make build rules.

If native sources are recovered, quarantine them outside Git, review paths/secrets/licenses, record SHA256 and provenance, and only then add a curated copy.
