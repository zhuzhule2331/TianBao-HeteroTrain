# Historical references

`original_python/` contains selected historical Python snapshots with `.py.txt` suffixes. They are **not executable modules** and are not installed by `pyproject.toml`.

`source_index.json` records source and candidate SHA256 values. `tonight_train_fix1.py` is marked changed in the candidate index and remains `ORIGINAL_UNVERIFIED`.

`embedded_native/` contains CPU audit scripts with inline AVX2/AVX-512 C++ strings. They are historical audit references, not production optimizer source; the original CUDA/C++ kernels are missing.

Do not execute old supervisors, installers, trainers or checkpoint-recovery entry points. Do not add raw logs, model weights, corpora, checkpoint binaries, server paths, UUIDs or credentials.
