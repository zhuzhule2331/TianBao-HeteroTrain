# Checkpoint Protocol

## TT_RAW_V1

Each committed checkpoint uses two independent rank states. A rank state contains 399 parameters × 4 records (parameter, FP32 master, BF16 m, BF16 v) = 1,596 entries. At Step 2516 each rank file is 40,945,976,320 bytes, for a global logical state of 76.2678 GiB.

The writer:

1. checks free space;
2. creates the rank-0 directory;
3. streams chunks for both ranks;
4. calls `fsync`;
5. reads the complete file back and verifies SHA256;
6. records dtype, shape, offset, size, step, CPU/CUDA RNG state, stochastic-rounding counters and layout contract in rank metadata;
7. performs a collective success vote;
8. writes the manifest atomically from rank 0;
9. retains the previous checkpoint until the new commit validates.

## Recovery

Recovery verifies the manifest, source/plan binding, rank metadata, chunk sizes, hashes, RNG/counter contracts and layout before copying state back. A failed or partial attempt is retained with its own status.

## What this does not prove

- `trajectory_equivalence_tested=false` in the final report.
- A successful restore does not establish bitwise-equivalent continuation.
- The checkpoint protocol is logical/transactional; it is not a proof of arbitrary power-loss storage durability.
- The final archive contains manifests and metadata, not the multi-GiB rank binaries or model weights.

The public `manifest` command only checks the JSON structure. It cannot validate absent binaries.
