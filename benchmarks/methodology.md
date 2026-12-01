# Benchmark Methodology

## Evidence grades

- **A** — direct final-archive JSON/JSONL/report.
- **H** — historical ledger; not re-measured locally.
- **D** — derived arithmetic.
- **N** — not implemented / not completed / not verified.

## Comparability rules

1. Compare only the same workload, dtype, sequence length, world size and placement.
2. Do not combine a historical fixed-sample ABBA with later single-step capacity measurements.
3. Keep `input tokens` and `supervised tokens` distinct.
4. Keep native update, optimizer, forward/backward, full step, and evaluation wall time distinct.
5. Treat allocated memory, reserved memory, driver-free memory and physical residency as separate observables.
6. A missing success marker may be a parser/coverage issue; it is not automatically a failed kernel.
7. Do not promote local kernel gains into end-to-end model speedups.

## Historical ABBA

The 141.653759→265.394299 input tok/s result is a historical fixed-sample 8K ABBA (H). Its inputs are 16,371 and targets 17. It is not a real-corpus full-run speedup and not a 32K/40K result.

## Synthetic capacity

The 32K result is a **single synthetic update** with P10 BF16 and activation offload, reset BF16 optimizer, and no claim of physical residency. The 40K result is a **synthetic split-layer inference capacity** test with 8 decode steps, not training.

## Evaluation

The short DP result uses 189 cases. Only 115 objective cases enter strict matching/reference NLL; open-ended answers are not automatically scored. DP1→DP2 is evaluation scaling, not training speedup. Long DP1 stopped after 7 cases; only short DP speedup is claimed.
