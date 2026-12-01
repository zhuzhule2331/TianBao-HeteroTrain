# Experiment History

## Frozen milestones

| Phase | Engineering question | Result / boundary |
|---|---|---|
| Single-card probe | Can the backward path fit? | 8K read-only probe; not full training |
| NCCL / FSDP1 | Which transport and offload path is usable? | SHM transport; FSDP1 pin-memory failure isolated |
| V1–V3 | Does a small FSDP2 hybrid run complete? | Short 8K BF16 runs; placement/thread ablations |
| V4–V5.2 | How to preserve small updates? | FP32 master; low-precision moment drift; stochastic rounding |
| K1–K5 | Can CPU update cost be reduced? | Local fused kernel and thread/chunk work; not end-to-end claims |
| K6–K7 | Can CUDA and failure semantics be verified? | Local correctness and recovery tests; native sources missing |
| F2c FIX1 | Is the historical ABBA reproducible as a fixed-sample baseline? | H: 141.653759→265.394299 input tok/s |
| V6–V8 | Can formal SFT and evaluation complete? | Step 2516; experimental quality only |
| Post-2516 | What is the capacity and evaluation envelope? | 32K synthetic, 40K synthetic inference, 189-case DP |
| Final real-long lab | Can a real 32K/40K run start? | PREFLIGHT interrupted; no GPU worker |

## Fixed-sample ABBA

The historical 8K ABBA used 16,371 inputs and 17 supervised targets. It is a historical result (H) and must not be combined with later single-step capacity measurements or called a real-corpus speedup.

## Post-2516 statuses

The raw audit contains both original failures and re-audited recoveries. Examples:

- `bf16_p10_actcpu_32768`: recovered log pass, synthetic one-step;
- `bf16_p10_actcpu_40960`: free-memory guard stop, not an OOM proof;
- `eval_short_dp2`: PASS;
- `eval_long_dp1`: incomplete after 7 cases;
- `kv_split_40960`: PASS, synthetic inference capacity.

Failures are intentionally retained. See `01_PROJECT_RECORDS/FAILURE_ANALYSIS.md` in the release handoff and `docs/failure_analysis.md` here.
