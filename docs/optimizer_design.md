# Optimizer Design

## State precision

The design uses:

- BF16 trainable parameters and gradients;
- FP32 CPU master weights;
- BF16 first and second moments;
- stochastic rounding when a small FP32 update is written into a BF16 moment or parameter;
- AdamW with betas `(0.9, 0.999)`, eps `1e-8`, weight decay `0`, and learning rate `1e-5` in the final P16 configuration.

The purpose of the FP32 master is to preserve small updates that would be lost if the master itself were low precision. The purpose of stochastic rounding is to avoid systematically truncating moment changes. These choices are numerical engineering, not a claim of equivalence to a standard FP32 AdamW implementation.

## Dispatch and scheduling

The wrapper supports CPU and CUDA native paths. Native calls are accessed through a ctypes ABI; validation checks layout, dtype, contiguity, and stream assumptions before dispatch. The original native source is not in the final archive.

Two update schedules were measured with 2 threads per rank:

| Scope | Serial | Overlap | Change |
|---|---:|---:|---:|
| Native update stage | 10.445390 s | 8.471331 s | −18.90% |
| Complete step | 41.334711 s | 40.738258 s | −1.44% |

The native-stage and complete-step percentages have different denominators. Do not convert the 18.9% local update reduction into an end-to-end training speedup.

## CPU thread screen

The post-2516 screen measured 2, 4, 8, 12, 16, 24 and 32 threads per rank. 12 threads produced the lowest sampled steady step (40.658473 s vs 41.334711 s at 2 threads, about 1.64%). This is a short screen with two steady samples per setting; it is not a production optimum. 32 threads were slower. The overlap experiment also used a fallback 2-thread configuration rather than the 12-thread screen result.

## Native source boundary

The final archive does not include the AVX-512 or CUDA optimizer source or libraries. Historical audit scripts with inline AVX2/AVX-512 code are retained under `historical/embedded_native/` as `ORIGINAL_UNVERIFIED` references only. They are not executed by tests and should not be mistaken for the production kernel.
