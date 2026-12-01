# Memory Model

## Static accounting

The public `budget()` function models BF16 parameters, BF16 gradients, optional FP32 master weights and BF16 AdamW moments.

| State | Bytes/parameter | Global GiB |
|---|---:|---:|
| BF16 weights + gradients | 4 | 30.508 |
| FP32 master | 4 | 30.508 |
| BF16 m + v | 4 | 30.508 |
| With gradients | 12 | 91.523 |
| Checkpoint without gradients | 10 | 76.268 |

At P16, the per-rank split is 4,094,597,632 local parameters:

- CPU: 2,551,026,176;
- CUDA: 1,543,571,456.

The static CPU-with-gradient estimate is about 68.520 GiB; each GPU's resident state with gradients is about 11.501 GiB. These numbers are arithmetic from the frozen placement, not a memory profiler trace.

## Excluded from the static budget

- activations;
- All-Gather / Reduce-Scatter communication buffers;
- allocator fragmentation and reserved-but-unused memory;
- CUDA context, libraries, and graph pools;
- page cache, swap behavior, and driver residency.

`allocated` and `reserved` values in the evidence are PyTorch allocator statistics. They do not prove physical GPU residency or absence of paging. The project keeps `physical_residency_proven=false` wherever that distinction matters.

## KV ledger

The 40K split-layer inference experiment reports:

- context 40,960; prompt 40,952; 8 decode steps;
- 3,019,898,880 bytes of cache per GPU;
- 5.625 GiB total BF16 KV cache;
- prefill 44.537730 s; decode 1.897197 s; wall 66.212388 s.

This is capacity evidence, not a throughput guarantee at arbitrary context or batch.
