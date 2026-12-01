# Architecture

## Training data path

```mermaid
flowchart LR
  P[Supervised-token plan] --> S[FSDP2 sharding]
  S --> R0[Rank 0]
  S --> R1[Rank 1]
  R0 <-->|All-Gather<br/>Reduce-Scatter| R1
  R0 --> F0[Forward<br/>SDPA + checkpointing]
  R1 --> F1[Forward<br/>SDPA + checkpointing]
  F0 --> B0[Backward<br/>BF16 grads]
  F1 --> B1[Backward<br/>BF16 grads]
  B0 --> O0[Hybrid AdamW<br/>CPU master + BF16 moments]
  B1 --> O1[Hybrid AdamW<br/>CPU master + BF16 moments]
  O0 --> C[TT_RAW_V1 commit]
  O1 --> C
```

## Placement

| Item | Value |
|---|---|
| World size | 2 |
| Language parameters | 8,189,195,264 |
| Local parameters / rank | 4,094,597,632 |
| CPU-resident parameters / rank | 2,551,026,176 |
| CUDA-resident parameters / rank | 1,543,571,456 |
| Resident layers | 16 |
| FSDP2 offload | pageable CPU memory; `pin_memory=False` |
| Attention | SDPA |
| Activation checkpointing | non-reentrant |

The two GPU-resident layer sets are **FSDP shards**, not pipeline stages. The system uses NCCL shared-memory transport because direct P2P is unavailable. No RDMA or NVLink path is claimed.

## Update path

The Python optimizer wrapper dispatches to native CPU/CUDA paths through a ctypes ABI. The final archive preserves wrapper and validation/audit code but not the native library source. The public design record therefore covers:

- parameter/master/moment data layout;
- serial and overlap scheduling;
- stochastic-rounding moment update semantics;
- rank-local fault behavior and checkpoint binding.

It does not claim that the native kernels can be rebuilt from this repository.

## Evaluation

The 40K experiment uses 18/18 split layers for a single request. The 189-case short evaluation uses two independent DP replicas. These are different topologies:

- split-layer inference: one request, layer subsets on each GPU;
- DP evaluation: two model replicas, independent cases.

Do not describe either as training Context Parallel or Tensor Parallel.
