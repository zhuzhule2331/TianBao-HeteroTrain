# Communication

## FSDP2 path

The training process uses FSDP2 with a two-rank device mesh. Parameter shards participate in:

- All-Gather before computation;
- Reduce-Scatter for gradients;
- collective binding of checkpoint commit and recovery decisions.

GPU-resident layers are sharded across ranks; they are not assigned as pipeline stages.

## No-P2P environment

The host has two RTX 3090 GPUs and no usable direct P2P path. The historical configuration uses NCCL shared-memory transport (SHM) with 4 channels, an 8 MiB buffer and loopback. This is a correctness-first path for a single node, not a bandwidth-optimized fabric.

Do not describe the system as using:

- NVLink;
- RDMA / InfiniBand / RoCE;
- GPUDirect RDMA;
- NCCL P2P;
- multi-node training.

The project measured and reported the constraint rather than silently assuming hardware the machine did not have.

## Topology distinctions

| Experiment | Topology | Meaning |
|---|---|---|
| FSDP2 SFT | 2-rank sharded data parallel | training |
| 40K inference | 18/18 split layers, one request | capacity |
| 189-case DP eval | 2 independent replicas | evaluation |

These are not interchangeable. In particular, split-layer inference is not Tensor Parallel training or Context Parallel training.
