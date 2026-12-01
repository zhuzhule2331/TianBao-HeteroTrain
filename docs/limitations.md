# Limitations

## Do not claim

- full multimodal training of MiniCPM-o 4.5;
- a full-corpus epoch;
- production model promotion;
- real 32K/40K continuous training;
- 40K training success;
- Chunked MLP GPU validation;
- Context Parallel or Tensor Parallel;
- RDMA/NCCL P2P optimization;
- standard FP32 AdamW equivalence;
- bitwise-equivalent resume;
- all experiments passing;
- native CUDA/C++ source reproducibility;
- end-to-end 11× or 19% training speedup.

## Must retain qualifiers

| Number | Required qualifier |
|---|---|
| 141.653759→265.394299 input tok/s | H; historical fixed-sample 8K ABBA; 16,371 inputs / 17 targets |
| 32K, 194.569906 s | synthetic one-step; P10 BF16 + activation offload; optimizer reset |
| 336.824955 input tok/s | synthetic 32K input-token rate, not real-corpus throughput |
| 14.410 / 20.725 GiB | PyTorch allocated/reserved; physical residency not proven |
| 40K, 5.625 GiB KV | synthetic split-layer inference capacity; not training/TP/CP |
| 1.914873× | 189 short cases, DP1→DP2; not training speedup |
| 12 threads, 40.658 s | short screen; not production optimum |
| 18.90% native update | native stage only; full step 1.44%; not 18.9% training speedup |
| Step 2516 / 76.27 GiB | language backbone only; state size; not weights distributed |

## Data and quality

The corpus is existing AI-assisted research material, not a claim of human-authored or license-cleared public data. Final quality is experimental and lacks a complete BASE/QLoRA human comparison. `production_promoted=false`.

## Engineering scope

The system is a single-node research trainer, not a portable engine. The public code is CPU-only inspection and educational tooling. It does not start, resume, kill, or publish training jobs.
