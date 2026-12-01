"""Theoretical static capacity accounting.

The result is a bookkeeping estimate, not a measurement of physical residency.
"""

from __future__ import annotations

from .constants import GIB


def budget(
    parameters: int = 8_189_195_264,
    world_size: int = 2,
    resident_params_per_rank: int = 1_543_571_456,
    context: int = 40_960,
    layers: int = 36,
    kv_heads: int = 8,
    head_dim: int = 128,
    batch: int = 1,
    fp32_master: bool = True,
) -> dict:
    """Return a static state/KV ledger.

    The parameter-state formula assumes BF16 parameters and gradients, FP32
    master weights when enabled, and BF16 AdamW moments. Activations,
    communication buffers, allocator slack, CUDA context, and page-cache
    effects are intentionally excluded.
    """
    if min(parameters, world_size, layers, kv_heads, head_dim, batch) <= 0:
        raise ValueError("dimensions must be positive")
    if context < 0 or resident_params_per_rank < 0:
        raise ValueError("context/resident parameters must be non-negative")
    if resident_params_per_rank > parameters / world_size:
        raise ValueError("resident parameters per rank exceed the global shard bound")

    master_bytes = 4 if fp32_master else 0
    # p, g, m, v (BF16) + optional FP32 master
    param_state_bytes = 8 + master_bytes
    checkpoint_bytes = 6 + master_bytes

    cpu_params = parameters - world_size * resident_params_per_rank
    return {
        "scope": "THEORETICAL_STATIC_ONLY_NOT_PHYSICAL_RESIDENCY",
        "parameters": parameters,
        "world_size": world_size,
        "resident_params_per_rank": resident_params_per_rank,
        "cpu_params": cpu_params,
        "global_with_grad_gib": parameters * param_state_bytes / GIB,
        "cpu_with_grad_gib": (cpu_params * 8 + parameters * master_bytes) / GIB,
        "gpu_per_rank_with_grad_gib": resident_params_per_rank * 8 / GIB,
        "checkpoint_without_grad_gib": parameters * checkpoint_bytes / GIB,
        "kv_cache_global_gib": 2 * layers * kv_heads * head_dim * 2 * context * batch / GIB,
        "excluded": ["activations", "all-gather/reduce-scatter buffers", "allocator slack", "CUDA context"],
    }
