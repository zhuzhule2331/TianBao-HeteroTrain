#!/usr/bin/env python3
"""Read-only tensor-level audit of BASE vs FFT2516.

The expected inheritance claim is:
  * all 399 ``llm.*`` tensors changed;
  * all non-``llm.*`` tensors (vpm/apm/tts/resampler/projections) are
    byte-identical to BASE.

The audit hashes every tensor via safetensors without loading the model into a
framework graph.  It also checks changed tensors for NaN/Inf and optionally
re-hashes the shard files.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.core.recorder import file_sha256  # noqa: E402


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def tensor_sha(tensor: torch.Tensor) -> str:
    tensor = tensor.contiguous()
    if tensor.dtype == torch.bfloat16:
        view = tensor.view(torch.uint8).numpy()
    else:
        view = tensor.numpy()
    return hashlib.sha256(memoryview(view).cast("B")).hexdigest()


def nonfinite_counts(tensor: torch.Tensor) -> tuple[int, int]:
    if tensor.dtype == torch.bfloat16:
        unsigned = tensor.view(torch.int16).to(torch.int32) & 0xFFFF
        exponent = (unsigned >> 7) & 0xFF
        mantissa = unsigned & 0x7F
        nonfinite = exponent == 0xFF
        nan = nonfinite & (mantissa != 0)
        inf = nonfinite & (mantissa == 0)
    elif tensor.dtype == torch.float16:
        unsigned = tensor.view(torch.int16).to(torch.int32) & 0xFFFF
        exponent = (unsigned >> 10) & 0x1F
        mantissa = unsigned & 0x3FF
        nonfinite = exponent == 0x1F
        nan = nonfinite & (mantissa != 0)
        inf = nonfinite & (mantissa == 0)
    elif tensor.dtype == torch.float32:
        unsigned = tensor.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        exponent = (unsigned >> 23) & 0xFF
        mantissa = unsigned & 0x7FFFFF
        nonfinite = exponent == 0xFF
        nan = nonfinite & (mantissa != 0)
        inf = nonfinite & (mantissa == 0)
    elif tensor.dtype == torch.float64:
        unsigned = tensor.view(torch.int64).to(torch.uint64)
        exponent = (unsigned >> 52) & 0x7FF
        mantissa = unsigned & 0xFFFFFFFFFFFFF
        nonfinite = exponent == 0x7FF
        nan = nonfinite & (mantissa != 0)
        inf = nonfinite & (mantissa == 0)
    else:
        return 0, 0
    return int(nan.sum().item()), int(inf.sum().item())


class ShardReader:
    def __init__(self, root: Path, weight_map: dict[str, str]):
        self.root = root
        self.weight_map = weight_map
        self.handles: dict[str, Any] = {}

    def tensor(self, key: str) -> torch.Tensor:
        shard = self.weight_map[key]
        if shard not in self.handles:
            self.handles[shard] = safe_open(
                self.root / shard, framework="pt", device="cpu"
            )
        return self.handles[shard].get_tensor(key)

    def close(self) -> None:
        self.handles.clear()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--fft", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--hash-shards", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    base_root = Path(args.base)
    fft_root = Path(args.fft)
    base_index = json.loads((base_root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    fft_index = json.loads((fft_root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    base_map = base_index["weight_map"]
    fft_map = fft_index["weight_map"]
    base_keys = set(base_map)
    fft_keys = set(fft_map)
    shared = sorted(base_keys & fft_keys)
    report = {
        "generated_at": now(),
        "base": str(base_root.resolve()),
        "fft": str(fft_root.resolve()),
        "base_tensor_count": len(base_keys),
        "fft_tensor_count": len(fft_keys),
        "missing_in_fft": sorted(base_keys - fft_keys)[:100],
        "extra_in_fft": sorted(fft_keys - base_keys)[:100],
        "tensor_count_compared": len(shared),
        "by_prefix": {},
        "changed_tensors": 0,
        "unchanged_tensors": 0,
        "non_llm_changed": [],
        "llm_unchanged": [],
        "nonfinite": {},
        "shard_sha256": {},
    }
    expected_report = {}
    export_path = fft_root / "fft_export_report.json"
    if export_path.is_file():
        expected_report = json.loads(export_path.read_text(encoding="utf-8"))
        report["export_report"] = {
            key: expected_report.get(key)
            for key in (
                "status",
                "final_step",
                "updated_tensors",
                "updated_elements",
                "model_load_tested",
                "quality_evaluated",
                "production_promoted",
                "full_corpus_epoch",
                "checkpoint_binary_rehashed",
                "trajectory_equivalence_tested",
            )
        }

    base_reader = ShardReader(base_root, base_map)
    fft_reader = ShardReader(fft_root, fft_map)
    by_prefix: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "changed": 0, "unchanged": 0})
    started = time.time()
    try:
        for index, key in enumerate(shared):
            prefix = key.split(".", 1)[0]
            base_hash = tensor_sha(base_reader.tensor(key))
            fft_tensor = fft_reader.tensor(key)
            fft_hash = tensor_sha(fft_tensor)
            by_prefix[prefix]["count"] += 1
            if base_hash == fft_hash:
                by_prefix[prefix]["unchanged"] += 1
                report["unchanged_tensors"] += 1
                if prefix == "llm" and len(report["llm_unchanged"]) < 50:
                    report["llm_unchanged"].append(key)
            else:
                by_prefix[prefix]["changed"] += 1
                report["changed_tensors"] += 1
                if prefix != "llm" and len(report["non_llm_changed"]) < 100:
                    report["non_llm_changed"].append(key)
                nan, inf = nonfinite_counts(fft_tensor)
                entry = report["nonfinite"].setdefault(
                    prefix, {"tensors": 0, "nan": 0, "inf": 0, "examples": []}
                )
                entry["tensors"] += 1
                entry["nan"] += nan
                entry["inf"] += inf
                if (nan or inf) and len(entry["examples"]) < 20:
                    entry["examples"].append({"key": key, "nan": nan, "inf": inf})
                del fft_tensor
                gc.collect()
            if (index + 1) % args.progress_every == 0:
                print(
                    f"[{now()}] {index + 1}/{len(shared)} tensors; "
                    f"changed={report['changed_tensors']}",
                    flush=True,
                )
    finally:
        base_reader.close()
        fft_reader.close()

    report["by_prefix"] = dict(sorted(by_prefix.items()))
    report["non_llm_all_identical"] = not report["non_llm_changed"]
    report["llm_changed_count"] = report["by_prefix"].get("llm", {}).get("changed", 0)
    report["llm_all_changed"] = (
        report["llm_changed_count"] == report["by_prefix"].get("llm", {}).get("count", 0)
    )
    report["expected_updated_tensors"] = expected_report.get("updated_tensors")
    report["updated_tensor_count_matches"] = (
        report["changed_tensors"] == expected_report.get("updated_tensors")
    )
    report["elapsed_s"] = round(time.time() - started, 2)

    if args.hash_shards:
        shard_report = {}
        for label, root in (("base", base_root), ("fft", fft_root)):
            shard_report[label] = {}
            for shard in sorted(set((base_map if label == "base" else fft_map).values())):
                shard_report[label][shard] = file_sha256(root / shard)
        report["shard_sha256"] = shard_report
        expected_shards = expected_report.get("shard_sha256") or {}
        report["fft_shard_sha256_matches_export"] = all(
            shard_report["fft"].get(name) == expected
            for name, expected in expected_shards.items()
        )
        base_expected = {
            "model-00001-of-00004.safetensors": "30c40b9a10386c1bc404568d8829e5aada2e3501d9de6fb46ff80451aff7e077",
            "model-00002-of-00004.safetensors": "fe0faef420aca8f771bec1f9fcfaae01206c56b8e64e4429a1ff500c962fbf96",
            "model-00003-of-00004.safetensors": "5d0b20153f9bfa88ebcd1cb6bbd5b7cac4c217b3cafb137a291a1b380d8b7821",
            "model-00004-of-00004.safetensors": "f61addf4747c94fedcaee059e5d9918ed15543beec494404139a99f2f86c9b31",
        }
        report["base_shard_sha256_matches_prior_p0d"] = all(
            shard_report["base"].get(name) == expected for name, expected in base_expected.items()
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "compared": report["tensor_count_compared"],
            "changed": report["changed_tensors"],
            "non_llm_all_identical": report["non_llm_all_identical"],
            "llm_all_changed": report["llm_all_changed"],
            "nonfinite": report["nonfinite"],
            "elapsed_s": report["elapsed_s"],
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
