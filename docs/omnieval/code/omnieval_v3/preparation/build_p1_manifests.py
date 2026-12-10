#!/usr/bin/env python3
"""Build deterministic P1 execution manifests from the frozen P0C manifests.

The source manifests are never modified.  Selection is stratified by task type
where possible, fixed at seed 42, and recorded with source line numbers so a
case can be traced back to the original row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.core.manifest import iter_jsonl  # noqa: E402

SEED = 42
CONTEXTS = [2048, 4096, 8192, 16384, 24576, 32768, 40960]
DEFAULT_MAX_NEW = {
    "LongBench": 128,
    "LongBench_v2": 64,
    "IFEval": 256,
    "FollowBench": 256,
    "GSM8K": 256,
    "CEval": 64,
    "CMMLU": 64,
    "ShareGPT": 256,
    "TianBao-Local": 256,
    "BFCL": 256,
    "tau2-bench": 512,
    "LoCoMo": 256,
    "LongMemEval": 256,
    "TianBao-Persona-Heldout": 256,
}

BUDGETS: dict[str, dict[str, int]] = {
    "text_performance.jsonl": {"ShareGPT": 500},
    "text_quality.jsonl": {
        "LongBench": 500,
        "LongBench_v2": 100,
        "IFEval": 541,
        "FollowBench": 200,
        "GSM8K": 500,
        "CEval": 500,
        "CMMLU": 500,
    },
    "image_real.jsonl": {
        "TextVQA": 500,
        "DocVQA": 500,
        "InfographicVQA": 500,
        "OCRBench": 1000,
        "OCRBench_v2": 500,
    },
    "chartqa_test.jsonl": {"ChartQA": 2500},
    "audio_real.jsonl": {
        "AISHELL1_test": 500,
        "FLEURS_zh": 100,
        "FLEURS_en": 100,
        "VoiceBench/sd-qa": 200,
        "VoiceBench/wildvoice": 200,
        "ESC50": 100,
        "MMAU_test_mini": 200,
    },
    "video_real.jsonl": {
        "AVQA": 100,
        "Egocentric_sample": 19,
        "MVBench": 200,
        "StreamingBench": 300,
        "Video-MME": 90,
        "MiniCPM_official_assets": 7,
    },
    "duplex_sessions.jsonl": {"FullDuplexBench": 100},
    "agent_heldout.jsonl": {
        "BFCL": 300,
        "tau2-bench": 50,
        "LoCoMo": 200,
        "LongMemEval": 200,
        "TianBao-Persona-Heldout": 12,
    },
    "text_real.jsonl": {"TianBao-Local": 324},
}

SUITE_NAMES = {
    "text_performance.jsonl": "p1_text_performance",
    "text_quality.jsonl": "p1_text_quality",
    "image_real.jsonl": "p1_image",
    "chartqa_test.jsonl": "p1_image_chartqa",
    "audio_real.jsonl": "p1_audio",
    "video_real.jsonl": "p1_video",
    "duplex_sessions.jsonl": "p1_duplex",
    "agent_heldout.jsonl": "p1_agent",
    "text_real.jsonl": "p1_text_real_diagnostic",
}


def stratified_sample(items: list[dict[str, Any]], key: str, k: int, seed: int = SEED) -> list[dict[str, Any]]:
    """Deterministic proportional stratified sample with largest-remainder allocation."""
    if k >= len(items):
        return sorted(items, key=lambda item: item["sample_id"])
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        groups[str(item.get(key) or "unknown")].append(item)
    total = len(items)
    quotas = {}
    remainders = []
    for name, members in groups.items():
        exact = k * len(members) / total
        base = math.floor(exact)
        quotas[name] = base
        remainders.append((exact - base, name))
    remaining = k - sum(quotas.values())
    for _, name in sorted(remainders, reverse=True)[:remaining]:
        quotas[name] += 1
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for name in sorted(groups):
        members = sorted(groups[name], key=lambda item: item["sample_id"])
        take = min(quotas.get(name, 0), len(members))
        selected.extend(rng.sample(members, take))
    # If rounding removed too many, fill deterministically from the full pool.
    if len(selected) < k:
        chosen = {item["sample_id"] for item in selected}
        pool = sorted((item for item in items if item["sample_id"] not in chosen), key=lambda item: item["sample_id"])
        selected.extend(rng.sample(pool, min(k - len(selected), len(pool))))
    return sorted(selected, key=lambda item: item["sample_id"])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_lengths(path: Path) -> dict[str, dict[str, Any]]:
    lengths: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                lengths[row["sample_id"]] = row
    return lengths


def metadata_for(manifest_path: Path, lengths: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with manifest_path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            length = lengths.get(row.get("sample_id"), {})
            messages = row.get("messages") or []
            has_media = bool(row.get("media_paths") or row.get("media_locator"))
            usable = bool(messages or has_media or row.get("question"))
            if not messages and not has_media and not row.get("question"):
                usable = False
            if length and length.get("usable") is False:
                usable = False
            items.append(
                {
                    "sample_id": row.get("sample_id"),
                    "dataset": row.get("dataset"),
                    "task_type": row.get("task_type"),
                    "split": row.get("split"),
                    "validation_status": row.get("validation_status"),
                    "training_overlap": row.get("training_overlap"),
                    "modality": "+".join(row.get("modality") or []),
                    "input_tokens": length.get("input_tokens"),
                    "output_tokens": length.get("output_tokens"),
                    "fits_context": length.get("fits_context"),
                    "usable": usable,
                    "source_line": line_no,
                }
            )
    return items


def write_selected(
    manifest_path: Path,
    selected: list[dict[str, Any]],
    output_path: Path,
    suite: str,
    role: str,
) -> int:
    wanted = {item["sample_id"]: item for item in selected}
    written = 0
    with output_path.open("w", encoding="utf-8") as output:
        for line_no, line in enumerate(manifest_path.open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("sample_id") not in wanted:
                continue
            meta = wanted[row["sample_id"]]
            row = dict(row)
            row["p1_suite"] = suite
            row["p1_role"] = role
            row["p1_source_manifest"] = str(manifest_path)
            row["p1_source_line"] = line_no
            row["p1_input_tokens"] = meta.get("input_tokens")
            row["p1_output_tokens"] = meta.get("output_tokens")
            row["p1_default_max_new_tokens"] = DEFAULT_MAX_NEW.get(str(row.get("dataset")), 256)
            row["p1_executable"] = {
                str(ctx): bool((meta.get("fits_context") or {}).get(str(ctx), False)) for ctx in CONTEXTS
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--token-lengths", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--budgets", default=None, help="optional JSON budget override")
    parser.add_argument(
        "--override-manifest",
        action="append",
        default=[],
        help="name=path override, e.g. image_real.jsonl=omnieval_v3/manifests/image_real_v3.jsonl",
    )
    parser.add_argument(
        "--overlap-flags",
        default=None,
        help="overlap_flags.jsonl; non-text_real exact/near candidates are excluded from P1 quality",
    )
    args = parser.parse_args()
    overrides = {}
    for item in args.override_manifest:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"invalid --override-manifest {item!r}; expected name=path")
        overrides[name] = Path(path)
    excluded_samples: dict[str, dict[str, Any]] = {}
    if args.overlap_flags:
        flags_path = Path(args.overlap_flags)
        if flags_path.is_file():
            with flags_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    flag = json.loads(line)
                    if (
                        (flag.get("exact_match") or flag.get("near_match"))
                        and flag.get("manifest") != "text_real.jsonl"
                    ):
                        excluded_samples[str(flag["sample_id"])] = flag

    manifest_dir = Path(args.manifest_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths = load_lengths(Path(args.token_lengths))
    budgets = BUDGETS
    if args.budgets:
        budgets = json.loads(Path(args.budgets).read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "seed": SEED,
        "manifest_dir": str(manifest_dir.resolve()),
        "token_lengths": str(Path(args.token_lengths).resolve()),
        "suites": {},
        "gaps": {},
    }
    all_selected_ids: set[str] = set()

    for manifest_name, dataset_budgets in budgets.items():
        manifest_path = overrides.get(manifest_name, manifest_dir / manifest_name)
        if not manifest_path.is_file():
            summary["gaps"][manifest_name] = "missing source manifest"
            continue
        suite = SUITE_NAMES[manifest_name]
        items = metadata_for(manifest_path, lengths)
        selected: list[dict[str, Any]] = []
        per_dataset: dict[str, Any] = {}
        for dataset, budget in dataset_budgets.items():
            all_pool = [item for item in items if str(item.get("dataset")) == dataset]
            pool = [
                item
                for item in all_pool
                if item.get("usable") and str(item.get("sample_id")) not in excluded_samples
            ]
            preferred = [
                item for item in pool if (item.get("fits_context") or {}).get("4096") is True
            ]
            if preferred:
                if len(preferred) >= budget:
                    chosen = stratified_sample(preferred, "task_type", budget)
                else:
                    preferred_ids = {item["sample_id"] for item in preferred}
                    remainder = [item for item in pool if item["sample_id"] not in preferred_ids]
                    chosen = list(preferred) + stratified_sample(
                        remainder, "task_type", budget - len(preferred)
                    )
            else:
                chosen = stratified_sample(pool, "task_type", budget)
            selected.extend(chosen)
            per_dataset[dataset] = {
                "available": len(pool),
                "available_including_invalid": len(all_pool),
                "invalid_rows": len(all_pool) - len(pool),
                "executable_at_4096": len(preferred)
                if any(item.get("input_tokens") is not None for item in pool)
                else None,
                "target": budget,
                "selected": len(chosen),
                "selected_executable_at_4096": (
                    sum(
                        1
                        for item in chosen
                        if (item.get("fits_context") or {}).get("4096") is True
                    )
                    if any(item.get("input_tokens") is not None for item in pool)
                    else None
                ),
                "gap": max(0, budget - len(pool)),
                "selected_ids": [item["sample_id"] for item in chosen],
            }
        # Add any dataset present in the source but not budgeted, as a recorded gap.
        present = Counter(str(item.get("dataset")) for item in items)
        for dataset, count in sorted(present.items()):
            if dataset not in dataset_budgets:
                per_dataset[dataset] = {
                    "available": count,
                    "target": 0,
                    "selected": 0,
                    "gap": 0,
                    "note": "present but not included in P1 budget",
                }
        role = "performance" if "performance" in manifest_name else (
            "diagnostic" if "text_real" in manifest_name else "quality"
        )
        output_path = out_dir / f"{suite}.jsonl"
        written = write_selected(manifest_path, selected, output_path, suite, role)
        summary["suites"][suite] = {
            "source_manifest": str(manifest_path.resolve()),
            "output_manifest": str(output_path.resolve()),
            "rows": written,
            "role": role,
            "per_dataset": per_dataset,
            "sha256": sha256_file(output_path),
        }
        all_selected_ids.update(item["sample_id"] for item in selected)
        print(f"{suite}: {written} rows -> {output_path}", flush=True)

    # Real-context subset: LongBench/LongBench_v2 rows that fit 4096 with 128 new tokens.
    context_rows: list[dict[str, Any]] = []
    context_manifest = manifest_dir / "text_context.jsonl"
    if context_manifest.is_file():
        for item in metadata_for(context_manifest, lengths):
            fits = (item.get("fits_context") or {}).get("4096")
            if fits:
                context_rows.append(item)
        selected_context = stratified_sample(context_rows, "task_type", 300)
        # This selection is written from source text_context, not text_quality.
        context_out = out_dir / "p1_real_context.jsonl"
        written = write_selected(context_manifest, selected_context, context_out, "p1_real_context", "context")
        summary["suites"]["p1_real_context"] = {
            "source_manifest": str(context_manifest.resolve()),
            "output_manifest": str(context_out.resolve()),
            "rows": written,
            "role": "context",
            "available_fit_4096": len(context_rows),
            "target": 300,
            "sha256": sha256_file(context_out),
            "note": "Only rows whose prompt + 128 new tokens fit 4096; longer rows are capacity probes, not quality runs.",
        }
        print(f"p1_real_context: {written} rows -> {context_out}", flush=True)

    # Holdout file: only explicit training_overlap=false local rows.
    holdout_rows: list[dict[str, Any]] = []
    for manifest_name in ("agent_heldout.jsonl", "text_real.jsonl"):
        path = manifest_dir / manifest_name
        if not path.is_file():
            continue
        for item in metadata_for(path, lengths):
            if item.get("training_overlap") is False and item.get("split") == "heldout":
                holdout_rows.append(item)
    if holdout_rows:
        # Write from the two source files, preserving provenance.
        holdout_out = out_dir / "p1_holdout.jsonl"
        by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in holdout_rows:
            by_source[str(item.get("dataset"))].append(item)
        with holdout_out.open("w", encoding="utf-8") as output:
            for manifest_name in ("agent_heldout.jsonl", "text_real.jsonl"):
                path = manifest_dir / manifest_name
                if not path.is_file():
                    continue
                wanted = {item["sample_id"] for item in holdout_rows}
                for line_no, line in enumerate(path.open(encoding="utf-8"), 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("sample_id") not in wanted or row.get("split") != "heldout":
                        continue
                    row = dict(row)
                    row["p1_suite"] = "p1_holdout"
                    row["p1_role"] = "heldout"
                    row["p1_source_manifest"] = str(path)
                    row["p1_source_line"] = line_no
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary["suites"]["p1_holdout"] = {
            "source_manifest": "agent_heldout.jsonl + text_real.jsonl",
            "output_manifest": str(holdout_out.resolve()),
            "rows": sum(len(v) for v in by_source.values()),
            "role": "heldout",
            "datasets": {k: len(v) for k, v in by_source.items()},
            "sha256": sha256_file(holdout_out),
            "note": "Explicit training_overlap=false only; standard benchmarks with unknown provenance are not relabelled heldout.",
        }

    summary["excluded_overlap_candidates"] = [
        {
            "sample_id": sample_id,
            "manifest": flag.get("manifest"),
            "dataset": flag.get("dataset"),
            "exact_match": bool(flag.get("exact_match")),
            "near_match": bool(flag.get("near_match")),
            "max_jaccard": flag.get("max_jaccard"),
            "reason": "non-text_real admitted-pool exact/near overlap; excluded from P1 main quality, retained in the leakage report",
        }
        for sample_id, flag in sorted(excluded_samples.items())
    ]
    summary["selected_unique_ids"] = len(all_selected_ids)
    summary["tianbao_bench"] = {
        "target_total": 1500,
        "available_local": 66,
        "available_breakdown": {"persona_heldout": 12, "agent_mock_preview": 54},
        "gap": 1434,
        "status": "BLOCKED_NO_NEW_INDEPENDENT_TASKS",
    }
    summary_path = out_dir / "p1_selection_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
