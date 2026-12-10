#!/usr/bin/env python3
"""Merge the frozen P0B registry with fresh V3 validation and P1 selection."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DATASET_MAP = {
    "ShareGPT": ["text/ShareGPT"],
    "LongBench": ["text/LongBench"],
    "LongBench_v2": ["text/LongBench_v2"],
    "IFEval": ["text/IFEval"],
    "FollowBench": ["text/FollowBench"],
    "GSM8K": ["text/GSM8K"],
    "CEval": ["text/CEval"],
    "CMMLU": ["text/CMMLU"],
    "BFCL": ["agent/BFCL"],
    "tau2-bench": ["agent/tau2_bench"],
    "LoCoMo": ["memory/LoCoMo"],
    "LongMemEval": ["memory/LongMemEval"],
    "ChartQA": ["image/ChartQA"],
    "TextVQA": ["image/TextVQA"],
    "DocVQA": ["image/DocVQA"],
    "InfographicVQA": [],
    "OCRBench": ["image/OCRBench"],
    "OCRBench_v2": ["image/OCRBench_v2"],
    "AISHELL1_test": ["audio/AISHELL1_test"],
    "FLEURS_zh": ["audio/FLEURS_zh_en"],
    "FLEURS_en": ["audio/FLEURS_zh_en"],
    "VoiceBench/sd-qa": ["audio/VoiceBench"],
    "VoiceBench/wildvoice": ["audio/VoiceBench"],
    "ESC50": ["audio/ESC50"],
    "MMAU_test_mini": ["audio/MMAU_test_mini"],
    "FullDuplexBench": ["duplex/FullDuplexBench"],
    "AVQA": ["video/AVQA", "video/AVQA_videos"],
    "Egocentric_sample": ["video/Egocentric_sample"],
    "MVBench": ["video/MVBench"],
    "StreamingBench": ["video/StreamingBench"],
    "Video-MME": ["video/Video-MME"],
    "MiniCPM_official_assets": ["video/MiniCPM_official_assets"],
    "TianBao-Local": ["local/real_text_corpus"],
    "TianBao-Persona-Heldout": ["local/latest_model_heldout"],
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-registry", required=True)
    parser.add_argument("--manifest-validation", required=True)
    parser.add_argument("--p1-summary", required=True)
    parser.add_argument("--overlap-results", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    prior = json.loads(Path(args.prior_registry).read_text(encoding="utf-8"))
    validation = json.loads(Path(args.manifest_validation).read_text(encoding="utf-8"))
    p1 = json.loads(Path(args.p1_summary).read_text(encoding="utf-8"))
    overlap = None
    if args.overlap_results and Path(args.overlap_results).is_file():
        overlap = json.loads(Path(args.overlap_results).read_text(encoding="utf-8"))

    # Fresh validation counts by dataset.
    fresh: dict[str, Counter[str]] = defaultdict(Counter)
    for file_info in validation.get("files", {}).values():
        for dataset, counts in (file_info.get("datasets") or {}).items():
            fresh[dataset].update(counts if isinstance(counts, dict) else {})

    # P1 selection counts by dataset.
    p1_counts: Counter[str] = Counter()
    for suite in (p1.get("suites") or {}).values():
        for dataset, info in (suite.get("per_dataset") or {}).items():
            p1_counts[dataset] += int(info.get("selected") or 0)
    # p1_real_context and holdout are separate.
    for suite_name in ("p1_real_context", "p1_holdout"):
        info = p1.get("suites", {}).get(suite_name)
        if info and suite_name == "p1_holdout":
            for dataset, count in (info.get("datasets") or {}).items():
                p1_counts[dataset] += int(count or 0)

    status_overrides = {
        "agent/BFCL": (
            "PARTIAL_READY",
            "19 chatable rows in the frozen manifest have empty prompts and no media; 481 usable.",
        ),
        "text/LongBench_v2": (
            "PARTIAL_READY",
            "Data ready, but 0/300 quality rows fit 4096 with default output; needs higher context or SKIPPED_CAPACITY.",
        ),
        "audio/AISHELL1_test": (
            "READY_WITH_P1_GAP",
            "Full test has 7,176 rows; the frozen manifest has 200; P1 target 500 has a 300-row gap.",
        ),
        "duplex/FullDuplexBench": (
            "READY_DATA_RUNTIME_UNVERIFIED",
            "890 sessions; native duplex is not runtime-tested on this host.",
        ),
        "video/AVQA": (
            "PARTIAL_READY",
            "Core 100 are all Both modality; V/A ablation only with the 14-row probe.",
        ),
        "tianbao_bench": (
            "BLOCKED",
            "Only 66 local cases (12 heldout + 54 mock) vs 1,500 target; no fabrication.",
        ),
    }
    out_datasets = []
    for entry in prior.get("datasets", []):
        name = entry.get("dataset")
        matches = [d for d, mapped in DATASET_MAP.items() if name in mapped]
        fresh_counts = Counter()
        for dataset in matches:
            fresh_counts.update(fresh.get(dataset, {}))
        selected = sum(p1_counts.get(dataset, 0) for dataset in matches)
        status = (entry.get("audit") or {}).get("audit_status", "UNKNOWN")
        failures = sum(v for k, v in fresh_counts.items() if k.endswith("_failures"))
        if matches and failures:
            status = "PARTIAL_READY" if status == "READY" else status
        entry = dict(entry)
        entry["v3"] = {
            "manifest_datasets": matches,
            "fresh_media_rows": sum(v for k, v in fresh_counts.items() if k == "media_rows"),
            "fresh_failures": failures,
            "fresh_counts": dict(fresh_counts),
            "p1_selected": selected,
            "status_after_fresh_validation": status,
        }
        if name in status_overrides:
            override_status, override_note = status_overrides[name]
            entry["v3"]["status_after_fresh_validation"] = override_status
            entry["v3"]["note"] = override_note
        out_datasets.append(entry)

    # Add datasets present in manifests but absent from the prior registry.
    known = {entry.get("dataset") for entry in out_datasets}
    for mapping_name, mapped in DATASET_MAP.items():
        if not mapped and mapping_name in fresh:
            out_datasets.append(
                {
                    "dataset": mapping_name,
                    "status": "SUCCESS",
                    "scope": "MANIFEST",
                    "audit": {"audit_status": "READY", "available_samples": fresh[mapping_name].get("rows", 0)},
                    "v3": {
                        "manifest_datasets": [mapping_name],
                        "fresh_media_rows": fresh[mapping_name].get("media_rows", 0),
                        "fresh_failures": sum(v for k, v in fresh[mapping_name].items() if k.endswith("_failures")),
                        "fresh_counts": dict(fresh[mapping_name]),
                        "p1_selected": p1_counts.get(mapping_name, 0),
                        "status_after_fresh_validation": "READY",
                    },
                    "note": "Added because the V3 manifest contains this dataset but the prior P0B registry did not.",
                }
            )

    result = {
        "protocol": "omnieval-v3",
        "generated_at": "2026-12-06",
        "source_audit_id": prior.get("audit_id"),
        "source_manifest_version": "v20261205_p0b",
        "fresh_validation": {
            "total_rows": validation.get("total_rows"),
            "total_media_rows": validation.get("total_media_rows"),
            "total_decoded_or_probed": validation.get("total_decoded_or_probed"),
            "total_failures": validation.get("total_failures"),
            "failures_file": validation.get("failures_file"),
        },
        "p1_selection": {
            "seed": p1.get("seed"),
            "suites": {name: info.get("rows") for name, info in (p1.get("suites") or {}).items()},
        },
        "overlap": None
        if overlap is None
        else {
            "exact_matches": overlap.get("exact_matches"),
            "near_matches": overlap.get("near_matches_jaccard_ge_0.8"),
            "exact_by_manifest": overlap.get("exact_by_manifest"),
            "near_by_manifest": overlap.get("near_by_manifest"),
        },
        "datasets": out_datasets,
        "blocked": [
            {"dataset": "duplex/FullDuplexBench_v3", "status": "BLOCKED", "reason": "Google Drive unreachable during download."},
            {"dataset": "duplex/CANDOR", "status": "BLOCKED", "reason": "License acceptance required."},
            {"dataset": "video/Charades", "status": "BLOCKED", "reason": "Annotations only; videos not downloaded."},
            {"dataset": "tianbao_bench", "status": "BLOCKED", "reason": "Only 66 local cases; no 1500 independent cases."},
        ],
        "rules": [
            "download_success != READY until decoded/probed and manifest-validated",
            "training_overlap=unknown is not a no-leakage claim",
            "local subset scores must be labelled as such",
        ],
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out} with {len(out_datasets)} dataset entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
