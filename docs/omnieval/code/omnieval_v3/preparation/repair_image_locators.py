#!/usr/bin/env python3
"""Repair image Parquet locators in a derived V3 manifest.

The frozen P0C image manifests used a dataset-global row index but wrote it as
a per-file ``#row=`` locator.  For multi-shard datasets this points past the
end of the named shard (884 selected rows in the audited subset).  This script
maps each global index to the correct (file, local_row), verifies the decoded
image SHA256 against the manifest's recorded hash, and writes a derived
manifest.  The frozen source manifest is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.core.manifest import MediaResolver, iter_jsonl  # noqa: E402

PATTERNS = {
    "ChartQA": "image/ChartQA/data/*.parquet",
    "TextVQA": "image/TextVQA/data/*.parquet",
    "DocVQA": "image/DocVQA/DocVQA/*.parquet",
    "InfographicVQA": "image/DocVQA/InfographicVQA/*.parquet",
    "OCRBench": "image/OCRBench/data/*.parquet",
    "OCRBench_v2": "image/OCRBench_v2/data/*.parquet",
}
IDX_RE = re.compile(r"_(\d{6})$")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def build_maps(root: Path) -> dict[str, list[tuple[str, int, int]]]:
    maps: dict[str, list[tuple[str, int, int]]] = {}
    for dataset, pattern in PATTERNS.items():
        entries = []
        start = 0
        for path in sorted(root.glob(pattern)):
            count = pq.ParquetFile(path).metadata.num_rows
            entries.append((str(path.relative_to(root)), start, count))
            start += count
        maps[dataset] = entries
    return maps


def locate(index: int, entries: list[tuple[str, int, int]]) -> tuple[str, int] | None:
    for relative, start, count in entries:
        if start <= index < start + count:
            return relative, index - start
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    root = Path(args.data_root)
    maps = build_maps(root)
    if args.dataset not in maps:
        raise SystemExit(f"unknown dataset {args.dataset}")
    entries = maps[args.dataset]
    resolver = MediaResolver(root)
    counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    rows_out: list[dict[str, Any]] = []
    try:
        for row in iter_jsonl(args.source_manifest):
            if row.get("dataset") != args.dataset:
                rows_out.append(row)
                continue
            counts["rows"] += 1
            sample_id = str(row.get("sample_id"))
            match = IDX_RE.search(sample_id)
            if not match:
                counts["unparsed_id"] += 1
                rows_out.append(row)
                continue
            index = int(match.group(1))
            located = locate(index, entries)
            if located is None:
                counts["index_out_of_range"] += 1
                row = dict(row)
                row["validation_status"] = "NEEDS_PROCESSING"
                row["v3_locator_repair"] = {"error": "global index out of range", "index": index}
                rows_out.append(row)
                continue
            relative, local = located
            source_path = str(row.get("source_path") or "")
            if source_path and source_path != relative:
                counts["source_path_mismatch"] += 1
                row = dict(row)
                row["validation_status"] = "NEEDS_PROCESSING"
                row["v3_locator_repair"] = {
                    "error": "source_path does not match cumulative file map",
                    "index": index,
                    "mapped_file": relative,
                    "source_path": source_path,
                }
                rows_out.append(row)
                continue
            new_locator = f"parquet:{relative}#row={local}"
            expected = row.get("image_sha256")
            try:
                sample = {"modality": ["image"], "media_locator": new_locator}
                raw = resolver.resolve(sample, decode_image=False)[0]
                actual = sha256_bytes(raw)
            except Exception as exc:
                counts["resolve_error"] += 1
                row = dict(row)
                row["validation_status"] = "NEEDS_PROCESSING"
                row["v3_locator_repair"] = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "index": index,
                    "mapped_file": relative,
                    "local_row": local,
                }
                rows_out.append(row)
                continue
            verified = bool(expected) and actual == expected
            if verified:
                counts["verified"] += 1
            else:
                counts["hash_mismatch"] += 1
            if not verified and len(examples) < 20:
                examples.append(
                    {
                        "sample_id": sample_id,
                        "index": index,
                        "mapped_file": relative,
                        "local_row": local,
                        "expected_sha256": expected,
                        "actual_sha256": actual,
                    }
                )
            row = dict(row)
            old_locator = row.get("media_locator")
            row["media_locator"] = new_locator
            row["v3_locator_repair"] = {
                "old_locator": old_locator,
                "new_locator": new_locator,
                "global_index": index,
                "verified_image_sha256": verified,
            }
            if not verified:
                row["validation_status"] = "NEEDS_PROCESSING"
            rows_out.append(row)
    finally:
        resolver.close()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "dataset": args.dataset,
        "source_manifest": str(Path(args.source_manifest).resolve()),
        "out_manifest": str(Path(args.out).resolve()),
        "map": [{"file": file, "start": start, "rows": count} for file, start, count in entries],
        "counts": dict(counts),
        "examples": examples,
        "note": "Only derived manifest changed; the frozen source and Parquet files are untouched.",
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))
    return 0 if counts["hash_mismatch"] == 0 and counts["source_path_mismatch"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
