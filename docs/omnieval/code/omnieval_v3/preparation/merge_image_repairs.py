#!/usr/bin/env python3
"""Merge per-dataset locator repairs into a derived image manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.core.manifest import iter_jsonl  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--repair-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    repairs: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted(Path(args.repair_dir).glob("image_repair_*.jsonl")):
        dataset = path.stem.removeprefix("image_repair_")
        if dataset == "ChartQA":
            continue
        repairs[dataset] = {str(row["sample_id"]): row for row in iter_jsonl(path)}
    counts: Counter[str] = Counter()
    rows_out = []
    for row in iter_jsonl(args.source_manifest):
        dataset = str(row.get("dataset"))
        sample_id = str(row.get("sample_id"))
        if dataset in repairs and sample_id in repairs[dataset]:
            repaired = repairs[dataset][sample_id]
            rows_out.append(repaired)
            counts["repaired_rows"] += 1
            counts[f"repaired_{dataset}"] += 1
        else:
            rows_out.append(row)
            counts["unchanged_rows"] += 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "source_manifest": str(Path(args.source_manifest).resolve()),
        "out_manifest": str(out.resolve()),
        "sha256": sha256_file(out),
        "rows": len(rows_out),
        "counts": dict(counts),
        "repair_reports": {
            dataset: str((Path(args.repair_dir) / f"image_repair_{dataset}.json").resolve())
            for dataset in repairs
        },
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
