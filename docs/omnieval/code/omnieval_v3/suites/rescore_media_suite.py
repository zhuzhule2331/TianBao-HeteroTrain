#!/usr/bin/env python3
"""Re-score saved media outputs with the frozen answer-extraction rule.

The model often emits a short reasoning paragraph ending in "Answer: X".
Strict ANLS/relaxed accuracy on the whole paragraph unfairly marks X wrong.
This script keeps the raw output and the original score, then adds a second
score computed on the final answer span (text after the last Answer:/答案:
marker, else the last non-empty line).  No GPU request is repeated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.suites.formal_common import (  # noqa: E402
    score_media_row_extracted,
    summarize,
    write_markdown_table,
    write_summary,
)


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return mapping
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            mapping[str(row.get("sample_id"))] = row
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label", default="media")
    args = parser.parse_args()

    raw_path = Path(args.raw)
    manifest = load_manifest(Path(args.manifest))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    changed = 0
    for line in raw_path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        source = manifest.get(str(record.get("sample_id")), {})
        expected = record.get("expected_answer_used")
        if expected is None:
            expected = source.get("expected_answer")
        row = {
            "dataset": record.get("dataset"),
            "task_type": record.get("task_type"),
            "expected_answer": expected,
            "options": record.get("options") if record.get("options") is not None else source.get("options"),
        }
        if record.get("status") == "OK" and record.get("dataset") in {"DocVQA", "InfographicVQA", "ChartQA"}:
            record["score_strict_full_output"] = record.get("score")
            record["score"] = score_media_row_extracted(row, record.get("scored_output") or record.get("output") or "")
            changed += 1
        records.append(record)

    rescored_path = out / "raw_outputs_rescored.jsonl"
    with rescored_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "source_raw": str(raw_path),
        "manifest": str(args.manifest),
        "rescored_rows": changed,
        "rule": "final answer after last Answer:/答案: marker, else last non-empty line",
        **summarize(records),
    }
    write_summary(out / "summary_rescored.json", summary)
    write_markdown_table(out / f"P1_{args.label.upper()}_RESCORED.md", f"P1 {args.label} answer-extracted rescore", summary)
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
