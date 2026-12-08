#!/usr/bin/env python3
"""Re-score saved IFEval outputs after fixing the NLTK shim import order.

The first formal pass imported the bundled real nltk before the shim and hit
LookupError for punkt_tab on 64 rows.  No model request is repeated; only the
saved outputs are re-checked with the official evaluator.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "omnieval_v3"
for extra in (
    ROOT,
    V3 / "third_party",
    V3 / "third_party" / "ifeval_deps",
    V3 / "third_party" / "ifeval_stubs",
):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from omnieval_v3.suites.formal_common import summarize, write_summary  # noqa: E402
from omnieval_v3.suites.run_p1_formal_text import load_ifeval_sources, score_ifeval  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    manifest = {
        str(row.get("sample_id")): row
        for row in (
            json.loads(line)
            for line in Path(args.manifest).open(encoding="utf-8")
            if line.strip()
        )
    }
    sources = load_ifeval_sources()
    records: list[dict[str, Any]] = []
    rescored = 0
    for line in Path(args.raw).open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if record.get("dataset") == "IFEval" and record.get("status") == "OK":
            manifest_row = manifest.get(str(record.get("sample_id")), {})
            output = record.get("scored_output") or record.get("output") or ""
            record["score_before_rescore"] = record.get("score")
            try:
                record["score"] = score_ifeval(manifest_row, output, sources)
            except Exception as exc:
                record["score"] = {
                    "scored": False,
                    "metric": "ifeval_rescore_error",
                    "score": None,
                    "correct": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            rescored += 1
        records.append(record)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_out = out / "raw_outputs_rescored.jsonl"
    with raw_out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "source_raw": str(args.raw),
        "manifest": str(args.manifest),
        "ifeval_rescored_rows": rescored,
        **summarize(records),
    }
    ifeval_rows = [r for r in records if r.get("dataset") == "IFEval" and (r.get("score") or {}).get("scored")]
    if ifeval_rows:
        summary["ifeval_prompt_strict_accuracy"] = sum(1 for r in ifeval_rows if r["score"].get("strict_all")) / len(ifeval_rows)
        summary["ifeval_prompt_loose_accuracy"] = sum(1 for r in ifeval_rows if r["score"].get("loose_all")) / len(ifeval_rows)
        strict_flags = [flag for r in ifeval_rows for flag in r["score"].get("strict_list", [])]
        loose_flags = [flag for r in ifeval_rows for flag in r["score"].get("loose_list", [])]
        summary["ifeval_instruction_strict_accuracy"] = sum(1 for f in strict_flags if f) / len(strict_flags) if strict_flags else None
        summary["ifeval_instruction_loose_accuracy"] = sum(1 for f in loose_flags if f) / len(loose_flags) if loose_flags else None
    write_summary(out / "summary_rescored.json", summary)
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2))
    print("ifeval", {k: summary.get(k) for k in summary if k.startswith("ifeval_")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
