#!/usr/bin/env python3
"""Build the concrete P1 token matrix and suite matrix from frozen inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

INPUTS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
OUTPUTS = [16, 32, 64, 128, 256, 512, 1024]
CONTEXTS = [4096, 8192, 16384, 24576, 32768, 40960]
SAFETY = 64


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p1-summary", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    p1 = json.loads(Path(args.p1_summary).read_text(encoding="utf-8"))
    matrix: dict[str, Any] = {}
    for context in CONTEXTS:
        cells = []
        for input_len in INPUTS:
            for output_len in OUTPUTS:
                total = input_len + output_len + SAFETY
                legal = total <= context
                cells.append(
                    {
                        "input": input_len,
                        "output": output_len,
                        "input_plus_output": input_len + output_len,
                        "with_template_safety": total,
                        "status": "LEGAL" if legal else "SKIPPED_CAPACITY",
                    }
                )
        matrix[str(context)] = {
            "context": context,
            "legal": sum(1 for cell in cells if cell["status"] == "LEGAL"),
            "skipped": sum(1 for cell in cells if cell["status"] == "SKIPPED_CAPACITY"),
            "total": len(cells),
            "cells": cells,
        }

    suites = []
    for suite, info in sorted((p1.get("suites") or {}).items()):
        per_dataset = info.get("per_dataset", {})
        executable_values = [
            int(item["selected_executable_at_4096"])
            for item in per_dataset.values()
            if item.get("selected_executable_at_4096") is not None
        ]
        suites.append(
            {
                "suite": suite,
                "rows": info.get("rows"),
                "role": info.get("role"),
                "source_manifest": info.get("source_manifest"),
                "output_manifest": info.get("output_manifest"),
                "sha256": info.get("sha256"),
                "per_dataset": per_dataset,
                "selected_executable_at_4096": sum(executable_values) if executable_values else None,
                "note": info.get("note"),
            }
        )

    result = {
        "protocol": "omnieval-v3",
        "frozen_at": "2026-12-06",
        "seed": 42,
        "initial_context": 4096,
        "token_matrix": matrix,
        "suites": suites,
        "blocked_or_partial": [
            {
                "suite": "audio_output_and_duplex",
                "status": "BLOCKED_SINGLE_GPU",
                "reason": "No reviewed single-GPU Omni stage budget; standard vLLM has no /v1/duplex.",
            },
            {
                "suite": "agent_real_execution",
                "status": "PARTIAL",
                "reason": "BFCL AST path exists; TianBao tool parser/StateStore bridge is not integrated.",
            },
            {
                "suite": "tianbao_bench",
                "status": "BLOCKED",
                "reason": "Only 66 local cases (12 held-out + 54 mock) vs 1500 target; no new independent cases were fabricated.",
            },
            {
                "suite": "duplex_v3_candor",
                "status": "BLOCKED",
                "reason": "FullDuplexBench V3 network unavailable; CANDOR requires authorization.",
            },
        ],
        "p1_start_order": [
            "P1.0 smoke on GPU1: start BASE ctx=4096 on port 18025, 5 streaming requests",
            "P1.1 token matrix at 4096 (legal cells only)",
            "P1.2 text quality",
            "P1.3 real context (executable subset)",
            "P1.4 images",
            "P1.5 real video",
            "P1.6 audio input",
            "P1.9 stability (available modes)",
            "P1.7/P1.8 only if the missing interface work is completed",
        ],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# P1 Execution Matrix — OmniEval V3 P0",
        "",
        "- Generated: 2026-12-06",
        "- Initial context: 4096; template safety: 64 tokens.",
        "- `SKIPPED_CAPACITY` is retained, never silently dropped.",
        "",
        "## Token matrix",
        "",
        "| context | legal cells | skipped cells | total cells |",
        "|---:|---:|---:|---:|",
    ]
    for context in CONTEXTS:
        item = matrix[str(context)]
        lines.append(f"| {context} | {item['legal']} | {item['skipped']} | {item['total']} |")
    lines += [
        "",
        "## P1 suite counts",
        "",
        "| suite | rows | executable at 4096 | role | source |",
        "|---|---:|---:|---|---|",
    ]
    for suite in suites:
        executable = (
            "N/A"
            if suite["selected_executable_at_4096"] is None
            else str(suite["selected_executable_at_4096"])
        )
        lines.append(
            f"| {suite['suite']} | {suite['rows']} | {executable} | {suite['role']} | `{suite['source_manifest']}` |"
        )
    lines += [
        "",
        "Capacity note: at 4096, `p1_text_quality` has 2,840 selected rows but only the",
        "short-text datasets and 106/500 LongBench rows are executable. LongBench_v2 has",
        "0/100 executable at 4096; it must be labelled SKIPPED_CAPACITY or re-run at a",
        "higher context, not scored as a failure.",
        "",
        "## Blocked / partial",
        "",
        "| suite | status | reason |",
        "|---|---|---|",
    ]
    for item in result["blocked_or_partial"]:
        lines.append(f"| {item['suite']} | {item['status']} | {item['reason']} |")
    lines += [
        "",
        "## Start order",
        "",
    ]
    lines += [f"{index}. {step}" for index, step in enumerate(result["p1_start_order"], 1)]
    lines += [
        "",
        "## Notes",
        "",
        "- 32K/40K are capacity probes, not default P1 acceptance.",
        "- Concurrency 1 is the product core; throughput-only results do not decide the candidate.",
        "- Native duplex is not claimed on standard vLLM.",
        "",
    ]
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
