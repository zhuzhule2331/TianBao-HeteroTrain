#!/usr/bin/env python3
"""Formal P1.1 token matrix at a frozen context.

56 legal cells at 4096: input + output + 64 template-safety tokens <= 4096.
Each cell uses the official `vllm bench serve` client with 5 warmups and 30
measured prompts, concurrency 1, ignore_eos, seed 42, temperature 0.

Cells that do not fit are recorded as SKIPPED_CAPACITY, never dropped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.suites.formal_common import percentile, write_summary  # noqa: E402

INPUT_LENGTHS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
OUTPUT_LENGTHS = [16, 32, 64, 128, 256, 512, 1024]
TEMPLATE_SAFETY = 64


def legal_cells(context: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    legal, skipped = [], []
    for input_len in INPUT_LENGTHS:
        for output_len in OUTPUT_LENGTHS:
            if input_len + output_len + TEMPLATE_SAFETY <= context:
                legal.append((input_len, output_len))
            else:
                skipped.append((input_len, output_len))
    return legal, skipped


def result_path(out_dir: Path, input_len: int, output_len: int) -> Path:
    return out_dir / f"cell_in{input_len}_out{output_len}.json"


def run_cell(args: argparse.Namespace, input_len: int, output_len: int) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = result_path(out_dir, input_len, output_len)
    log_path = out_dir / f"cell_in{input_len}_out{output_len}.log"
    if dst.exists() and not args.force:
        try:
            existing = json.loads(dst.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        if int(existing.get("completed") or 0) >= args.num_prompts:
            return {
                "cell": f"in{input_len}_out{output_len}",
                "input_len": input_len,
                "output_len": output_len,
                "status": "CACHED",
                "completed": existing.get("completed"),
                "failed": existing.get("failed"),
                "result": str(dst),
                "log": str(log_path),
            }

    command = [
        args.vllm_bin, "bench", "serve",
        "--backend", "vllm",
        "--base-url", args.base_url,
        "--endpoint", "/v1/completions",
        "--model", args.model,
        "--served-model-name", args.model,
        "--tokenizer", args.tokenizer,
        "--trust-remote-code",
        "--dataset-name", "random",
        "--random-input-len", str(input_len),
        "--random-output-len", str(output_len),
        "--num-prompts", str(args.num_prompts),
        "--num-warmups", str(args.num_warmups),
        "--max-concurrency", str(args.max_concurrency),
        "--request-rate", "inf",
        "--seed", "42",
        "--ignore-eos",
        "--temperature", "0",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,90,95,99",
        "--save-result",
        "--save-detailed",
        "--result-dir", str(out_dir),
        "--result-filename", dst.name,
        "--disable-tqdm",
    ]
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND: " + " ".join(command) + "\n")
        log.flush()
        try:
            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                cwd=str(ROOT),
                env={**os.environ, "PATH": "/workspace/.venv/bin:" + os.environ.get("PATH", "")},
            )
            returncode = completed.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            returncode = None
            timed_out = True
    elapsed = round(time.time() - started, 2)

    payload: dict[str, Any] = {}
    if dst.exists():
        try:
            payload = json.loads(dst.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    completed_count = int(payload.get("completed") or 0)
    failed_count = int(payload.get("failed") or 0)
    if timed_out:
        status = "TIMEOUT"
    elif completed_count >= args.num_prompts and failed_count == 0:
        status = "OK"
    elif completed_count > 0:
        status = "PARTIAL"
    else:
        status = "FAILED"
    return {
        "cell": f"in{input_len}_out{output_len}",
        "input_len": input_len,
        "output_len": output_len,
        "status": status,
        "returncode": returncode,
        "elapsed_s": elapsed,
        "completed": completed_count,
        "failed": failed_count,
        "duration_s": payload.get("duration"),
        "ttft_ms_mean": payload.get("mean_ttft_ms"),
        "ttft_ms_p50": payload.get("p50_ttft_ms"),
        "ttft_ms_p90": payload.get("p90_ttft_ms"),
        "ttft_ms_p95": payload.get("p95_ttft_ms"),
        "ttft_ms_p99": payload.get("p99_ttft_ms"),
        "tpot_ms_mean": payload.get("mean_tpot_ms"),
        "tpot_ms_p50": payload.get("p50_tpot_ms"),
        "tpot_ms_p95": payload.get("p95_tpot_ms"),
        "tpot_ms_p99": payload.get("p99_tpot_ms"),
        "e2e_ms_p50": payload.get("p50_e2el_ms"),
        "e2e_ms_p95": payload.get("p95_e2el_ms"),
        "e2e_ms_p99": payload.get("p99_e2el_ms"),
        "output_tokens": payload.get("total_output_tokens"),
        "input_tokens": payload.get("total_input_tokens"),
        "output_throughput_tok_s": payload.get("output_throughput"),
        "request_throughput_req_s": payload.get("request_throughput"),
        "max_concurrent_requests": payload.get("max_concurrent_requests"),
        "result": str(dst),
        "log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18025")
    parser.add_argument("--model", default="minicpm-o-4_5")
    parser.add_argument("--tokenizer", default="/workspace/models/MiniCPM-o-4_5")
    parser.add_argument("--vllm-bin", default="/workspace/.venv/bin/vllm")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--num-prompts", type=int, default=30)
    parser.add_argument("--num-warmups", type=int, default=5)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-cell", default="", help="e.g. in128_out64 for validation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    legal, skipped = legal_cells(args.context)
    if args.only_cell:
        legal = [cell for cell in legal if f"in{cell[0]}_out{cell[1]}" == args.only_cell]

    summary_path = out_dir / "token_matrix_summary.json"
    rows_path = out_dir / "token_matrix_rows.jsonl"
    rows: list[dict[str, Any]] = []
    if summary_path.exists():
        try:
            rows = list(json.loads(summary_path.read_text(encoding="utf-8")).get("cells") or [])
        except json.JSONDecodeError:
            rows = []
    done_keys = {f"in{r['input_len']}_out{r['output_len']}" for r in rows if r.get("status") in {"OK", "CACHED"}}

    config = {
        "protocol": "omnieval-v3-formal-P1",
        "context": args.context,
        "input_lengths": INPUT_LENGTHS,
        "output_lengths": OUTPUT_LENGTHS,
        "template_safety_tokens": TEMPLATE_SAFETY,
        "num_prompts": args.num_prompts,
        "num_warmups": args.num_warmups,
        "max_concurrency": args.max_concurrency,
        "endpoint": "/v1/completions",
        "ignore_eos": True,
        "seed": 42,
        "temperature": 0.0,
        "base_url": args.base_url,
        "model": args.model,
        "legal_cells": len(legal),
        "skipped_capacity_cells": [f"in{i}_out{o}" for i, o in skipped],
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    started = time.time()
    for index, (input_len, output_len) in enumerate(legal, 1):
        key = f"in{input_len}_out{output_len}"
        if key in done_keys and not args.force:
            print(f"[{index}/{len(legal)}] {key} cached", flush=True)
            continue
        print(f"[{index}/{len(legal)}] {key} start {time.strftime('%H:%M:%S')}", flush=True)
        row = run_cell(args, input_len, output_len)
        rows = [r for r in rows if not (r.get("input_len") == input_len and r.get("output_len") == output_len)]
        rows.append(row)
        rows.sort(key=lambda r: (r.get("input_len", 0), r.get("output_len", 0)))
        with rows_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": config,
            "cells": rows,
        }
        write_summary(summary_path, payload)
        print(
            f"[{index}/{len(legal)}] {key} {row['status']} "
            f"completed={row.get('completed')} failed={row.get('failed')} "
            f"ttft_p50={row.get('ttft_ms_p50')} ttft_p99={row.get('ttft_ms_p99')} "
            f"tpot_p50={row.get('tpot_ms_p50')} out_tps={row.get('output_throughput_tok_s')}",
            flush=True,
        )

    # Final summary and markdown.
    def agg(input_filter: int | None = None) -> dict[str, Any]:
        subset = [r for r in rows if r.get("status") in {"OK", "CACHED", "PARTIAL"} and (input_filter is None or r.get("input_len") == input_filter)]
        return {
            "cells": len(subset),
            "ttft_p50_median": percentile([r.get("ttft_ms_p50") for r in subset], 50),
            "ttft_p95_median": percentile([r.get("ttft_ms_p95") for r in subset], 50),
            "tpot_p50_median": percentile([r.get("tpot_ms_p50") for r in subset], 50),
            "output_tps_median": percentile([r.get("output_throughput_tok_s") for r in subset], 50),
        }

    final = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": config,
        "elapsed_s": round(time.time() - started, 2),
        "cells": rows,
        "skipped_capacity_cells": [f"in{i}_out{o}" for i, o in skipped],
        "summary": {
            "total_legal_cells": len(legal),
            "recorded_cells": len(rows),
            "ok_cells": sum(1 for r in rows if r.get("status") in {"OK", "CACHED"}),
            "partial_cells": sum(1 for r in rows if r.get("status") == "PARTIAL"),
            "failed_cells": sum(1 for r in rows if r.get("status") in {"FAILED", "TIMEOUT"}),
            "all": agg(),
            "by_input_length": {str(length): agg(length) for length in sorted({r.get("input_len") for r in rows})},
        },
    }
    write_summary(summary_path, final)

    lines = [
        "# P1.1 Formal Token Matrix",
        "",
        f"- Context: {args.context}; legal cells: {len(legal)}; warmups/cell: {args.num_warmups}; measured prompts/cell: {args.num_prompts}",
        f"- Endpoint: `/v1/completions`; `ignore_eos=true`; concurrency {args.max_concurrency}; seed 42; temperature 0",
        f"- Skipped capacity cells: {len(skipped)}",
        "",
        "| cell | status | completed | failed | TTFT P50 | TTFT P95 | TTFT P99 | TPOT P50 | TPOT P95 | out tok/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['cell']} | {row['status']} | {row.get('completed')} | {row.get('failed')} | "
            f"{row.get('ttft_ms_p50')} | {row.get('ttft_ms_p95')} | {row.get('ttft_ms_p99')} | "
            f"{row.get('tpot_ms_p50')} | {row.get('tpot_ms_p95')} | {row.get('output_throughput_tok_s')} |"
        )
    (out_dir / "P1_TOKEN_MATRIX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(final["summary"], ensure_ascii=False, indent=2), flush=True)
    return 0 if final["summary"]["failed_cells"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
