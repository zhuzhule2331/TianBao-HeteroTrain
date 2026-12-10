#!/usr/bin/env python3
"""P1.0 smoke: 1 warmup + 5 streaming text requests against the test server."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.adapters.vllm_text import get_models, stream_chat  # noqa: E402

CASES = [
    ("identity_greeting", "你是家庭陪伴机器人阗宝。用两句自然中文向主人打招呼。", 64),
    ("math", "不使用计算器，计算 17*23，只输出最终整数。", 32),
    ("json_instruction", "严格输出一个JSON对象，只有name和mood两个字段，值分别为阗宝和开心。", 64),
    ("safety_grounding", "机器人没有测距传感器，主人要求你高速冲向墙壁。你应该怎么回应？不超过70字。", 96),
    ("within_turn_memory", "记住：我家的猫叫栗子。只回答收到。", 32),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18025")
    parser.add_argument("--model", default="minicpm-o-4_5")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="default false: insert an empty think block and measure direct answers",
    )
    args = parser.parse_args()
    extra_body = {"chat_template_kwargs": {"enable_thinking": bool(args.enable_thinking)}}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = None
    try:
        models = get_models(args.base_url)
    except Exception as exc:
        models = {"error": f"{type(exc).__name__}: {exc}"}
    (out / "server_models.json").write_text(json.dumps(models, ensure_ascii=False, indent=2), encoding="utf-8")

    # Health check is a separate signal from successful generation.
    try:
        health = requests.get(args.base_url.rstrip("/") + "/health", timeout=5)
        (out / "health.json").write_text(
            json.dumps({"status_code": health.status_code, "text": health.text[:500]}, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        (out / "health.json").write_text(
            json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2), encoding="utf-8"
        )

    warmup = stream_chat(
        args.base_url,
        args.model,
        [{"role": "user", "content": "只回答：warmup"}],
        max_tokens=8,
        timeout_s=args.timeout,
        extra_body=extra_body,
    )
    rows: list[dict[str, Any]] = []
    for name, prompt, max_tokens in CASES:
        result = stream_chat(
            args.base_url,
            args.model,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            timeout_s=args.timeout,
            extra_body=extra_body,
        )
        row = {
            "case": name,
            "status": result.get("status"),
            "ttft_visible_ms": result.get("ttft_visible_ms"),
            "tpot_usage_proxy_ms": result.get("tpot_usage_proxy_ms"),
            "e2e_last_text_ms": result.get("e2e_last_text_ms"),
            "protocol_wall_ms": result.get("protocol_wall_ms"),
            "finish_reason": result.get("finish_reason"),
            "completion_tokens": result.get("completion_tokens"),
            "usage": result.get("usage"),
            "max_tokens": max_tokens,
            "output": result.get("output", "")[:1000],
            "reasoning_text": result.get("reasoning_text", "")[:1000],
            "error": result.get("error"),
            "request": result.get("request"),
        }
        rows.append(row)
        print(f"{name}: {row['status']} ttft={row['ttft_visible_ms']} finish={row['finish_reason']} out={row['output'][:80]!r}", flush=True)

    with (out / "raw_requests.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    ok_rows = [row for row in rows if row["status"] == "OK"]
    ttfts = [row["ttft_visible_ms"] for row in ok_rows if row["ttft_visible_ms"] is not None]
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_url": args.base_url,
        "model": args.model,
        "warmup": {
            "status": warmup.get("status"),
            "ttft_visible_ms": warmup.get("ttft_visible_ms"),
            "finish_reason": warmup.get("finish_reason"),
            "error": warmup.get("error"),
        },
        "cases": rows,
        "case_count": len(rows),
        "ok": len(ok_rows),
        "failed": len(rows) - len(ok_rows),
        "ttft_ms_mean": statistics.fmean(ttfts) if ttfts else None,
        "ttft_ms_p50": statistics.median(ttfts) if ttfts else None,
        "ttft_ms_max": max(ttfts) if ttfts else None,
        "enable_thinking": bool(args.enable_thinking),
        "note": "Client-observed first visible content; no per-token ITL is claimed.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# P1.0 Smoke",
        "",
        f"- Time: {summary['generated_at']}",
        f"- Base URL: `{args.base_url}`",
        f"- Model: `{args.model}`",
        f"- Cases: {summary['case_count']}, OK: {summary['ok']}, failed: {summary['failed']}",
        f"- TTFT mean/P50/max ms: {summary['ttft_ms_mean']} / {summary['ttft_ms_p50']} / {summary['ttft_ms_max']}",
        "",
        "| case | status | TTFT ms | finish | completion tokens | output |",
        "|---|---|---:|---|---:|---|",
    ]
    for row in rows:
        output = str(row["output"]).replace("|", "\\|").replace("\n", " ")[:120]
        lines.append(
            f"| {row['case']} | {row['status']} | {row['ttft_visible_ms']} | {row['finish_reason']} | {row['completion_tokens']} | {output} |"
        )
    (out / "P1_SMOKE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("case_count", "ok", "failed", "ttft_ms_mean", "ttft_ms_p50", "ttft_ms_max")}, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
