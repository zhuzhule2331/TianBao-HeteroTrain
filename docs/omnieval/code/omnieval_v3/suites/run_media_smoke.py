#!/usr/bin/env python3
"""P1 media interface smoke: real image/audio/video samples from frozen manifests."""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.adapters.vllm_text import stream_chat  # noqa: E402
from omnieval_v3.core.manifest import MediaResolver  # noqa: E402


def mime_for(data: bytes, fallback: str) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith(b"RIFF"):
        return "audio/wav"
    if data.startswith(b"ID3") or data[:2] == b"\xff\xfb":
        return "audio/mpeg"
    if data[4:8] == b"ftyp":
        return "video/mp4"
    return fallback


def build_messages(row: dict[str, Any], kind: str, payload: bytes) -> list[dict[str, Any]]:
    text = "\n".join(
        str(message.get("content") or "") for message in row.get("messages") or []
        if message.get("role") == "user"
    ).strip() or "请描述这个媒体内容。"
    if kind == "image":
        mime = mime_for(payload, "image/png")
        media_part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"}}
    elif kind == "audio":
        mime = mime_for(payload, "audio/wav")
        fmt = "mp3" if "mpeg" in mime else "wav"
        media_part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(payload).decode("ascii"), "format": fmt}}
    else:
        mime = mime_for(payload, "video/mp4")
        media_part = {"type": "video_url", "video_url": {"url": f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"}}
    return [{"role": "user", "content": [{"type": "text", "text": text}, media_part]}]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["image", "audio", "video"], required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", default="/workspace/benchmark/datasets")
    parser.add_argument("--base-url", default="http://127.0.0.1:18025")
    parser.add_argument("--model", default="minicpm-o-4_5")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit-per-dataset", type=int, default=2)
    parser.add_argument("--max-media-mb", type=float, default=25.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--enable-thinking", action="store_true", help="default false")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    extra_body = {"chat_template_kwargs": {"enable_thinking": bool(args.enable_thinking)}}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(args.manifest).open(encoding="utf-8") if line.strip()]
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row.get("dataset"))].append(row)
    selected = []
    for dataset in sorted(by_dataset):
        selected.extend(by_dataset[dataset][: args.limit_per_dataset])
    resolver = MediaResolver(args.data_root)
    results = []
    started = time.time()
    try:
        for index, row in enumerate(selected, 1):
            sample_id = row.get("sample_id")
            try:
                items = resolver.resolve(row, decode_image=False)
                if not items:
                    raise ValueError("no media item")
                item = items[0]
                payload = item if isinstance(item, (bytes, bytearray)) else Path(item).read_bytes()
                if not payload:
                    raise ValueError("empty media")
                media_bytes = len(payload)
                if media_bytes > args.max_media_mb * 1024 * 1024:
                    status = "SKIPPED_SIZE"
                    output = ""
                    error = f"media {media_bytes / 1024 / 1024:.1f} MiB > --max-media-mb {args.max_media_mb}"
                    result = {}
                else:
                    messages = build_messages(row, args.kind, bytes(payload))
                    result = stream_chat(
                        args.base_url,
                        args.model,
                        messages,
                        max_tokens=args.max_tokens,
                        timeout_s=args.timeout,
                        extra_body=extra_body,
                    )
                    status = result.get("status")
                    output = result.get("output", "")
                    error = result.get("error")
            except Exception as exc:
                status = "ERROR"
                output = ""
                error = f"{type(exc).__name__}: {exc}"
                media_bytes = 0
                result = {}
            record = {
                "sample_id": sample_id,
                "dataset": row.get("dataset"),
                "task_type": row.get("task_type"),
                "kind": args.kind,
        "enable_thinking": bool(args.enable_thinking),
                "status": status,
                "media_bytes": media_bytes,
                "ttft_visible_ms": result.get("ttft_visible_ms"),
                "e2e_last_text_ms": result.get("e2e_last_text_ms"),
                "finish_reason": result.get("finish_reason"),
                "completion_tokens": result.get("completion_tokens"),
                "output": output[:1000],
                "error": error,
            }
            results.append(record)
            print(f"[{index}/{len(selected)}] {record['dataset']} {sample_id} {status} bytes={media_bytes} out={output[:80]!r}", flush=True)
    finally:
        resolver.close()

    with (out / "raw_outputs.jsonl").open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    counts = Counter(record["status"] for record in results)
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "kind": args.kind,
        "enable_thinking": bool(args.enable_thinking),
        "manifest": str(Path(args.manifest).resolve()),
        "rows": len(results),
        "status_counts": dict(counts),
        "elapsed_s": round(time.time() - started, 2),
        "results": results,
    }
    (out / f"summary_{args.kind}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        f"# P1 {args.kind} smoke",
        "",
        f"- Rows: {len(results)}; status: {dict(counts)}",
        "",
        "| dataset | sample | status | bytes | TTFT ms | finish | output |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for record in results:
        output = str(record["output"]).replace("|", "\\|").replace("\n", " ")[:100]
        lines.append(
            f"| {record['dataset']} | {record['sample_id']} | {record['status']} | {record['media_bytes']} | {record['ttft_visible_ms']} | {record['finish_reason']} | {output} |"
        )
    (out / f"P1_{args.kind.upper()}_SMOKE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"kind": args.kind, "rows": len(results), "status_counts": dict(counts)}, ensure_ascii=False, indent=2))
    return 0 if counts.get("OK", 0) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
