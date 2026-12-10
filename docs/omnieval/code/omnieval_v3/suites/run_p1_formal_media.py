#!/usr/bin/env python3
"""Formal P1 media runner: real image/audio/video inputs, resumable.

Scores are frozen local proxies unless the metric is simple enough to implement
exactly (ChartQA relaxed accuracy, ANLS, CER/WER).  Rows without a reference are
kept as interface evidence and marked UNSCORED.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.adapters.vllm_text import stream_chat  # noqa: E402
from omnieval_v3.core.manifest import MediaResolver  # noqa: E402
from omnieval_v3.suites.formal_common import (  # noqa: E402
    JsonlAppender,
    score_media_row,
    strip_think,
    summarize,
    write_markdown_table,
    write_summary,
)


def mime_for(data: bytes, fallback: str) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith(b"RIFF"):
        return "audio/wav"
    if data.startswith(b"ID3") or data[:2] == b"\xff\xfb":
        return "audio/mpeg"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "video/mp4"
    return fallback


def media_part(kind: str, payload: bytes) -> dict[str, Any]:
    if kind == "image":
        mime = mime_for(payload, "image/png")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"},
        }
    if kind == "audio":
        mime = mime_for(payload, "audio/wav")
        fmt = "mp3" if "mpeg" in mime else "wav"
        return {
            "type": "input_audio",
            "input_audio": {"data": base64.b64encode(payload).decode("ascii"), "format": fmt},
        }
    mime = mime_for(payload, "video/mp4")
    return {
        "type": "video_url",
        "video_url": {"url": f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"},
    }


def default_prompt(row: dict[str, Any]) -> str:
    dataset = str(row.get("dataset"))
    language = str(row.get("language") or "")
    if dataset in {"AISHELL1_test", "FLEURS_zh", "FLEURS_en"}:
        # This prompt produces a clean transcription for zh/en on this model;
        # the shorter Chinese-only ASR instruction emits speaker metadata tokens.
        return "Please transcribe the speech in this audio verbatim."
    if dataset == "ESC50":
        return "What sound is in this audio? Answer with one short English label."
    if language.startswith("zh"):
        return "请描述这个媒体内容。"
    return "Describe this media content."


def as_options_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
        if isinstance(parsed, (list, tuple)):
            return [str(item) for item in parsed]
    return []


def augment_with_options(row: dict[str, Any], prompt: str) -> tuple[str, bool]:
    dataset = str(row.get("dataset"))
    options = as_options_list(row.get("options"))
    if dataset in {"AVQA", "MVBench"} and options:
        rendered = "\n".join(f"{chr(65 + i)}. {option}" for i, option in enumerate(options))
        return f"{prompt}\nOptions:\n{rendered}\n请只输出正确选项的字母（A/B/C/D），不要解释。", True
    if dataset == "StreamingBench" and options:
        rendered = "\n".join(str(option) for option in options)
        return f"{prompt}\nOptions:\n{rendered}\n请只输出正确选项的字母（A/B/C/D），不要解释。", True
    if dataset == "MMAU_test_mini" and options:
        # MMAU choices are already rendered as "(A) ...", "(B) ...".
        rendered = "\n".join(str(option) for option in options)
        return f"{prompt}\nOptions:\n{rendered}\n请只输出正确选项的字母（A/B/C/D），不要解释。", True
    return prompt, False


def enrich_row(row: dict[str, Any], resolver: MediaResolver) -> dict[str, Any]:
    """Fill references/options that the P0 manifest did not carry.

    The values come from the same frozen Parquet row used for the media, not
    from a new download.  The raw record records the enrichment source.
    """
    dataset = str(row.get("dataset"))
    locator = row.get("media_locator")
    enriched = dict(row)
    if not locator:
        return enriched
    if dataset in {"VoiceBench/sd-qa", "VoiceBench/wildvoice"} and not enriched.get("expected_answer"):
        try:
            source = resolver._parquet_row(locator)  # type: ignore[attr-defined]
            reference = source.get("reference")
            if reference:
                enriched["expected_answer"] = str(reference)
                enriched["reference_source"] = "parquet.reference"
        except Exception:
            pass
    if dataset == "MMAU_test_mini" and not enriched.get("options"):
        try:
            source = resolver._parquet_row(locator)  # type: ignore[attr-defined]
            choices = source.get("choices")
            if choices:
                enriched["options"] = [str(choice) for choice in choices]
                enriched["options_source"] = "parquet.choices"
        except Exception:
            pass
    return enriched


def build_messages(row: dict[str, Any], kind: str, payload: bytes) -> tuple[list[dict[str, Any]], bool]:
    messages = [dict(message) for message in (row.get("messages") or [])]
    if not messages:
        messages = [{"role": "user", "content": ""}]
    last_user = None
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            last_user = index
            break
    if last_user is None:
        messages.append({"role": "user", "content": ""})
        last_user = len(messages) - 1
    content = messages[last_user].get("content")
    if isinstance(content, list):
        text = " ".join(
            str(part.get("text") or "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    else:
        text = str(content or "").strip()
    if not text:
        text = default_prompt(row)
    text, augmented = augment_with_options(row, text)
    if isinstance(content, list):
        parts = list(content)
        # Replace the text parts with the final prompt, then append media.
        parts = [part for part in parts if not (isinstance(part, dict) and part.get("type") == "text")]
        parts.insert(0, {"type": "text", "text": text})
        parts.append(media_part(kind, payload))
        messages[last_user]["content"] = parts
    else:
        messages[last_user]["content"] = [
            {"type": "text", "text": text},
            media_part(kind, payload),
        ]
    return messages, augmented


class MediaTooLarge(Exception):
    def __init__(self, size: int):
        super().__init__(f"media {size / 1024 / 1024:.1f} MiB")
        self.size = size


def resolve_payload(resolver: MediaResolver, row: dict[str, Any], max_bytes: int) -> tuple[bytes, str]:
    items = resolver.resolve(row, decode_image=False)
    if not items:
        raise ValueError("no media item")
    item = items[0]
    if isinstance(item, (bytes, bytearray)):
        if len(item) > max_bytes:
            raise MediaTooLarge(len(item))
        return bytes(item), "bytes"
    path = Path(item)
    size = path.stat().st_size
    if size > max_bytes:
        raise MediaTooLarge(size)
    return path.read_bytes(), str(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["image", "audio", "video"], required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", default=str(ROOT / "datasets"))
    parser.add_argument("--base-url", default="http://127.0.0.1:18025")
    parser.add_argument("--model", default="minicpm-o-4_5")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit-per-dataset", type=int, default=0)
    parser.add_argument("--max-media-mb", type=float, default=25.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    parser.add_argument("--only", default="", help="comma-separated dataset filter (validation only)")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    appender = JsonlAppender(out / "raw_outputs.jsonl")
    if appender.done:
        print(f"resume: {len(appender.done)} rows already present", flush=True)

    rows = [json.loads(line) for line in Path(args.manifest).open(encoding="utf-8") if line.strip()]
    only = {part.strip() for part in args.only.split(",") if part.strip()}
    if only:
        rows = [row for row in rows if str(row.get("dataset")) in only]
    if args.limit_per_dataset:
        selected = []
        seen: dict[str, int] = defaultdict(int)
        for row in rows:
            dataset = str(row.get("dataset"))
            if seen[dataset] >= args.limit_per_dataset:
                continue
            seen[dataset] += 1
            selected.append(row)
        rows = selected

    resolver = MediaResolver(args.data_root)
    extra_body = {"chat_template_kwargs": {"enable_thinking": bool(args.enable_thinking)}}
    config = {
        "protocol": "omnieval-v3-formal-P1",
        "kind": args.kind,
        "manifest": str(Path(args.manifest).resolve()),
        "base_url": args.base_url,
        "model": args.model,
        "max_media_mb": args.max_media_mb,
        "max_tokens": args.max_tokens,
        "enable_thinking": bool(args.enable_thinking),
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
    }
    (out / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    started = time.time()
    total = len(rows)
    try:
        for index, row in enumerate(rows, 1):
            sample_id = str(row.get("sample_id"))
            if sample_id in appender.done:
                continue
            dataset = str(row.get("dataset"))
            row = enrich_row(row, resolver)
            status = "ERROR"
            error = None
            media_bytes = 0
            output = ""
            result: dict[str, Any] = {}
            augmented = False
            try:
                payload, source = resolve_payload(resolver, row, int(args.max_media_mb * 1024 * 1024))
                media_bytes = len(payload)
                if not payload:
                    error = "empty media payload"
                else:
                    messages, augmented = build_messages(row, args.kind, payload)
                    result = stream_chat(
                        args.base_url,
                        args.model,
                        messages,
                        max_tokens=args.max_tokens,
                        timeout_s=args.timeout,
                        extra_body=extra_body,
                    )
                    status = result.get("status", "ERROR")
                    error = result.get("error")
                    output = result.get("output", "") or ""
            except MediaTooLarge as exc:
                status = "SKIPPED_SIZE"
                media_bytes = exc.size
                error = f"media {exc.size / 1024 / 1024:.1f} MiB > cap {args.max_media_mb} MiB"
            except Exception as exc:  # keep one bad row from stopping the suite
                status = "ERROR"
                error = f"{type(exc).__name__}: {exc}"
            cleaned, had_think = strip_think(output)
            if status == "OK":
                try:
                    score = score_media_row(row, cleaned)
                except Exception as exc:  # one bad scorer input must not stop the suite
                    score = {
                        "scored": False,
                        "metric": "scorer_error",
                        "score": None,
                        "correct": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            else:
                score = {"scored": False, "metric": f"not_run_{status}", "score": None, "correct": None}
            record = {
                "sample_id": sample_id,
                "dataset": dataset,
                "task_type": row.get("task_type"),
                "kind": args.kind,
                "status": status,
                "error": error,
                "media_bytes": media_bytes,
                "prompt_augmented": augmented,
                "ttft_visible_ms": result.get("ttft_visible_ms"),
                "tpot_usage_proxy_ms": result.get("tpot_usage_proxy_ms"),
                "e2e_last_text_ms": result.get("e2e_last_text_ms"),
                "protocol_wall_ms": result.get("protocol_wall_ms"),
                "finish_reason": result.get("finish_reason"),
                "completion_tokens": result.get("completion_tokens"),
                "usage": result.get("usage"),
                "max_tokens": args.max_tokens,
                "had_think": had_think,
                "expected_answer_used": row.get("expected_answer"),
                "reference_source": row.get("reference_source"),
                "options_source": row.get("options_source"),
                "output": output[:4000],
                "scored_output": cleaned[:4000],
                "score": score,
            }
            appender.write(record)
            records.append(record)
            print(
                f"[{index}/{total}] {dataset} {sample_id} {status} bytes={media_bytes} "
                f"ttft={record['ttft_visible_ms']} score={score.get('score')}",
                flush=True,
            )
    finally:
        resolver.close()
        appender.close()

    all_records = []
    with (out / "raw_outputs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "kind": args.kind,
        "manifest": str(Path(args.manifest).resolve()),
        "config": config,
        "rows_in_manifest": total,
        "rows_recorded": len(all_records),
        "elapsed_s": round(time.time() - started, 2),
        **summarize(all_records),
    }
    write_summary(out / "summary.json", summary)
    write_markdown_table(out / f"P1_{args.kind.upper()}.md", f"P1 formal {args.kind}", summary)
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["totals"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
