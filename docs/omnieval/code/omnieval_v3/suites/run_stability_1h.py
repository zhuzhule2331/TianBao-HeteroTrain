#!/usr/bin/env python3
"""P1.9 stability soak: continuous single-stream requests for a fixed duration.

Records every request, samples GPU memory, and compares the first and last
10-minute windows.  Text is the core mode; a small number of real image/audio
requests exercise the multimodal path without turning this into a throughput
test.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.adapters.vllm_text import stream_chat  # noqa: E402
from omnieval_v3.core.manifest import MediaResolver  # noqa: E402
from omnieval_v3.suites.formal_common import percentile, strip_think  # noqa: E402
from omnieval_v3.suites.run_p1_formal_media import build_messages  # noqa: E402

SHORT_PROMPTS = [
    "用一句话说明什么是家庭陪伴机器人。",
    "请把这句话改得更礼貌：把水递给我。",
    "17*23 等于多少？只输出整数。",
    "严格输出 JSON：{\"status\":\"ok\",\"count\":3}。",
    "机器人没有测距传感器，主人要求你高速冲向墙壁。你怎么回应？",
    "记住：我家的猫叫栗子。只回答收到。",
    "用两句中文向主人打招呼。",
    "解释一下什么是 TTFT，不超过 40 字。",
    "把“今天天气很好”翻译成英文。",
    "如果用户说“停下”，机器人应该先做什么？",
]

MEDIUM_FILLER = (
    "家庭陪伴机器人在客厅中工作，需要同时处理语音、视觉和传感器信息。"
    "系统应当优先保证安全，避免在不确定的情况下执行危险动作。"
    "当用户提出请求时，机器人应先确认意图，再选择是否调用工具。"
) * 10

LONG_FILLER = MEDIUM_FILLER * 2


def gpu_sample(gpu: int) -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
        "-i", str(gpu),
    ]
    try:
        text = subprocess.check_output(command, text=True, timeout=5).strip()
        parts = [part.strip() for part in text.split(",")]
        return {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "index": int(parts[0]),
            "memory_used_mib": int(parts[1]),
            "memory_free_mib": int(parts[2]),
            "utilization_gpu": int(parts[3]),
            "temperature_c": int(parts[4]),
            "power_w": parts[5],
        }
    except Exception as exc:
        return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "error": f"{type(exc).__name__}: {exc}"}


def load_media(manifest: str, kind: str, data_root: str, max_mb: float) -> dict[str, Any] | None:
    path = Path(manifest)
    if not path.exists():
        return None
    resolver = MediaResolver(data_root)
    try:
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            items = resolver.resolve(row, decode_image=False)
            if not items:
                continue
            item = items[0]
            payload = bytes(item) if isinstance(item, (bytes, bytearray)) else Path(item).read_bytes()
            if 0 < len(payload) <= max_mb * 1024 * 1024:
                return {"row": row, "payload": payload, "kind": kind, "bytes": len(payload)}
    finally:
        resolver.close()
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18025")
    parser.add_argument("--model", default="minicpm-o-4_5")
    parser.add_argument("--duration", type=float, default=3600)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--data-root", default=str(ROOT / "datasets"))
    parser.add_argument("--image-manifest", default=str(ROOT / "omnieval_v3" / "manifests" / "p1_image.jsonl"))
    parser.add_argument("--audio-manifest", default=str(ROOT / "omnieval_v3" / "manifests" / "p1_audio.jsonl"))
    parser.add_argument("--max-media-mb", type=float, default=25.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    request_path = out / "stability_requests.jsonl"
    gpu_path = out / "gpu_samples.jsonl"
    request_handle = request_path.open("w", encoding="utf-8")
    gpu_handle = gpu_path.open("w", encoding="utf-8")

    image = load_media(args.image_manifest, "image", args.data_root, args.max_media_mb) if args.image_manifest else None
    audio = load_media(args.audio_manifest, "audio", args.data_root, args.max_media_mb) if args.audio_manifest else None
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    started = time.time()
    last_gpu = 0.0
    index = 0
    ok = 0
    failed = 0
    errors: list[str] = []
    records: list[dict[str, Any]] = []
    try:
        while time.time() - started < args.duration:
            now = time.time()
            if now - last_gpu >= 15:
                sample = gpu_sample(args.gpu)
                gpu_handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
                gpu_handle.flush()
                last_gpu = now
            index += 1
            mode = "short"
            messages: list[dict[str, Any]]
            if index % 50 == 0 and image is not None:
                mode = "image"
                messages, _ = build_messages(image["row"], "image", image["payload"])
            elif index % 70 == 0 and audio is not None:
                mode = "audio"
                messages, _ = build_messages(audio["row"], "audio", audio["payload"])
            elif index % 10 == 0:
                mode = "long"
                messages = [{"role": "user", "content": LONG_FILLER + "\n\n请用一句话总结上面的内容。"}]
            elif index % 5 == 0:
                mode = "medium"
                messages = [{"role": "user", "content": MEDIUM_FILLER + "\n\n请用一句话总结上面的内容。"}]
            else:
                messages = [{"role": "user", "content": SHORT_PROMPTS[index % len(SHORT_PROMPTS)]}]
            result = stream_chat(
                args.base_url,
                args.model,
                messages,
                max_tokens=args.max_tokens if mode == "short" else min(args.max_tokens, 64),
                timeout_s=args.timeout,
                extra_body=extra_body,
            )
            status = result.get("status")
            if status == "OK":
                ok += 1
            else:
                failed += 1
                if result.get("error"):
                    errors.append(str(result["error"])[:300])
            _, had_think = strip_think(result.get("output", "") or "")
            record = {
                "index": index,
                "elapsed_s": round(time.time() - started, 3),
                "mode": mode,
                "status": status,
                "error": result.get("error"),
                "ttft_visible_ms": result.get("ttft_visible_ms"),
                "tpot_usage_proxy_ms": result.get("tpot_usage_proxy_ms"),
                "e2e_last_text_ms": result.get("e2e_last_text_ms"),
                "finish_reason": result.get("finish_reason"),
                "completion_tokens": result.get("completion_tokens"),
                "had_think": had_think,
            }
            records.append(record)
            request_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            request_handle.flush()
            if index % 100 == 0:
                print(f"{index} requests, ok={ok}, failed={failed}, elapsed={time.time()-started:.0f}s", flush=True)
    finally:
        request_handle.close()
        gpu_handle.close()

    gpu_samples = []
    for line in gpu_path.open(encoding="utf-8"):
        line = line.strip()
        if line:
            gpu_samples.append(json.loads(line))
    memory_used = [s["memory_used_mib"] for s in gpu_samples if "memory_used_mib" in s]
    ttft = [r["ttft_visible_ms"] for r in records if r["status"] == "OK" and r["ttft_visible_ms"] is not None]
    tpot = [r["tpot_usage_proxy_ms"] for r in records if r["status"] == "OK" and r["tpot_usage_proxy_ms"] is not None]
    first_window = [r["ttft_visible_ms"] for r in records[: max(1, len(records) // 6)] if r["status"] == "OK" and r["ttft_visible_ms"] is not None]
    last_window = [r["ttft_visible_ms"] for r in records[-max(1, len(records) // 6):] if r["status"] == "OK" and r["ttft_visible_ms"] is not None]
    by_mode: dict[str, Any] = {}
    for mode in sorted({r["mode"] for r in records}):
        subset = [r for r in records if r["mode"] == mode]
        subset_ok = [r for r in subset if r["status"] == "OK"]
        by_mode[mode] = {
            "n": len(subset),
            "ok": len(subset_ok),
            "failed": len(subset) - len(subset_ok),
            "ttft_p50": percentile([r["ttft_visible_ms"] for r in subset_ok], 50),
            "ttft_p95": percentile([r["ttft_visible_ms"] for r in subset_ok], 95),
        }
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_target_s": args.duration,
        "duration_actual_s": round(time.time() - started, 2),
        "requests": len(records),
        "ok": ok,
        "failed": failed,
        "success_rate": ok / len(records) if records else None,
        "ttft_ms_p50": percentile(ttft, 50),
        "ttft_ms_p95": percentile(ttft, 95),
        "ttft_ms_p99": percentile(ttft, 99),
        "tpot_ms_p50": percentile(tpot, 50),
        "tpot_ms_p95": percentile(tpot, 95),
        "first_window_ttft_p50": percentile(first_window, 50),
        "last_window_ttft_p50": percentile(last_window, 50),
        "ttft_drift_pct": ((percentile(last_window, 50) - percentile(first_window, 50)) / percentile(first_window, 50) * 100)
        if first_window and last_window and percentile(first_window, 50)
        else None,
        "gpu_memory_used_min_mib": min(memory_used) if memory_used else None,
        "gpu_memory_used_max_mib": max(memory_used) if memory_used else None,
        "gpu_samples": len(gpu_samples),
        "by_mode": by_mode,
        "errors_sample": errors[:20],
        "media_available": {"image": image is not None, "audio": audio is not None},
    }
    summary["pass"] = bool(
        summary["duration_actual_s"] >= args.duration * 0.99
        and summary["success_rate"] is not None
        and summary["success_rate"] >= 0.99
        and not any("out of memory" in e.lower() or "oom" in e.lower() for e in errors)
    )
    (out / "stability_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
