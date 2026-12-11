#!/usr/bin/env python3
"""Probe two simultaneous sessions against the configured max_sessions=1."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from vllm_omni.experimental.fullduplex.client import (
    RealtimeDuplexClient,
    build_realtime_url,
    reference_audio_data_url,
)

RUN = Path(__file__).resolve().parent
REF = Path("/workspace/MiniCPM-Omni/tests/voice_reference/yujie_reference.wav")
OUT = RUN / "raw_concurrency"
OUT.mkdir(exist_ok=True)


async def open_one(name: str, result: dict):
    url = build_realtime_url(
        "ws://127.0.0.1:18030/v1/realtime?duplex=1",
        "minicpm-o-4_5",
        autostart=False,
        native_duplex=True,
        session_id=name,
    )
    client = RealtimeDuplexClient(url, max_size=64 * 1024 * 1024)
    await client.__aenter__()
    t0 = time.monotonic()
    try:
        await client.configure(
            "minicpm-o-4_5",
            ref_audio=reference_audio_data_url(str(REF)),
            native_duplex=True,
            auto_response=True,
            temperature=0.0,
            session_id=name,
            timeout_s=20.0,
        )
        result[name] = {"status": "OPEN", "elapsed_ms": round((time.monotonic() - t0) * 1000, 3)}
    except Exception as exc:
        result[name] = {
            "status": "REJECTED_OR_ERROR",
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }
    return client


async def main() -> int:
    result = {"max_sessions_config": 1, "sessions": {}}
    c1 = await open_one("concurrency-1", result["sessions"])
    c2 = await open_one("concurrency-2", result["sessions"])
    await asyncio.sleep(2)
    for c in (c1, c2):
        try:
            await c.close_session(timeout_s=10.0)
        except Exception:
            pass
        await c.__aexit__(None, None, None)
    (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
