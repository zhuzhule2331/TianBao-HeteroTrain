#!/usr/bin/env python3
"""Short multi-turn native-duplex session probe (one session, several turns)."""
from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path

from vllm_omni.experimental.fullduplex.client import (
    PCM16_BYTES_PER_SAMPLE,
    RealtimeDuplexClient,
    build_realtime_url,
    read_pcm16_wav,
    reference_audio_data_url,
    wait_for,
    write_pcm16_wav,
)

RUN = Path(__file__).resolve().parent
REF = Path("/workspace/MiniCPM-Omni/tests/voice_reference/yujie_reference.wav")
INPUTS = [
    RUN / "inputs/greeting_16k.wav",
    RUN / "inputs/voicebench_nat_00.wav",
    RUN / "inputs/aishell_BAC009S0916W0426.wav",
]
OUT = RUN / "raw_multiturn"
OUT.mkdir(exist_ok=True)
URL = build_realtime_url(
    "ws://127.0.0.1:18030/v1/realtime?duplex=1",
    "minicpm-o-4_5",
    autostart=False,
    native_duplex=True,
    session_id="exp01-multiturn",
)


def event_time(e):
    t = e.get("_client_received_at_s")
    return t if isinstance(t, (int, float)) else None


async def wait_new_done(client, before: int, timeout_s: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        client.raise_if_reader_stopped()
        if client.events.count("response.done") > before:
            return True
        await asyncio.sleep(0.02)
    return False


async def main() -> int:
    result = {"session_id": "exp01-multiturn", "turns": [], "status": "NOT_STARTED"}
    async with RealtimeDuplexClient(URL, max_size=256 * 1024 * 1024) as client:
        try:
            await client.configure(
                "minicpm-o-4_5",
                ref_audio=reference_audio_data_url(str(REF)),
                native_duplex=True,
                auto_response=True,
                temperature=0.0,
                session_id="exp01-multiturn",
                timeout_s=90.0,
            )
            for idx, path in enumerate(INPUTS, 1):
                pcm = read_pcm16_wav(path)
                before_done = client.events.count("response.done")
                before_events = len(client.events.events)
                turn_start = time.monotonic()
                await client.stream_pcm16(pcm, chunk_ms=200, realtime=True)
                commit_s = time.monotonic()
                await client.commit()
                ok = await wait_new_done(client, before_done, timeout_s=90.0)
                turn_events = client.events.events[before_events:]
                response_ids = [rid for rid in client.events.response_ids if any(
                    client.events.response_id(e) == rid for e in turn_events
                )]
                first_audio = next((e for e in turn_events if e.get("type") == "response.audio.delta"), None)
                result["turns"].append({
                    "turn": idx,
                    "input": str(path),
                    "input_duration_s": round(len(pcm) / (16000 * 2), 3),
                    "status": "OK" if ok else "TIMEOUT",
                    "commit_rel_ms": round((commit_s - turn_start) * 1000, 3),
                    "first_audio_after_commit_ms": None if first_audio is None else round(
                        (event_time(first_audio) - commit_s) * 1000, 3
                    ),
                    "response_ids": response_ids,
                    "response_text": {rid: client.events.response_text(rid) for rid in response_ids},
                    "event_types": [e.get("type") for e in turn_events],
                    "old_generation_audio_after_new_commit": sum(
                        1 for e in turn_events
                        if e.get("type") == "response.audio.delta"
                        and client.events.response_id(e) in response_ids[:-1]
                        and event_time(e) is not None
                        and event_time(e) >= commit_s
                    ),
                })
                try:
                    await client.acknowledge_playback()
                except Exception as exc:
                    result.setdefault("errors", []).append(f"ack_turn_{idx}: {exc}")
            result["status"] = "OK" if all(t["status"] == "OK" for t in result["turns"]) else "PARTIAL"
        except Exception as exc:
            result["status"] = "FAILED"
            result.setdefault("errors", []).append(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                await client.close_session(timeout_s=20.0)
            except Exception as exc:
                result.setdefault("errors", []).append(f"close: {exc}")
            events = list(client.events.events)
            (OUT / "events.jsonl").write_text(
                "\n".join(json.dumps(e, ensure_ascii=False, default=str) for e in events) + "\n",
                encoding="utf-8",
            )
            audio = client.events.audio_bytes()
            if audio:
                write_pcm16_wav(OUT / "output.wav", audio, sample_rate_hz=client.events.output_sample_rate_hz)
    (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
