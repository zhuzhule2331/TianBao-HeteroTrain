#!/usr/bin/env python3
"""EXP-DUPLEX-01 runner for MiniCPM-o 4.5 BASE native duplex.

One fresh WebSocket session per case.  Saves raw events, input/output WAV,
client-observed metrics, engine stage metrics, and GPU telemetry.  No playback
device is driven, so TTAP/PlaybackGap/InterruptionLatency remain UNAVAILABLE.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

BENCH = Path("/workspace/llm/MiniCPM/benchmark")
sys.path.insert(0, str(BENCH))

from omnieval_v3.core.duplex_metrics import (  # noqa: E402
    AudioChunk,
    DuplexTrace,
    duplex_metrics,
)
from vllm_omni.experimental.fullduplex.client import (  # noqa: E402
    PCM16_BYTES_PER_SAMPLE,
    PCM16_SAMPLE_RATE,
    RealtimeDuplexClient,
    build_realtime_url,
    read_pcm16_wav,
    reference_audio_data_url,
    write_pcm16_wav,
)

RUN = Path(__file__).resolve().parent
RAW_DIR = "raw"
MODEL = "minicpm-o-4_5"
REF = Path("/workspace/llm/MiniCPM-Omni/tests/voice_reference/yujie_reference.wav")
URL = build_realtime_url(
    "ws://127.0.0.1:18030/v1/realtime?duplex=1",
    MODEL,
    autostart=False,
    native_duplex=True,
)


def event_time(event: dict) -> float | None:
    value = event.get("_client_received_at_s")
    return float(value) if isinstance(value, (int, float)) else None


def rel_ns(event: dict, origin_s: float) -> int | None:
    t = event_time(event)
    return None if t is None else int(round((t - origin_s) * 1_000_000_000))


def response_id_of(client: RealtimeDuplexClient, event: dict) -> str | None:
    return client.events.response_id(event)


def audio_duration_from_event(event: dict) -> float | None:
    meta = event.get("metadata")
    if isinstance(meta, dict):
        value = meta.get("audio_duration_ms")
        if isinstance(value, (int, float)) and value > 0:
            return float(value) / 1000.0
    return None


class Telemetry:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._lock = threading.Lock()
        self.rows: list[dict] = []
        self.case_id = "warmup"

    def start(self) -> None:
        self.path.write_text(
            "case_id,timestamp,gpu_index,utilization_gpu_pct,memory_used_mib,memory_total_mib,temperature_c,power_w\n",
            encoding="utf-8",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                ).stdout.strip()
                now = time.strftime("%Y-%m-%dT%H:%M:%S")
                with self._lock:
                    case = self.case_id
                with self.path.open("a", encoding="utf-8") as f:
                    for line in out.splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) != 7:
                            continue
                        _, idx, util, used, total, temp, power = parts
                        row = {
                            "case_id": case,
                            "timestamp": now,
                            "gpu_index": idx,
                            "utilization_gpu_pct": util,
                            "memory_used_mib": used,
                            "memory_total_mib": total,
                            "temperature_c": temp,
                            "power_w": power,
                        }
                        f.write(
                            f"{case},{now},{idx},{util},{used},{total},{temp},{power}\n"
                        )
                        with self._lock:
                            self.rows.append(row)
            except Exception:
                pass
            self._stop.wait(0.5)

    def peak_for(self, case_id: str) -> dict:
        with self._lock:
            rows = [r for r in self.rows if r["case_id"] == case_id]
        result: dict[str, object] = {}
        for gpu in ("0", "1"):
            gr = [r for r in rows if r["gpu_index"] == gpu]
            if not gr:
                continue
            def num(key):
                vals = []
                for r in gr:
                    try:
                        vals.append(float(r[key]))
                    except (TypeError, ValueError):
                        pass
                return max(vals) if vals else None
            result[gpu] = {
                "peak_memory_used_mib": num("memory_used_mib"),
                "max_utilization_pct": num("utilization_gpu_pct"),
                "max_temperature_c": num("temperature_c"),
                "max_power_w": num("power_w"),
                "samples": len(gr),
            }
        return result


async def wait_until(client: RealtimeDuplexClient, predicate, timeout_s: float, label: str) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        client.raise_if_reader_stopped()
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


async def stream_pcm16_force_listen(
    client: RealtimeDuplexClient,
    pcm16: bytes,
    *,
    chunk_ms: int,
    force_listen: bool,
) -> None:
    """Append PCM16 with an explicit model listen/speak steering flag.

    This is a client-side system guard. It does not replace native duplex;
    it only tells the native runtime to keep the current model unit in listen
    mode while the caller has not yielded the turn.
    """
    chunk_bytes = max(16000 * 2 * chunk_ms // 1000, 2)
    audio_end_ms = 0
    for offset in range(0, len(pcm16), chunk_bytes):
        chunk = pcm16[offset : offset + chunk_bytes]
        if not chunk:
            continue
        duration_ms = len(chunk) * 1000 // (16000 * 2)
        audio_end_ms += duration_ms
        client._media_clock_ms = audio_end_ms
        await client.send(
            {
                "type": "input_audio_buffer.append",
                "audio": __import__("base64").b64encode(chunk).decode("ascii"),
                "input_audio_format": "pcm16",
                "sample_rate_hz": 16000,
                "duration_ms": duration_ms,
                "audio_end_ms": audio_end_ms,
                "force_listen": bool(force_listen),
            }
        )
        await asyncio.sleep(duration_ms / 1000)


def stage_metrics_for(client: RealtimeDuplexClient, response_id: str | None) -> dict:
    """Latest stage metrics observed for one response; absent stages stay unavailable."""
    found: dict[str, dict] = {}
    for event in client.events.events:
        rid = response_id_of(client, event)
        if response_id is not None and rid != response_id:
            continue
        metadata = event.get("metadata")
        if not isinstance(metadata, dict):
            response = event.get("response")
            metadata = response.get("metadata") if isinstance(response, dict) else None
        if not isinstance(metadata, dict):
            continue
        omni = metadata.get("vllm_omni")
        if not isinstance(omni, dict):
            continue
        stages = omni.get("stage_metrics")
        if isinstance(stages, dict):
            for key, value in stages.items():
                if isinstance(value, dict):
                    found[str(key)] = dict(value)
    return found


def extract_result(
    case: dict,
    client: RealtimeDuplexClient,
    *,
    request_start_s: float,
    final_commit_s: float,
    segment_starts: list[float],
    segment_ends: list[float],
    errors: list[str],
    telemetry: Telemetry,
) -> dict:
    events = list(client.events.events)
    response_ids = list(client.events.response_ids)
    response_rows = []
    for rid in response_ids:
        rid_events = [e for e in events if response_id_of(client, e) == rid]
        audio_events = [e for e in rid_events if e.get("type") == "response.audio.delta"]
        audio_bytes = client.events.audio_bytes(rid)
        audio_s = len(audio_bytes) / (client.events.output_sample_rate_hz * PCM16_BYTES_PER_SAMPLE) if audio_bytes else 0.0
        created = next((e for e in rid_events if e.get("type") == "response.created"), None)
        done = next((e for e in rid_events if e.get("type") == "response.done"), None)
        status = None
        reason = None
        if isinstance(done, dict):
            resp = done.get("response")
            if isinstance(resp, dict):
                status = resp.get("status")
                details = resp.get("status_details")
                if isinstance(details, dict):
                    reason = details.get("reason")
        first_audio_s = event_time(audio_events[0]) if audio_events else None
        row = {
            "response_id": rid,
            "created_rel_ms": None if created is None else round((event_time(created) - request_start_s) * 1000, 3),
            "done_rel_ms": None if done is None else round((event_time(done) - request_start_s) * 1000, 3),
            "status": status,
            "status_reason": reason,
            "speak": any(e.get("type") == "response.speak" for e in rid_events),
            "first_audio_rel_ms": None if first_audio_s is None else round((first_audio_s - request_start_s) * 1000, 3),
            "first_audio_after_final_commit_ms": None if first_audio_s is None else round((first_audio_s - final_commit_s) * 1000, 3),
            "audio_duration_s": round(audio_s, 3),
            "audio_bytes": len(audio_bytes),
            "chunk_count": len(audio_events),
            "chunk_gaps_ms": [],
            "rtf_gen": None,
            "rtf_stream": None,
            "transcript": client.events.response_text(rid) or None,
            "stage_metrics": stage_metrics_for(client, rid),
        }
        if audio_events:
            times = [event_time(e) for e in audio_events]
            row["chunk_gaps_ms"] = [round((b - a) * 1000, 3) for a, b in zip(times, times[1:])]
            if created is not None and done is not None and audio_s > 0:
                row["rtf_gen"] = round((event_time(done) - event_time(created)) / audio_s, 6)
            if len(times) >= 2 and audio_s > 0:
                row["rtf_stream"] = round((times[-1] - times[0]) / audio_s, 6)
        response_rows.append(row)

    # Client-arrival trace for the first response.
    first = response_rows[0] if response_rows else None
    audio_chunks: list[AudioChunk] = []
    if first is not None:
        for event in events:
            if event.get("type") != "response.audio.delta" or response_id_of(client, event) != first["response_id"]:
                continue
            delta = event.get("delta") or event.get("audio")
            try:
                raw = base64.b64decode(delta) if isinstance(delta, str) and delta else b""
            except ValueError:
                raw = b""
            samples = len(raw) // PCM16_BYTES_PER_SAMPLE
            if samples <= 0:
                continue
            t = event_time(event)
            if t is None:
                continue
            audio_chunks.append(
                AudioChunk(
                    arrived_ns=int(round((t - request_start_s) * 1_000_000_000)),
                    samples_per_channel=samples,
                    sample_rate=client.events.output_sample_rate_hz,
                    generation_id=first["response_id"],
                )
            )
    gen_starts = [
        rel_ns(e, request_start_s) for e in events
        if e.get("type") == "response.created" and rel_ns(e, request_start_s) is not None
    ]
    gen_ends = [
        rel_ns(e, request_start_s) for e in events
        if e.get("type") == "response.done" and rel_ns(e, request_start_s) is not None
    ]
    trace = DuplexTrace(
        request_start_ns=0,
        user_end_ns=int(round((final_commit_s - request_start_s) * 1_000_000_000)),
        audio_chunks=tuple(audio_chunks),
        generation_start_ns=min(gen_starts) if gen_starts else None,
        generation_end_ns=max(gen_ends) if gen_ends else None,
    )
    metrics = duplex_metrics(trace) if audio_chunks else {"status": "NO_AUDIO"}

    output_pcm = client.events.audio_bytes()
    output_wav = RUN / RAW_DIR / case["case_id"] / "output.wav"
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if output_pcm:
        write_pcm16_wav(output_wav, output_pcm, sample_rate_hz=client.events.output_sample_rate_hz)

    # Copy input segments into the case directory.
    for idx, seg in enumerate(case.get("segments", []), 1):
        src = RUN / seg["wav"]
        if src.is_file():
            shutil.copyfile(src, output_wav.parent / f"input_{idx:02d}{src.suffix}")

    speak_events = [e for e in events if e.get("type") == "response.speak"]
    audio_events_all = [e for e in events if e.get("type") == "response.audio.delta"]
    precommit_speak = [
        e for e in speak_events
        if (event_time(e) is not None and event_time(e) < final_commit_s)
    ]
    precommit_audio = [
        e for e in audio_events_all
        if (event_time(e) is not None and event_time(e) < final_commit_s)
    ]
    first_audio_t = min((event_time(e) for e in audio_events_all if event_time(e) is not None), default=None)
    first_audio_after_commit = None if first_audio_t is None else round((first_audio_t - final_commit_s) * 1000, 3)

    return {
        "case_id": case["case_id"],
        "scenario": case["scenario"],
        "kind": case["kind"],
        "authenticity": case.get("authenticity"),
        "input_segments": case.get("segments", []),
        "request_start_s": request_start_s,
        "final_commit_s": final_commit_s,
        "segment_start_offsets_ms": [round((x - request_start_s) * 1000, 3) for x in segment_starts],
        "segment_end_offsets_ms": [round((x - request_start_s) * 1000, 3) for x in segment_ends],
        "functional_status": "OK" if response_ids else "NO_RESPONSE",
        "session_errors": errors,
        "client_error_events": [e for e in events if e.get("type") == "error"],
        "event_count": len(events),
        "counts": {
            "response.created": sum(1 for e in events if e.get("type") == "response.created"),
            "response.speak": len(speak_events),
            "response.listen": sum(1 for e in events if e.get("type") == "response.listen"),
            "response.audio.delta": len(audio_events_all),
            "response.done": sum(1 for e in events if e.get("type") == "response.done"),
            "audio.cancelled": sum(1 for e in events if e.get("type") == "audio.cancelled"),
            "input.cancelled": sum(1 for e in events if e.get("type") == "input.cancelled"),
            "error": sum(1 for e in events if e.get("type") == "error"),
        },
        "precommit_speak": len(precommit_speak),
        "precommit_audio_chunks": len(precommit_audio),
        "first_audio_after_final_commit_ms": first_audio_after_commit,
        "responses": response_rows,
        "metrics": metrics,
        "peak_gpu": telemetry.peak_for(case["case_id"]),
        "notes": case.get("notes"),
    }


async def run_case(case: dict, telemetry: Telemetry, args) -> dict:
    telemetry.case_id = case["case_id"]
    case_dir = RUN / RAW_DIR / case["case_id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    input_end_s: float | None = None
    gate_silence_ms = 0
    vad_gate_skipped_commit = False
    response_create_fallback = False
    session_id = f"exp02-{case['case_id']}"
    url = build_realtime_url(
        "ws://127.0.0.1:18030/v1/realtime?duplex=1",
        MODEL,
        autostart=False,
        native_duplex=True,
        session_id=session_id,
    )
    policy = getattr(args, "policy", "b0")
    turn_detection = None
    if policy == "b1":
        # System-layer speech gate: server VAD is the authoritative speech
        # activity signal; it supplies force_listen while the user is active.
        turn_detection = {
            "type": "server_vad",
            "interrupt_response": True,
            "silence_duration_ms": 500,
            "min_speech_duration_ms": 96,
        }
    elif case["kind"] in {"barge_in", "modify"} and not args.no_vad:
        turn_detection = {"type": "server_vad", "interrupt_response": True}
    async with RealtimeDuplexClient(url, max_size=256 * 1024 * 1024) as client:
        opened = False
        try:
            await client.configure(
                MODEL,
                ref_audio=reference_audio_data_url(str(REF)),
                native_duplex=True,
                auto_response=True,
                temperature=0.0,
                session_id=session_id,
                turn_detection=turn_detection,
                timeout_s=90.0,
            )
            opened = True
            request_start_s = time.monotonic()
            segment_starts: list[float] = []
            segment_ends: list[float] = []
            for index, seg in enumerate(case["segments"], 1):
                segment_starts.append(time.monotonic())
                wav = RUN / seg["wav"]
                pcm = read_pcm16_wav(wav)
                force_listen = bool(
                    policy == "b1"
                    and (case["kind"] not in {"barge_in", "modify"} or index > 1)
                )
                if force_listen:
                    await stream_pcm16_force_listen(
                        client, pcm, chunk_ms=args.chunk_ms, force_listen=True
                    )
                else:
                    await client.stream_pcm16(pcm, chunk_ms=args.chunk_ms, realtime=True)
                segment_ends.append(time.monotonic())
                if seg.get("wait_for") == "response.speak":
                    await wait_until(
                        client,
                        lambda: client.events.count("response.speak") > 0
                        or client.events.count("response.audio.delta") > 0,
                        timeout_s=args.barge_wait_s,
                        label="first response before barge-in",
                    )
            input_end_s = time.monotonic()
            speech_started_before = client.events.count("input_audio_buffer.speech_started")
            speech_stopped_before = client.events.count("input_audio_buffer.speech_stopped")
            gate_silence_ms = 0
            vad_gate_skipped_commit = False
            response_create_fallback = False
            if policy == "b1":
                # A short trailing silence lets server VAD close the utterance.
                # It is system-layer gate input, not part of the source clip.
                gate_silence_ms = int(getattr(args, "gate_silence_ms", 600))
                if speech_started_before == 0:
                    # No speech was observed: keep the model in listen mode and
                    # never commit silence/noise. This is an explicit
                    # client-assisted guard, not a model capability claim.
                    if gate_silence_ms > 0:
                        silence = b"\x00" * (16000 * 2 * gate_silence_ms // 1000)
                        await stream_pcm16_force_listen(
                            client, silence, chunk_ms=args.chunk_ms, force_listen=True
                        )
                    vad_gate_skipped_commit = True
                    final_commit_s = time.monotonic()
                else:
                    # Release the listen latch only after the source audio has
                    # ended, then let server VAD close the utterance.
                    if gate_silence_ms > 0:
                        silence = b"\x00" * (16000 * 2 * gate_silence_ms // 1000)
                        await stream_pcm16_force_listen(
                            client, silence, chunk_ms=args.chunk_ms, force_listen=False
                        )
                    await wait_until(
                        client,
                        lambda: client.events.count("input_audio_buffer.speech_stopped") > speech_stopped_before,
                        timeout_s=float(getattr(args, "vad_stop_wait_s", 1.5)),
                        label="server VAD speech_stopped",
                    )
                    final_commit_s = time.monotonic()
                    await client.commit()
            else:
                final_commit_s = time.monotonic()
                await client.commit()

            if vad_gate_skipped_commit:
                await asyncio.sleep(float(getattr(args, "gated_wait_s", 2.0)))
            elif case["kind"] == "false_trigger":
                await asyncio.sleep(args.false_trigger_wait_s)
            else:
                def completed_before_commit() -> bool:
                    return any(
                        e.get("type") == "response.done"
                        for e in client.events.events
                    )

                if case["kind"] not in {"barge_in", "modify"}:
                    if not completed_before_commit():
                        ok = await wait_until(
                            client,
                            completed_before_commit,
                            timeout_s=(3.0 if policy == "b1" else args.response_timeout_s),
                            label="response completion",
                        )
                        if not ok and policy == "b1" and getattr(args, "fallback_response_create", True):
                            response_create_fallback = True
                            await client.send({"type": "response.create"})
                            ok = await wait_until(
                                client,
                                completed_before_commit,
                                timeout_s=args.second_response_timeout_s,
                                label="response completion after response.create",
                            )
                        if not ok:
                            errors.append(f"timeout: response completion > {args.response_timeout_s}s")
                if case["kind"] in {"barge_in", "modify"}:
                    done_before = client.events.count("response.done")
                    created_before = client.events.count("response.created")
                    second_index = len(client.events.events)
                    def second_completed() -> bool:
                        if client.events.count("response.done") > done_before:
                            return True
                        return any(
                            e.get("type") in {"audio.cancelled", "input.cancelled"}
                            for e in client.events.events[second_index:]
                        )
                    ok = await wait_until(
                        client,
                        second_completed,
                        timeout_s=args.second_response_timeout_s,
                        label="post-barge-in completion",
                    )
                    if not ok and policy == "b1" and getattr(args, "fallback_response_create", True):
                        # Explicit recovery probe: the native session is still
                        # alive; this is client-assisted, not model-autonomous.
                        response_create_fallback = True
                        await client.send({"type": "response.create"})
                        ok = await wait_until(
                            client,
                            lambda: client.events.count("response.created") > created_before,
                            timeout_s=args.second_response_timeout_s,
                            label="post-barge-in recovery via response.create",
                        )
                    if not ok:
                        errors.append(f"timeout: post-barge-in completion > {args.second_response_timeout_s}s")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                if opened:
                    await client.close_session(timeout_s=20.0)
            except Exception as exc:
                errors.append(f"close_session: {type(exc).__name__}: {exc}")
            events = list(client.events.events)
            (case_dir / "events.jsonl").write_text(
                "\n".join(json.dumps(e, ensure_ascii=False, default=str) for e in events)
                + ("\n" if events else ""),
                encoding="utf-8",
            )

    result = extract_result(
        case,
        client,
        request_start_s=request_start_s if "request_start_s" in locals() else time.monotonic(),
        final_commit_s=final_commit_s if "final_commit_s" in locals() else time.monotonic(),
        segment_starts=segment_starts if "segment_starts" in locals() else [],
        segment_ends=segment_ends if "segment_ends" in locals() else [],
        errors=errors,
        telemetry=telemetry,
    )
    result.update(
        {
            "policy": policy,
            "input_end_offset_ms": (
                None
                if input_end_s is None
                else round((input_end_s - request_start_s) * 1000, 3)
            ),
            "gate_silence_ms": gate_silence_ms,
            "vad_gate_skipped_commit": vad_gate_skipped_commit,
            "response_create_fallback": response_create_fallback,
            "speech_started_events": client.events.count("input_audio_buffer.speech_started"),
            "speech_stopped_events": client.events.count("input_audio_buffer.speech_stopped"),
            "precommit_speak_after_gate": sum(
                1
                for e in client.events.events
                if e.get("type") == "response.speak"
                and event_time(e) is not None
                and event_time(e) < final_commit_s
            ),
        }
    )
    (case_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="")
    parser.add_argument("--case-ids", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--barge-wait-s", type=float, default=20.0)
    parser.add_argument("--response-timeout-s", type=float, default=90.0)
    parser.add_argument("--second-response-timeout-s", type=float, default=30.0)
    parser.add_argument("--false-trigger-wait-s", type=float, default=8.0)
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--policy", choices=["b0", "b1"], default="b0")
    parser.add_argument("--gate-silence-ms", type=int, default=600)
    parser.add_argument("--vad-stop-wait-s", type=float, default=1.5)
    parser.add_argument("--gated-wait-s", type=float, default=2.0)
    parser.add_argument("--fallback-response-create", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--raw-dir", default="raw")
    parser.add_argument("--chunk-ms", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-aggregate", action="store_true")
    args = parser.parse_args()
    global RAW_DIR
    RAW_DIR = args.raw_dir

    cases = [json.loads(line) for line in (RUN / "DUPLEX_CASE_MANIFEST.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.scenarios:
        wanted = {x.strip() for x in args.scenarios.split(",") if x.strip()}
        cases = [c for c in cases if c["scenario"] in wanted]
    if args.case_ids:
        wanted = {x.strip() for x in args.case_ids.split(",") if x.strip()}
        cases = [c for c in cases if c["case_id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]

    telemetry = Telemetry(RUN / "GPU_TELEMETRY.csv")
    telemetry.start()
    results = []
    failures = []
    try:
        for case in cases:
            existing = RUN / RAW_DIR / case["case_id"] / "result.json"
            if existing.exists() and not args.overwrite:
                print(f"[{case['case_id']}] skip existing", flush=True)
                continue
            print(f"[{case['case_id']}] start", flush=True)
            result = asyncio.run(run_case(case, telemetry, args))
            results.append(result)
            status = result["functional_status"]
            print(
                f"[{case['case_id']}] {status} responses={len(result['responses'])} "
                f"errors={len(result['client_error_events'])} precommit_speak={result['precommit_speak']}",
                flush=True,
            )
    finally:
        telemetry.stop()
        result_path = RUN / ("DUPLEX_CASE_RESULTS.jsonl" if not args.no_aggregate else f"DUPLEX_CASE_RESULTS_{args.tag}.jsonl")
        with result_path.open("a", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        # Combined event trace without base64 audio payloads.
        trace_path = RUN / ("DUPLEX_EVENT_TRACE.jsonl" if not args.no_aggregate else f"DUPLEX_EVENT_TRACE_{args.tag}.jsonl")
        with trace_path.open("a", encoding="utf-8") as f:
            for r in results:
                case_id = r["case_id"]
                events_path = RUN / RAW_DIR / case_id / "events.jsonl"
                if not events_path.is_file():
                    continue
                for line in events_path.read_text(encoding="utf-8").splitlines():
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    e.pop("delta", None)
                    e.pop("audio", None)
                    e["case_id"] = case_id
                    f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
        (RUN / f"RUN_{args.tag}_DONE.json").write_text(
            json.dumps({"tag": args.tag, "n_cases": len(cases), "n_results": len(results)}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
