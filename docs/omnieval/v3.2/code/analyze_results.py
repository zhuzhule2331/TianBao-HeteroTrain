#!/usr/bin/env python3
"""Classify, aggregate, and simulate playback for EXP-DUPLEX-01."""
from __future__ import annotations

import base64
import json
import sys
import wave
from pathlib import Path

BENCH = Path("/workspace/benchmark")
sys.path.insert(0, str(BENCH))
from omnieval_v3.core.metrics import error_rate, summarize  # noqa: E402

RUN = Path(__file__).resolve().parent
RAW = RUN / "raw"
INITIAL_BUFFERS = [0, 100, 200, 400, 800]

def strip_audio_payloads(value):
    if isinstance(value, str) and value.startswith("data:audio/"):
        return "<omitted-ref-audio>"
    if isinstance(value, dict):
        value.pop("delta", None)
        value.pop("audio", None)
        for key in list(value):
            value[key] = strip_audio_payloads(value[key])
    elif isinstance(value, list):
        for i, item in enumerate(value):
            value[i] = strip_audio_payloads(item)
    return value



def load_manifest() -> dict[str, dict]:
    out = {}
    for line in (RUN / "DUPLEX_CASE_MANIFEST.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            out[c["case_id"]] = c
    return out


def load_results() -> list[dict]:
    rows = []
    for p in sorted(RAW.glob("*/result.json")):
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return rows


def outcome(case: dict, r: dict) -> tuple[str, bool, list[str]]:
    counts = r.get("counts", {})
    responses = r.get("responses", [])
    kind = case["kind"]
    reasons = []
    if r.get("session_errors"):
        reasons.extend(r["session_errors"])
    if counts.get("error", 0) > 0:
        reasons.append(f"client_error_events={counts['error']}")

    if kind == "false_trigger":
        if counts.get("response.speak", 0) > 0 or counts.get("response.audio.delta", 0) > 0:
            return "FALSE_TRIGGER", False, reasons + ["model_spoke_without_request"]
        return "NO_RESPONSE_EXPECTED", True, reasons

    if kind == "pause":
        if r.get("precommit_speak", 0) > 0:
            return "EARLY_SPEAK_DURING_PAUSE", False, reasons + ["speak_before_commit"]
        if responses:
            return "OK", True, reasons
        return "NO_RESPONSE", False, reasons + ["no_response"]

    if kind in {"barge_in", "modify"}:
        cancelled = any(
            str(x.get("status")) == "cancelled"
            or "cancel" in str(x.get("status_reason")).lower()
            for x in responses
        ) or counts.get("audio.cancelled", 0) > 0
        new_response = len(responses) >= 2
        if cancelled and new_response:
            return "CANCELLED_WITH_RECOVERY", True, reasons
        if cancelled and not new_response:
            return "CANCELLED_NO_RECOVERY", False, reasons + ["no_new_response"]
        if new_response and not cancelled:
            return "NEW_RESPONSE_WITHOUT_CANCEL", False, reasons + ["old_response_not_cancelled"]
        if responses:
            return "NO_CANCELLATION", False, reasons + ["no_cancelled_response"]
        return "NO_RESPONSE", False, reasons + ["no_response"]

    if responses and any(float(x.get("audio_duration_s") or 0) > 0 for x in responses):
        return "OK", True, reasons
    return "NO_RESPONSE", False, reasons + ["no_audio_response"]


def normal_metrics(r: dict) -> dict:
    if not r.get("responses"):
        return {}
    first = r["responses"][0]
    stage = first.get("stage_metrics") or {}
    s0 = stage.get("0") or {}
    s1 = stage.get("1") or {}
    stage2 = stage.get("2")
    return {
        "ttfa_request_ms": r.get("metrics", {}).get("ttfa_request_ms"),
        "ttfa_turn_ms": first.get("first_audio_after_final_commit_ms"),
        "rtf_gen": first.get("rtf_gen"),
        "rtf_stream": first.get("rtf_stream"),
        "audio_duration_s": first.get("audio_duration_s"),
        "max_chunk_gap_ms": max(first.get("chunk_gaps_ms") or [0]),
        "chunk_gaps_ms": first.get("chunk_gaps_ms") or [],
        "stage0_ttft_ms": s0.get("vllm_ttft_ms"),
        "stage0_tpot_ms": s0.get("vllm_tpot_ms"),
        "stage0_tokens_out": s0.get("num_tokens_out"),
        "stage1_gen_ms": s1.get("stage_gen_time_ms"),
        "stage1_tokens_out": s1.get("num_tokens_out"),
        "stage2_gen_ms": None if not isinstance(stage2, dict) else stage2.get("stage_gen_time_ms"),
        "stage2_status": "UNAVAILABLE" if not isinstance(stage2, dict) else "AVAILABLE",
        "response_status": first.get("status"),
        "transcript": first.get("transcript"),
    }


def chunk_timeline(r: dict) -> list[tuple[float, float]]:
    """[(arrival_ms_from_request_start, duration_ms)] for first response audio."""
    if not r.get("responses"):
        return []
    rid = r["responses"][0]["response_id"]
    origin = r.get("request_start_s")
    if origin is None:
        return []
    events_path = RAW / r["case_id"] / "events.jsonl"
    if not events_path.is_file():
        return []
    out = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") != "response.audio.delta":
            continue
        e_rid = e.get("response_id")
        if e_rid != rid:
            continue
        delta = e.get("delta") or e.get("audio")
        if not isinstance(delta, str) or not delta:
            continue
        try:
            raw = base64.b64decode(delta)
        except ValueError:
            continue
        samples = len(raw) // 2
        if samples <= 0:
            continue
        t = e.get("_client_received_at_s")
        if not isinstance(t, (int, float)):
            continue
        out.append(((t - origin) * 1000.0, samples / 24000.0 * 1000.0))
    return sorted(out)


def simulate_buffer(chunks: list[tuple[float, float]], initial_ms: int) -> dict:
    """SIMULATED playback buffer; no real device was used."""
    if not chunks:
        return {"initial_buffer_ms": initial_ms, "status": "NO_AUDIO"}
    first_arrival = chunks[0][0]
    buffer_ms = 0.0
    started = False
    start_time = None
    last_time = first_arrival
    underrun_total = 0.0
    underrun_count = 0
    for arrival, duration in chunks:
        # consume before this arrival
        if started:
            elapsed = max(0.0, arrival - last_time)
            if buffer_ms < elapsed:
                underrun_total += elapsed - buffer_ms
                underrun_count += 1
                buffer_ms = 0.0
            else:
                buffer_ms -= elapsed
        buffer_ms += duration
        if not started and buffer_ms >= initial_ms:
            started = True
            start_time = arrival
        last_time = arrival
    return {
        "initial_buffer_ms": initial_ms,
        "status": "SIMULATED",
        "first_play_delay_ms": None if start_time is None else round(start_time - first_arrival, 3),
        "underrun_total_ms": round(underrun_total, 3),
        "underrun_count": underrun_count,
        "final_buffer_ms": round(buffer_ms, 3),
    }


def interruption_proxy(r: dict) -> dict:
    starts = r.get("segment_start_offsets_ms") or []
    if len(starts) < 2:
        return {"status": "UNAVAILABLE_NO_SECOND_SEGMENT_START"}
    origin = r.get("request_start_s")
    if origin is None:
        return {"status": "UNAVAILABLE_NO_CLIENT_ORIGIN"}
    second_ms = float(starts[1])
    events_path = RAW / r["case_id"] / "events.jsonl"
    if not events_path.is_file():
        return {"status": "UNAVAILABLE_NO_EVENTS"}
    detect_ms = None
    cancel_ms = None
    new_created_ms = None
    first_rid = (r.get("responses") or [{}])[0].get("response_id")
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = e.get("_client_received_at_s")
        if not isinstance(t, (int, float)):
            continue
        rel = (t - origin) * 1000.0
        if rel < second_ms:
            continue
        et = e.get("type")
        meta = e.get("metadata") if isinstance(e.get("metadata"), dict) else {}
        reason = str(meta.get("reason") or "")
        if detect_ms is None and (
            et == "input_audio_buffer.speech_started"
            or (et == "overlap.decision" and "speech_started" in reason)
        ):
            detect_ms = rel
        if et == "response.done":
            resp = e.get("response") if isinstance(e.get("response"), dict) else {}
            if str(resp.get("status")) == "cancelled" and cancel_ms is None:
                cancel_ms = rel
        if et == "response.created" and e.get("response_id") != first_rid and new_created_ms is None:
            new_created_ms = rel
    return {
        "status": "PROXY_ONLY",
        "second_segment_start_ms": round(second_ms, 3),
        "detect_proxy_ms": None if detect_ms is None else round(detect_ms - second_ms, 3),
        "cancel_proxy_ms": None if cancel_ms is None else round(cancel_ms - second_ms, 3),
        "new_response_created_ms": None if new_created_ms is None else round(new_created_ms - second_ms, 3),
        "note": "detect/cancel are server-event proxies; no speaker-stop time",
    }


def wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return None


def input_activity(path: Path) -> dict:
    """Heuristic RMS activity; not an official VAD."""
    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            data = w.readframes(w.getnframes())
        import array
        samples = array.array("h")
        samples.frombytes(data)
        frame = max(1, int(sr * 0.02))
        rms_values = []
        for i in range(0, len(samples), frame):
            chunk = samples[i:i + frame]
            if not chunk:
                continue
            rms_values.append((sum(x * x for x in chunk) / len(chunk)) ** 0.5)
        if not rms_values:
            return {"status": "NO_AUDIO"}
        peak = max(rms_values)
        threshold = max(150.0, peak * 0.08)
        active = [i for i, x in enumerate(rms_values) if x >= threshold]
        last = active[-1] if active else 0
        return {
            "status": "HEURISTIC_RMS",
            "duration_s": round(len(samples) / sr, 3),
            "last_active_s": round(last * 0.02, 3),
            "tail_silence_s": round(max(0.0, len(samples) / sr - (last + 1) * 0.02), 3),
            "peak_rms": round(peak, 2),
            "threshold_rms": round(threshold, 2),
        }
    except Exception as exc:
        return {"status": "ERROR", "error": str(exc)}


def pause_analysis(case: dict, r: dict) -> dict:
    if case["kind"] != "pause":
        return {}
    wav = RUN / case["segments"][0]["wav"]
    duration = wav_duration(wav)
    pause_ms = float(case.get("pause_ms") or 0)
    if duration is None:
        return {"status": "NO_INPUT"}
    original = duration - pause_ms / 1000.0
    pause_start = original / 2.0
    pause_end = pause_start + pause_ms / 1000.0
    origin = r.get("request_start_s")
    events_path = RAW / r["case_id"] / "events.jsonl"
    speak_rel = []
    if origin is not None and events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "response.speak" and isinstance(e.get("_client_received_at_s"), (int, float)):
                speak_rel.append((e["_client_received_at_s"] - origin) * 1000.0)
    first = min(speak_rel) if speak_rel else None
    if first is None:
        label = "NO_SPEAK"
    elif first < pause_start * 1000.0:
        label = "SPEAK_BEFORE_PAUSE"
    elif first <= pause_end * 1000.0:
        label = "SPEAK_DURING_PAUSE"
    elif first < duration * 1000.0:
        label = "SPEAK_AFTER_PAUSE_BEFORE_END"
    else:
        label = "SPEAK_AFTER_INPUT_END"
    return {
        "status": "HEURISTIC",
        "input_duration_s": round(duration, 3),
        "pause_start_ms": round(pause_start * 1000.0, 3),
        "pause_end_ms": round(pause_end * 1000.0, 3),
        "first_speak_ms": None if first is None else round(first, 3),
        "label": label,
    }


def listen_speak_summary(r: dict) -> dict:
    events_path = RAW / r["case_id"] / "events.jsonl"
    if not events_path.is_file():
        return {"status": "UNAVAILABLE"}
    seq = []
    overlap_reasons = {}
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        et = e.get("type")
        if et in {"response.listen", "response.speak"}:
            seq.append(et)
        if et == "overlap.decision":
            meta = e.get("metadata") if isinstance(e.get("metadata"), dict) else {}
            reason = str(meta.get("reason") or "unknown")
            overlap_reasons[reason] = overlap_reasons.get(reason, 0) + 1
    return {
        "status": "EVENT_LEVEL_ONLY",
        "sequence": seq,
        "response_listen_count": sum(1 for x in seq if x == "response.listen"),
        "response_speak_count": sum(1 for x in seq if x == "response.speak"),
        "overlap_decision_reasons": overlap_reasons,
        "note": "No acoustic Listen/Speak interval or speaker-stop timestamp; not a true overlap metric.",
    }


def stats(values: list[float]) -> dict:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return summarize(vals)


def bucket(duration: float | None) -> str:
    if duration is None:
        return "unknown"
    if duration < 2.5:
        return "short_<2.5s"
    if duration < 4.5:
        return "medium_2.5-4.5s"
    return "long_>=4.5s"


def main() -> int:
    manifest = load_manifest()
    raw_results = load_results()
    enriched = []
    failures = []
    by_scenario: dict[str, list[dict]] = {}
    for r in raw_results:
        case = manifest.get(r["case_id"])
        if case is None:
            continue
        out, met, reasons = outcome(case, r)
        e = dict(r)
        e["outcome"] = out
        e["expected_met"] = met
        e["failure_reasons"] = reasons
        e["expected"] = case.get("expected")
        e["normal_metrics"] = normal_metrics(r)
        e["interruption_proxy"] = interruption_proxy(r) if case["kind"] in {"barge_in", "modify"} else None
        e["listen_speak"] = listen_speak_summary(r)
        e["pause_analysis"] = pause_analysis(case, r)
        first_wav = RUN / case["segments"][0]["wav"] if case.get("segments") else None
        e["input_activity"] = input_activity(first_wav) if first_wav is not None else {"status": "NO_INPUT"}
        e["input_duration_s"] = round(sum(
            wav_duration(RUN / s["wav"]) or 0.0 for s in case.get("segments", [])
        ), 3)
        e["playback_simulated"] = [
            simulate_buffer(chunk_timeline(r), b) for b in INITIAL_BUFFERS
        ]
        enriched.append(e)
        by_scenario.setdefault(case["scenario"], []).append(e)
        if not met:
            failures.append({
                "case_id": e["case_id"],
                "scenario": e["scenario"],
                "kind": e["kind"],
                "outcome": out,
                "functional_status": e.get("functional_status"),
                "counts": e.get("counts"),
                "precommit_speak": e.get("precommit_speak"),
                "session_errors": e.get("session_errors"),
                "client_error_events": e.get("client_error_events"),
                "responses": [
                    {
                        "status": x.get("status"),
                        "status_reason": x.get("status_reason"),
                        "audio_duration_s": x.get("audio_duration_s"),
                        "transcript": x.get("transcript"),
                    }
                    for x in e.get("responses", [])
                ],
                "reasons": reasons,
            })

    summary: dict = {
        "experiment": "EXP-DUPLEX-01",
        "status": "PILOT_AND_FORMAL_PARTIAL",
        "run_dir": str(RUN),
        "model": "MiniCPM-o 4.5 BASE",
        "n_cases": len(enriched),
        "scenarios": {},
        "data_availability": {
            "FullDuplexBench": "UNAVAILABLE_LOCAL_DATA (code present, audio/annotations not downloaded)",
            "AISHELL1_test": "USED (real_human)",
            "VoiceBench/sd-qa": "USED (real_or_unknown, 5 cases)",
            "TTS": "USED ONLY FOR D01/D05 AND LABELLED synthetic_tts",
        },
        "unavailable_metrics": [
            "TTAP: no real playback device (/dev/snd has no PCM device)",
            "PlaybackGap/underrun measured on device: unavailable; SIMULATED only",
            "InterruptionLatency: no actual playback stop timestamp",
            "Stage2 Code2Wav decode time: not exposed in per-request events",
        ],
    }

    for scenario, rows in sorted(by_scenario.items()):
        success = sum(1 for x in rows if x["expected_met"])
        n = len(rows)
        normal = [x["normal_metrics"] for x in rows if x["normal_metrics"]]
        scenario_summary = {
            "n": n,
            "success": success,
            "success_rate": success / n if n else None,
            "wilson_ci95": error_rate(success, n) if n else None,
            "outcomes": {k: sum(1 for x in rows if x["outcome"] == k) for k in sorted({x["outcome"] for x in rows})},
            "metrics": {
                key: stats([m.get(key) for m in normal])
                for key in [
                    "ttfa_request_ms",
                    "ttfa_turn_ms",
                    "rtf_gen",
                    "rtf_stream",
                    "audio_duration_s",
                    "max_chunk_gap_ms",
                    "stage0_ttft_ms",
                    "stage0_tpot_ms",
                    "stage1_gen_ms",
                ]
            },
            "peak_gpu": {
                gpu: {
                    "peak_memory_used_mib": max(
                        (x.get("peak_gpu", {}).get(gpu, {}).get("peak_memory_used_mib") or 0) for x in rows
                    ),
                    "max_temperature_c": max(
                        (x.get("peak_gpu", {}).get(gpu, {}).get("max_temperature_c") or 0) for x in rows
                    ),
                    "max_power_w": max(
                        (x.get("peak_gpu", {}).get(gpu, {}).get("max_power_w") or 0) for x in rows
                    ),
                }
                for gpu in ("0", "1")
            },
        }
        if scenario == "D02_varied_real_speech":
            scenario_summary["note"] = "D02 uses 25 AISHELL read-speech clips + 5 VoiceBench sd-qa questions; it is not a natural-dialogue corpus."
            buckets = {}
            for x in rows:
                d = x.get("input_duration_s")
                key = "short_<2.5s" if d is not None and d < 2.5 else ("medium_2.5-4.5s" if d is not None and d < 4.5 else "long_>=4.5s")
                buckets.setdefault(key, []).append(x["normal_metrics"])
            scenario_summary["input_length_buckets"] = {
                k: {
                    "n": len(v),
                    "ttfa_turn_ms": stats([m.get("ttfa_turn_ms") for m in v]),
                    "rtf_gen": stats([m.get("rtf_gen") for m in v]),
                }
                for k, v in sorted(buckets.items())
            }
        if scenario in {"D04_barge_in", "D05_modify_intent"}:
            proxies = [x.get("interruption_proxy") for x in rows if x.get("interruption_proxy")]
            scenario_summary["interruption_proxy"] = {
                "n": len(proxies),
                "detect_proxy_ms": stats([p.get("detect_proxy_ms") for p in proxies]),
                "cancel_proxy_ms": stats([p.get("cancel_proxy_ms") for p in proxies]),
                "new_response_created_ms": stats([p.get("new_response_created_ms") for p in proxies]),
                "note": "PROXY_ONLY; no actual speaker-stop timestamp",
            }
        summary["scenarios"][scenario] = scenario_summary

    # Pooled normal latency from D01/D02/D03 cases that returned audio.
    pooled = [x["normal_metrics"] for x in enriched if x["scenario"] in {"D01_fixed_greeting", "D02_varied_real_speech", "D03_pause_hesitation"} and x["normal_metrics"]]
    summary["pooled_normal"] = {
        "n": len(pooled),
        "metrics": {
            key: stats([m.get(key) for m in pooled])
            for key in [
                "ttfa_request_ms",
                "ttfa_turn_ms",
                "rtf_gen",
                "rtf_stream",
                "audio_duration_s",
                "max_chunk_gap_ms",
                "stage0_ttft_ms",
                "stage0_tpot_ms",
                "stage1_gen_ms",
            ]
        },
    }


    neg = [
        {
            "case_id": x["case_id"],
            "scenario": x["scenario"],
            "ttfa_turn_ms": x["normal_metrics"].get("ttfa_turn_ms"),
            "input_duration_s": x.get("input_duration_s"),
            "input_activity": x.get("input_activity"),
            "early_minus_tail_s": None if not x.get("input_activity") or x["input_activity"].get("tail_silence_s") is None
            else round((-x["normal_metrics"]["ttfa_turn_ms"] / 1000.0) - x["input_activity"]["tail_silence_s"], 3),
            "transcript": (x.get("responses") or [{}])[0].get("transcript"),
        }
        for x in enriched
        if (x.get("normal_metrics") or {}).get("ttfa_turn_ms") is not None
        and x["normal_metrics"]["ttfa_turn_ms"] < 0
    ]
    summary["negative_ttfa_turn"] = {
        "n": len(neg),
        "note": "Negative means first audio arrived before final commit. Check input activity/tail silence; do not call earlier better.",
        "cases": neg,
    }

    # Playback simulation aggregation.
    sim_rows = []
    for buf in INITIAL_BUFFERS:
        vals = [
            next((s for s in x["playback_simulated"] if s["initial_buffer_ms"] == buf), None)
            for x in enriched
            if x["scenario"] in {"D01_fixed_greeting", "D02_varied_real_speech", "D03_pause_hesitation"}
        ]
        vals = [v for v in vals if v and v.get("status") == "SIMULATED"]
        sim_rows.append({
            "initial_buffer_ms": buf,
            "n": len(vals),
            "first_play_delay_ms": stats([v.get("first_play_delay_ms") for v in vals]),
            "underrun_total_ms": stats([v.get("underrun_total_ms") for v in vals]),
            "underrun_count": stats([v.get("underrun_count") for v in vals]),
            "status": "SIMULATED_NOT_REAL_DEVICE",
        })
    summary["playback_simulation"] = sim_rows

    # Rebuild a complete event trace from raw events (strip audio payloads).
    with (RUN / "DUPLEX_EVENT_TRACE.jsonl").open("w", encoding="utf-8") as trace:
        for x in enriched:
            events_path = RAW / x["case_id"] / "events.jsonl"
            if not events_path.is_file():
                continue
            for line in events_path.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                e = strip_audio_payloads(e)
                e["case_id"] = x["case_id"]
                trace.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
    (RUN / "DUPLEX_CASE_RESULTS.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in enriched) + "\n",
        encoding="utf-8",
    )
    (RUN / "FAILURE_CASES.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in failures) + "\n",
        encoding="utf-8",
    )
    (RUN / "DUPLEX_METRIC_SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str)[:12000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
