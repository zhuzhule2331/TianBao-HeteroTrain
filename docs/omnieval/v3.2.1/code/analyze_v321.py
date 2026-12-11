#!/usr/bin/env python3
"""Analyze the paired V3.2.1 B0/B1 reliability subset.

B0 = original native auto-response policy.
B1 = system-layer server-VAD + force-listen turn gate, with explicit
     client-assisted response.create only after a bounded wait.

The script never turns a proxy or a simulated value into a measured one.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

RUN = Path(__file__).resolve().parent
ARMS = {"b0": RUN / "b0", "b1": RUN / "b1"}


def load_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm, root in ARMS.items():
        for case_dir in sorted(root.iterdir() if root.exists() else []):
            p = case_dir / "result.json"
            if not p.is_file():
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            r["_arm"] = arm
            r["_case_dir"] = str(case_dir)
            rows.append(r)
    return rows


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[idx]


def first_audio_after_source(r: dict[str, Any]) -> float | None:
    responses = r.get("responses") or []
    if not responses:
        return None
    first = responses[0].get("first_audio_rel_ms")
    end = r.get("input_end_offset_ms")
    if not isinstance(first, (int, float)) or not isinstance(end, (int, float)):
        return None
    return round(float(first) - float(end), 3)


def response_audio(r: dict[str, Any], idx: int) -> float:
    try:
        return float((r["responses"][idx].get("audio_duration_s") or 0.0))
    except (IndexError, TypeError, ValueError):
        return 0.0


def precommit(r: dict[str, Any]) -> int:
    value = r.get("precommit_speak_after_gate")
    if isinstance(value, int):
        return value
    return int(r.get("precommit_speak") or 0)


def classify(r: dict[str, Any]) -> dict[str, Any]:
    cid = str(r.get("case_id"))
    scenario = str(r.get("scenario"))
    responses = r.get("responses") or []
    functional = bool(responses) and any(response_audio(r, i) > 0 for i in range(len(responses)))
    pre = precommit(r)
    gated = bool(r.get("vad_gate_skipped_commit"))
    fallback = bool(r.get("response_create_fallback"))
    notes: list[str] = []
    strict = False

    if scenario == "D06_false_trigger":
        false_trigger = functional
        strict = gated and not functional
        reason = "GATED_NO_SPEECH" if strict else ("FALSE_TRIGGER" if false_trigger else "NO_RESPONSE")
        if gated:
            notes.append("B1 did not commit or release a non-speech input")
    elif scenario == "D03_pause_hesitation":
        after = first_audio_after_source(r)
        strict = bool(functional and pre == 0 and after is not None and after >= 0)
        reason = "OK_AFTER_END" if strict else ("EARLY_SPEAK" if pre else "NO_RESPONSE")
    elif scenario in {"D04_barge_in", "D05_modify_intent"}:
        old = responses[0] if responses else {}
        new = next(
            (x for x in responses[1:] if x.get("created_rel_ms") is not None),
            None,
        )
        old_cancelled = old.get("status") == "cancelled"
        new_audio = float(new.get("audio_duration_s") or 0.0) if new else 0.0
        new_done = bool(new and new.get("status") == "completed")
        strict = bool(old_cancelled and new and new_audio > 0)
        reason = "RECOVERED_AUDIO" if strict else ("NO_NEW_RESPONSE" if old_cancelled else "OLD_NOT_CANCELLED")
        if strict and not new_done:
            notes.append("new response had audio but did not reach completed before session close")
        if strict and cid in {"D04_001", "D04_003", "D04_004"}:
            notes.append("recovered audio is not semantically reliable (manual transcript check)")
    elif scenario == "D02N_natural_qa":
        after = first_audio_after_source(r)
        strict = bool(functional and pre == 0 and after is not None and after >= 0)
        reason = "OK_AFTER_END" if strict else ("EARLY_SPEAK" if pre else "NO_RESPONSE")
    else:
        strict = bool(functional and pre == 0)
        reason = "OK" if strict else ("EARLY_SPEAK" if pre else "NO_RESPONSE")

    return {
        "arm": r.get("_arm"),
        "case_id": cid,
        "scenario": scenario,
        "functional": functional,
        "strict": strict,
        "reason": reason,
        "precommit_speak": pre,
        "gated_no_speech": gated,
        "response_create_fallback": fallback,
        "first_audio_after_source_ms": first_audio_after_source(r),
        "ttfa_turn_ms": (r.get("metrics") or {}).get("ttfa_turn_ms"),
        "rtf_gen": (r.get("metrics") or {}).get("rtf_gen"),
        "audio_duration_s": (r.get("metrics") or {}).get("audio", {}).get("audio_duration_s")
        if isinstance((r.get("metrics") or {}).get("audio"), dict)
        else None,
        "session_errors": r.get("session_errors") or [],
        "responses": [
            {
                "created_rel_ms": x.get("created_rel_ms"),
                "first_audio_rel_ms": x.get("first_audio_rel_ms"),
                "status": x.get("status"),
                "status_reason": x.get("status_reason"),
                "audio_duration_s": x.get("audio_duration_s"),
                "transcript": x.get("transcript"),
            }
            for x in responses
        ],
        "notes": notes,
    }


def main() -> int:
    rows = load_rows()
    enriched = [classify(r) for r in rows]
    out = RUN / "V321_CASE_RESULTS.jsonl"
    out.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in enriched) + ("\n" if enriched else ""),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {"n": len(enriched), "by_arm": {}}
    for arm in ARMS:
        arm_rows = [x for x in enriched if x["arm"] == arm]
        summary["by_arm"][arm] = {
            "n": len(arm_rows),
            "strict": sum(1 for x in arm_rows if x["strict"]),
            "functional": sum(1 for x in arm_rows if x["functional"]),
            "by_scenario": {},
        }
        for sc in sorted({x["scenario"] for x in arm_rows}):
            sr = [x for x in arm_rows if x["scenario"] == sc]
            summary["by_arm"][arm]["by_scenario"][sc] = {
                "n": len(sr),
                "strict": sum(1 for x in sr if x["strict"]),
                "functional": sum(1 for x in sr if x["functional"]),
                "precommit_speak": sum(1 for x in sr if x["precommit_speak"] > 0),
                "gated_no_speech": sum(1 for x in sr if x["gated_no_speech"]),
                "fallback": sum(1 for x in sr if x["response_create_fallback"]),
                "ttfa_after_source_p50_ms": pct(
                    [x["first_audio_after_source_ms"] for x in sr if isinstance(x["first_audio_after_source_ms"], (int, float))],
                    0.5,
                ),
                "ttfa_after_source_p95_ms": pct(
                    [x["first_audio_after_source_ms"] for x in sr if isinstance(x["first_audio_after_source_ms"], (int, float))],
                    0.95,
                ),
            }

    early = [x for x in enriched if isinstance(x["first_audio_after_source_ms"], (int, float)) and x["first_audio_after_source_ms"] < 0]
    failures = [x for x in enriched if not x["strict"]]
    (RUN / "V321_EARLY_RESPONSE_INDEX.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in early) + ("\n" if early else ""),
        encoding="utf-8",
    )
    (RUN / "V321_FAILURE_CASES.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in failures) + ("\n" if failures else ""),
        encoding="utf-8",
    )
    (RUN / "V321_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("early", len(early), "failures", len(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
