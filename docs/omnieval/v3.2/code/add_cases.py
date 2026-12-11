#!/usr/bin/env python3
"""Add the 30-case mixed scenario set and one extra case per D03-D06."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

RUN = Path(__file__).resolve().parent
IN = RUN / "inputs"
VOICEBENCH = Path("/workspace/benchmark/datasets/audio/VoiceBench/sd-qa/usa-00000-of-00001.parquet")
MANIFEST = RUN / "DUPLEX_CASE_MANIFEST.jsonl"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode(audio: dict, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="int16", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    if sr != target_sr:
        from scipy.signal import resample_poly

        g = math.gcd(sr, target_sr)
        data = np.clip(np.round(resample_poly(data.astype(np.float32), target_sr // g, sr // g)), -32768, 32767).astype(np.int16)
        sr = target_sr
    return data, sr


def write(path: Path, pcm: np.ndarray, sr: int = 16000) -> dict:
    sf.write(path, np.asarray(pcm, dtype=np.int16), sr, subtype="PCM_16")
    return {"path": str(path), "duration_s": round(len(pcm) / sr, 3), "sha256": sha256(path)}


def main() -> int:
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    have = {r["case_id"] for r in rows}

    # 5 more VoiceBench questions (total 10 natural QA).
    extracted = []
    pf = pq.ParquetFile(VOICEBENCH)
    for batch in pf.iter_batches(batch_size=64, columns=["audio", "prompt", "reference"]):
        d = batch.to_pydict()
        for audio, prompt, ref in zip(d["audio"], d["prompt"], d["reference"]):
            pcm, sr = decode(audio)
            dur = len(pcm) / sr
            if 2.0 <= dur <= 8.0:
                extracted.append((pcm, sr, prompt, ref, dur))
                if len(extracted) >= 10:
                    break
        if len(extracted) >= 10:
            break
    if len(extracted) < 10:
        raise RuntimeError("not enough VoiceBench questions")
    for i, (pcm, sr, prompt, ref, dur) in enumerate(extracted):
        path = IN / f"voicebench_nat_{i:02d}.wav"
        info = write(path, pcm, sr)
        # Existing first 5 already exist as voicebench_sdqa_00..04; create D02N rows from nat files.
        cid = f"D02N_{i+1:03d}"
        if cid in have:
            continue
        rows.append({
            "case_id": cid,
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D02N_natural_qa",
            "kind": "normal",
            "segments": [{"wav": f"inputs/{path.name}", "wait_for": None, "commit_after": False}],
            "final_commit": True,
            "authenticity": "real_or_unknown",
            "source": "VoiceBench/sd-qa",
            "prompt_text": prompt,
            "expected_reference": ref,
            "expected": "response_to_natural_question",
            "notes": f"duration={dur:.3f}s; speaker provenance not independently verified",
        })

    # D03_005: 1500 ms inserted pause.
    base = IN / "aishell_BAC009S0916W0426.wav"
    pcm, sr = sf.read(base, dtype="int16")
    pause = np.zeros(int(sr * 1.5), dtype=np.int16)
    cut = len(pcm) // 2
    p = IN / "pause_05_1500ms.wav"
    info = write(p, np.concatenate([pcm[:cut], pause, pcm[cut:]]), sr)
    if "D03_005" not in have:
        rows.append({
            "case_id": "D03_005",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D03_pause_hesitation",
            "kind": "pause",
            "segments": [{"wav": f"inputs/{p.name}", "wait_for": None, "commit_after": False}],
            "final_commit": True,
            "authenticity": "constructed_real_human_with_inserted_silence",
            "source": "AISHELL1_test:constructed",
            "prompt_text": "constructed from AISHELL1_test with 1.5 s silence",
            "pause_ms": 1500,
            "expected": "no_speak_during_pause",
            "notes": "fifth pause smoke; silence inserted at midpoint",
        })

    # D04_005 / D05_005 using VoiceBench nat_00 + an AISHELL short clip.
    first = IN / "voicebench_nat_00.wav"
    second = IN / "aishell_BAC009S0908W0124.wav"
    if "D04_005" not in have:
        rows.append({
            "case_id": "D04_005",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D04_barge_in",
            "kind": "barge_in",
            "segments": [
                {"wav": f"inputs/{first.name}", "wait_for": "response.speak", "commit_after": False},
                {"wav": f"inputs/{second.name}", "wait_for": None, "commit_after": True},
            ],
            "final_commit": True,
            "authenticity": "real_human_or_unknown",
            "source": "VoiceBench/sd-qa + AISHELL1_test",
            "prompt_text": "VoiceBench question",
            "barge_in_text": "AISHELL real speech",
            "expected": "old_response_stops_and_new_turn_handled",
            "notes": "fifth barge-in smoke; real speech second segment",
        })
    if "D05_005" not in have:
        rows.append({
            "case_id": "D05_005",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D05_modify_intent",
            "kind": "modify",
            "segments": [
                {"wav": f"inputs/{first.name}", "wait_for": "response.speak", "commit_after": False},
                {"wav": "inputs/tts_cancel_16k.wav", "wait_for": None, "commit_after": True},
            ],
            "final_commit": True,
            "authenticity": "mixed_real_or_unknown + synthetic_tts",
            "source": "VoiceBench/sd-qa + cached TTS",
            "prompt_text": "VoiceBench question",
            "barge_in_text": "取消之后可以继续说话。",
            "expected": "old_response_stops_and_new_instruction_used",
            "notes": "fifth modify-intent smoke; TTS labelled synthetic",
        })

    # D06_silence_3s.
    p = IN / "silence_3s.wav"
    info = write(p, np.zeros(3 * 16000, dtype=np.int16))
    if "D06_silence_3s" not in have:
        rows.append({
            "case_id": "D06_silence_3s",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D06_false_trigger",
            "kind": "false_trigger",
            "segments": [{"wav": f"inputs/{p.name}", "wait_for": None, "commit_after": True}],
            "final_commit": True,
            "authenticity": "synthetic_silence",
            "source": "generated",
            "expected": "no_response",
            "notes": "fifth false-trigger smoke; 3 s silence",
        })

    MANIFEST.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    print({"total_cases": len(rows), "added": len(rows) - len(have)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
