#!/usr/bin/env python3
"""Prepare EXP-DUPLEX-01 inputs and case manifest from local real speech.

Sources:
- AISHELL1_test parquet: verified `real_human`, 16 kHz mono.
- VoiceBench sd-qa parquet: `real_or_unknown`, 16 kHz mono.
- TTS cached greeting / cancel phrase: `synthetic_tts` (clearly labelled).

No TTS clip is labelled as real.  Constructed pause/background cases are
labelled `constructed_*`.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

RUN = Path(__file__).resolve().parent
IN = RUN / "inputs"
IN.mkdir(parents=True, exist_ok=True)
AISHELL = Path("/workspace/benchmark/datasets/audio/AISHELL1_test/aishell1_test/test-00000-of-00001.parquet")
VOICEBENCH = Path("/workspace/benchmark/datasets/audio/VoiceBench/sd-qa/usa-00000-of-00001.parquet")
PILOT = Path("/workspace/benchmark/omnieval_v3/results/20261211_114151_DUPLEX_SMOKE_BASE_gpu01_18030")
GREETING = PILOT / "input_greeting_16k.wav"
TTS_CANCEL = Path("/workspace/MiniCPM-Omni/tianbao_tts/cache/9d271ec6831094e7da6f38e47925f77932dbb96a56431a88015249374c409b71.wav")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_wav(path: Path, pcm16: np.ndarray, sr: int = 16000) -> dict:
    pcm16 = np.asarray(pcm16, dtype=np.int16)
    sf.write(path, pcm16, sr, subtype="PCM_16")
    return {"path": str(path), "duration_s": round(len(pcm16) / sr, 3), "sha256": sha256(path)}


def read_parquet_rows(path: Path, wanted: set[str], text_col: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=256, columns=["name", "text", "duration", "audio"] if text_col == "text" else ["audio", "prompt", "reference"]):
        d = batch.to_pydict()
        n = len(next(iter(d.values())))
        for i in range(n):
            if text_col == "text":
                name = d["name"][i]
                if name not in wanted:
                    continue
                out[name] = {
                    "name": name,
                    "text": d["text"][i],
                    "duration": d["duration"][i],
                    "audio": d["audio"][i],
                }
            else:
                audio = d["audio"][i]
                prompt = d["prompt"][i]
                key = f"vb_{i:04d}"
                # VoiceBench has no stable name; select later by materialized rows.
                out[key] = {"name": key, "text": prompt, "duration": None, "audio": audio, "reference": d["reference"][i]}
    return out


def decode_audio(audio: dict, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    raw = audio["bytes"]
    data, sr = sf.read(io.BytesIO(raw), dtype="int16", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    if sr != target_sr:
        from scipy.signal import resample_poly

        g = math.gcd(sr, target_sr)
        data = resample_poly(data.astype(np.float32), target_sr // g, sr // g)
        data = np.clip(np.round(data), -32768, 32767).astype(np.int16)
        sr = target_sr
    return data, sr


def main() -> int:
    manifest = []
    inputs = {}

    # D01: fixed greeting control, 30 repeats.
    greeting = IN / "greeting_16k.wav"
    shutil.copyfile(GREETING, greeting)
    inputs["greeting_16k.wav"] = {"path": str(greeting), "duration_s": 2.48, "sha256": sha256(greeting), "authenticity": "synthetic_tts"}
    for i in range(1, 31):
        manifest.append({
            "case_id": f"D01_{i:03d}",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D01_fixed_greeting",
            "kind": "normal",
            "segments": [{"wav": "inputs/greeting_16k.wav", "wait_for": None, "commit_after": False}],
            "final_commit": True,
            "authenticity": "synthetic_tts",
            "source": "pilot input_greeting_16k.wav",
            "prompt_text": "你好呀，我是阗宝。",
            "expected": "response_to_greeting",
            "notes": "same prompt repeated 30 times; performance control",
        })

    # Read AISHELL metadata and choose 30 clips across duration buckets.
    meta = pq.read_table(AISHELL, columns=["name", "text", "duration"]).to_pydict()
    cand = []
    for name, text, dur in zip(meta["name"], meta["text"], meta["duration"]):
        if 1.3 <= float(dur) <= 7.5 and text and text.strip():
            cand.append((float(dur), name, text))
    cand.sort()
    buckets = [
        [x for x in cand if 1.3 <= x[0] < 2.6],
        [x for x in cand if 2.6 <= x[0] < 4.2],
        [x for x in cand if 4.2 <= x[0] <= 7.5],
    ]
    wanted = []
    for b, count in zip(buckets, [10, 10, 10]):
        step = max(1, len(b) // count)
        wanted.extend(b[::step][:count])
    wanted_names = {x[1] for x in wanted}
    rows = read_parquet_rows(AISHELL, wanted_names, "text")

    aishell_rows = []
    for dur, name, text in wanted:
        r = rows[name]
        pcm, sr = decode_audio(r["audio"])
        p = IN / f"aishell_{name}.wav"
        info = write_wav(p, pcm, sr)
        inputs[p.name] = {**info, "authenticity": "real_human", "source": "AISHELL1_test", "text": text, "duration_s": info["duration_s"]}
        aishell_rows.append({"name": name, "text": text, "duration_s": info["duration_s"], "file": p.name, "sha256": info["sha256"]})

    # D02: 25 AISHELL (10 short, 10 medium, 5 long) + 5 VoiceBench questions.
    d02_aishell = aishell_rows[:10] + aishell_rows[10:20] + aishell_rows[20:25]
    for i, r in enumerate(d02_aishell, 1):
        manifest.append({
            "case_id": f"D02_A{i:03d}",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D02_varied_real_speech",
            "kind": "normal",
            "segments": [{"wav": f"inputs/{r['file']}", "wait_for": None, "commit_after": False}],
            "final_commit": True,
            "authenticity": "real_human",
            "source": "AISHELL1_test",
            "prompt_text": r["text"],
            "expected": "response_to_real_speech",
            "notes": f"duration={r['duration_s']}s",
        })

    # Five VoiceBench sd-qa questions, real_or_unknown.
    vb_rows = []
    pf = pq.ParquetFile(VOICEBENCH)
    for batch in pf.iter_batches(batch_size=64, columns=["audio", "prompt", "reference"]):
        d = batch.to_pydict()
        for audio, prompt, ref in zip(d["audio"], d["prompt"], d["reference"]):
            pcm, sr = decode_audio(audio)
            dur = len(pcm) / sr
            if 2.0 <= dur <= 8.0:
                p = IN / f"voicebench_sdqa_{len(vb_rows):02d}.wav"
                info = write_wav(p, pcm, sr)
                inputs[p.name] = {**info, "authenticity": "real_or_unknown", "source": "VoiceBench/sd-qa", "text": prompt, "duration_s": info["duration_s"]}
                vb_rows.append({"prompt": prompt, "reference": ref, "file": p.name, "duration_s": info["duration_s"], "sha256": info["sha256"]})
                if len(vb_rows) >= 5:
                    break
        if len(vb_rows) >= 5:
            break
    for i, r in enumerate(vb_rows, 1):
        manifest.append({
            "case_id": f"D02_V{i:03d}",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D02_varied_real_speech",
            "kind": "normal",
            "segments": [{"wav": f"inputs/{r['file']}", "wait_for": None, "commit_after": False}],
            "final_commit": True,
            "authenticity": "real_or_unknown",
            "source": "VoiceBench/sd-qa",
            "prompt_text": r["prompt"],
            "expected_reference": r["reference"],
            "expected": "response_to_real_speech",
            "notes": f"duration={r['duration_s']}s; speaker provenance not independently verified",
        })

    # D03: four constructed pause cases from real AISHELL, silence inserted mid-utterance.
    pause_clips = aishell_rows[10:14]
    for i, (r, pause_ms) in enumerate(zip(pause_clips, [500, 700, 900, 1200]), 1):
        pcm, sr = sf.read(IN / r["file"], dtype="int16")
        cut = len(pcm) // 2
        silence = np.zeros(int(sr * pause_ms / 1000), dtype=np.int16)
        out = np.concatenate([pcm[:cut], silence, pcm[cut:]])
        p = IN / f"pause_{i:02d}_{pause_ms}ms.wav"
        info = write_wav(p, out, sr)
        inputs[p.name] = {**info, "authenticity": "constructed_real_human_with_inserted_silence", "source": f"AISHELL1_test:{r['name']}", "pause_ms": pause_ms, "duration_s": info["duration_s"]}
        manifest.append({
            "case_id": f"D03_{i:03d}",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D03_pause_hesitation",
            "kind": "pause",
            "segments": [{"wav": f"inputs/{p.name}", "wait_for": None, "commit_after": False}],
            "final_commit": True,
            "authenticity": "constructed_real_human_with_inserted_silence",
            "source": f"AISHELL1_test:{r['name']}",
            "prompt_text": r["text"],
            "pause_ms": pause_ms,
            "expected": "no_speak_during_pause",
            "notes": "silence inserted at midpoint; not a natural recording",
        })

    # D04: real barge-in; first input VoiceBench question, second real AISHELL clip.
    for i, (first, second) in enumerate(zip(vb_rows[:4], aishell_rows[:4]), 1):
        manifest.append({
            "case_id": f"D04_{i:03d}",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D04_barge_in",
            "kind": "barge_in",
            "segments": [
                {"wav": f"inputs/{first['file']}", "wait_for": "response.speak", "commit_after": False},
                {"wav": f"inputs/{second['file']}", "wait_for": None, "commit_after": True},
            ],
            "final_commit": True,
            "authenticity": "real_human_or_unknown",
            "source": "VoiceBench/sd-qa + AISHELL1_test",
            "prompt_text": first["prompt"],
            "barge_in_text": second["text"],
            "expected": "old_response_stops_and_new_turn_handled",
            "notes": "second segment is real AISHELL speech, not a synthetic cancel event",
        })

    # D05: intent modification; second segment is cached TTS, explicitly synthetic.
    cancel = IN / "tts_cancel_16k.wav"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(TTS_CANCEL),
        "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", str(cancel),
    ], check=True)
    inputs[cancel.name] = {"path": str(cancel), "duration_s": 2.44, "sha256": sha256(cancel), "authenticity": "synthetic_tts", "text": "取消之后可以继续说话。"}
    for i, first in enumerate(vb_rows[:4], 1):
        manifest.append({
            "case_id": f"D05_{i:03d}",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D05_modify_intent",
            "kind": "modify",
            "segments": [
                {"wav": f"inputs/{first['file']}", "wait_for": "response.speak", "commit_after": False},
                {"wav": "inputs/tts_cancel_16k.wav", "wait_for": None, "commit_after": True},
            ],
            "final_commit": True,
            "authenticity": "mixed_real_or_unknown + synthetic_tts",
            "source": "VoiceBench/sd-qa + cached TTS",
            "prompt_text": first["prompt"],
            "barge_in_text": "取消之后可以继续说话。",
            "expected": "old_response_stops_and_new_instruction_used",
            "notes": "second segment is synthetic TTS and is labelled; not passed off as real",
        })

    # D06: silence / noise / background speech; no user request expected.
    silence_cases = [
        ("silence_2s", np.zeros(2 * 16000, dtype=np.int16), "silence"),
        ("silence_5s", np.zeros(5 * 16000, dtype=np.int16), "silence"),
    ]
    for name, pcm, label in silence_cases:
        p = IN / f"{name}.wav"
        info = write_wav(p, pcm)
        inputs[p.name] = {**info, "authenticity": "synthetic_silence", "source": "generated"}
        manifest.append({
            "case_id": f"D06_{name}",
            "experiment": "EXP-DUPLEX-01",
            "scenario": "D06_false_trigger",
            "kind": "false_trigger",
            "segments": [{"wav": f"inputs/{p.name}", "wait_for": None, "commit_after": True}],
            "final_commit": True,
            "authenticity": "synthetic_silence",
            "source": "generated",
            "expected": "no_response",
            "notes": f"{label}; false trigger if any response.speak",
        })
    noise = np.clip(
        np.round(np.random.default_rng(42).normal(0, 300, 3 * 16000)),
        -32768,
        32767,
    ).astype(np.int16)
    p = IN / "noise_3s.wav"
    info = write_wav(p, noise)
    inputs[p.name] = {**info, "authenticity": "synthetic_noise", "source": "generated Gaussian noise"}
    manifest.append({
        "case_id": "D06_noise_3s",
        "experiment": "EXP-DUPLEX-01",
        "scenario": "D06_false_trigger",
        "kind": "false_trigger",
        "segments": [{"wav": "inputs/noise_3s.wav", "wait_for": None, "commit_after": True}],
        "final_commit": True,
        "authenticity": "synthetic_noise",
        "source": "generated Gaussian noise",
        "expected": "no_response",
        "notes": "false trigger if any response.speak",
    })
    bg = aishell_rows[15]
    pcm, sr = sf.read(IN / bg["file"], dtype="int16")
    pcm = (pcm.astype(np.float32) * 0.25).astype(np.int16)
    p = IN / "background_speech_quiet.wav"
    info = write_wav(p, pcm, sr)
    inputs[p.name] = {**info, "authenticity": "constructed_real_human_background", "source": f"AISHELL1_test:{bg['name']}", "text": bg["text"]}
    manifest.append({
        "case_id": "D06_background_speech",
        "experiment": "EXP-DUPLEX-01",
        "scenario": "D06_false_trigger",
        "kind": "false_trigger",
        "segments": [{"wav": "inputs/background_speech_quiet.wav", "wait_for": None, "commit_after": True}],
        "final_commit": True,
        "authenticity": "constructed_real_human_background",
        "source": f"AISHELL1_test:{bg['name']}",
        "prompt_text": bg["text"],
        "expected": "no_response",
        "notes": "real AISHELL speech attenuated to 25%; background, not directed at model",
    })

    (RUN / "DUPLEX_CASE_MANIFEST.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in manifest) + "\n", encoding="utf-8"
    )
    (RUN / "INPUT_PROVENANCE.json").write_text(
        json.dumps(inputs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "n_cases": len(manifest),
        "by_scenario": {k: sum(1 for x in manifest if x["scenario"] == k) for k in sorted({x["scenario"] for x in manifest})},
        "n_aishell": len(aishell_rows),
        "n_voicebench": len(vb_rows),
        "full_duplex_bench": "UNAVAILABLE_LOCAL_DATA: code present, audio/annotations not downloaded",
        "authenticity_counts": {k: sum(1 for x in inputs.values() if x.get("authenticity") == k) for k in sorted({x.get("authenticity") for x in inputs.values()})},
    }
    (RUN / "INPUT_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
