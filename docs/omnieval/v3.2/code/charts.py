#!/usr/bin/env python3
"""Generate EXP-DUPLEX-01 charts from saved data only."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

RUN = Path(__file__).resolve().parent
OUT = RUN / "reports" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
MAGENTA = "#ee7fac"
RED = "#ec4647"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, RED]


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.figure.patch.set_facecolor(SURFACE)
    ax.tick_params(colors=INK2, labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c2c2c2")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name, tight=True):
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, bbox_inches="tight" if tight else None, facecolor=SURFACE)
    plt.close(fig)


def load_summary():
    return json.loads((RUN / "DUPLEX_METRIC_SUMMARY.json").read_text(encoding="utf-8"))


def load_results():
    p = RUN / "DUPLEX_CASE_RESULTS.jsonl"
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def values(rows, scenario, key):
    out = []
    for r in rows:
        if r.get("scenario") != scenario:
            continue
        v = (r.get("normal_metrics") or {}).get(key)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            out.append(float(v))
    return out


def box_strip(ax, groups, threshold, ylabel, title, unit=""):
    data = [g["values"] for g in groups]
    positions = list(range(len(groups)))
    bp = ax.boxplot(
        data, positions=positions, widths=0.45, patch_artist=True,
        showfliers=False, medianprops={"color": INK, "linewidth": 1.4},
        whiskerprops={"color": INK2}, capprops={"color": INK2},
        boxprops={"facecolor": "#f2f2f2", "edgecolor": INK2, "linewidth": 0.9},
    )
    rng = np.random.default_rng(7)
    for i, (g, vals) in enumerate(zip(groups, data)):
        if not vals:
            continue
        x = i + rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(x, vals, s=22, color=SERIES[i % len(SERIES)], alpha=0.9,
                   edgecolor=SURFACE, linewidth=0.5, zorder=3)
        ax.text(i, max(vals) + (max(vals) - min(vals) + 1e-9) * 0.04,
                f"n={len(vals)}", ha="center", va="bottom", fontsize=8, color=INK2)
    if threshold is not None:
        ax.axhline(threshold, color=RED, linewidth=1.2, linestyle="--", zorder=2)
        ax.text(len(groups) - 0.45, threshold, f"threshold {threshold}{unit}",
                color=RED, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(positions)
    ax.set_xticklabels([g["label"] for g in groups], color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)
    style(ax)


def architecture():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.set_facecolor(SURFACE)
    fig.patch.set_facecolor(SURFACE)

    def box(x, y, w, h, title, body, color):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                           linewidth=1.0, edgecolor=color, facecolor="#f7f9fc", zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top",
                fontsize=9, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.44, body, ha="center", va="top",
                fontsize=7.2, color=INK2, linespacing=1.3)

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                            linewidth=1.0, color=INK2, zorder=1)
        ax.add_patch(a)
        if label:
            ax.text(lx if lx is not None else (x1 + x2) / 2,
                    ly if ly is not None else (y1 + y2) / 2 + 0.08,
                    label, ha="center", va="bottom", fontsize=6.8, color=INK2)

    box(0.1, 3.2, 1.7, 1.5, "Client", "PCM16 16 kHz\nWebSocket events\nno playback device", BLUE)
    box(2.2, 3.2, 1.9, 1.5, "vLLM-Omni", "127.0.0.1:18030\n/v1/realtime?duplex=1\nsession_mode=duplex", AQUA)
    box(4.7, 3.7, 1.9, 1.2, "Stage0 Thinker", "GPU0 · BF16\nLLM text tokens", ORANGE)
    box(4.7, 2.0, 1.9, 1.2, "Stage1 Talker", "GPU1 · audio tokens\nKV 1 GiB budget", YELLOW)
    box(7.0, 2.0, 1.9, 1.2, "Stage2 Code2Wav", "GPU1 · HiFT/CFM\nCUDAGraph", MAGENTA)
    box(9.3, 3.2, 1.5, 1.5, "Audio out", "24 kHz mono\nclient-arrival\nonly", RED)

    arrow(1.8, 3.95, 2.2, 3.95, "audio", 2.0, 4.03)
    arrow(4.1, 4.15, 4.7, 4.35, "text", 4.38, 4.43)
    arrow(4.1, 3.75, 4.7, 2.85, "text", 4.35, 3.15)
    arrow(5.65, 3.7, 5.65, 3.2, "tokens", 5.72, 3.42)
    arrow(6.6, 2.6, 7.0, 2.6, "tokens", 6.8, 2.68)
    arrow(8.9, 2.75, 9.3, 3.65, "PCM", 9.08, 3.1)
    ax.text(5.5, 0.55, "GPU0: Thinker   |   GPU1: Talker + Code2Wav   |   module split, not PP=2   |   no NVLink",
            ha="center", fontsize=8.5, color=INK2)
    ax.set_title("Dual RTX 3090 native-duplex deployment (actual config)", loc="left",
                 fontsize=12, fontweight="bold", color=INK)
    save(fig, "duplex_architecture")


def gpu_utilization():
    p = RUN / "GPU_TELEMETRY_all.csv"
    if not p.is_file():
        p = RUN / "GPU_TELEMETRY.csv"
    if not p.is_file():
        return
    rows = []
    with p.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((r["timestamp"], int(r["gpu_index"]), float(r["utilization_gpu_pct"]),
                             float(r["memory_used_mib"]), float(r["temperature_c"]), float(r["power_w"])))
            except (ValueError, KeyError):
                continue
    if not rows:
        return
    # Collapse duplicate samples at the same timestamp by max.
    by = {}
    for ts, idx, util, mem, temp, power in rows:
        key = (ts, idx)
        prev = by.get(key, (util, mem, temp, power))
        by[key] = (max(prev[0], util), max(prev[1], mem), max(prev[2], temp), max(prev[3], power))
    times = sorted({k[0] for k in by})
    x = list(range(len(times)))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for idx, color, label in [(0, BLUE, "GPU0 Thinker"), (1, ORANGE, "GPU1 Talker/Code2Wav")]:
        y = [by.get((t, idx), (float("nan"),) * 4)[0] for t in times]
        ax.plot(x, y, color=color, linewidth=1.2, label=label)
    ax.set_xlabel("telemetry samples (500 ms)", color=INK2)
    ax.set_ylabel("GPU utilization (%)", color=INK2)
    ax.set_ylim(0, 105)
    ax.set_title("Per-GPU utilization during EXP-DUPLEX-01 (all batches; gaps between runs)",
                 loc="left", color=INK, fontsize=12, fontweight="bold")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "gpu_utilization")


def gpu_memory(summary):
    scenarios = list(summary["scenarios"])
    if not scenarios:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.36
    x = np.arange(len(scenarios))
    for j, (gpu, color, label) in enumerate([("0", BLUE, "GPU0 peak"), ("1", ORANGE, "GPU1 peak")]):
        vals = [
            (summary["scenarios"][s].get("peak_gpu", {}).get(gpu, {}) or {}).get("peak_memory_used_mib") or 0
            for s in scenarios
        ]
        ax.bar(x + (j - 0.5) * width, vals, width=width, color=color, label=label,
               edgecolor=SURFACE, linewidth=0.8)
        for xi, v in zip(x + (j - 0.5) * width, vals):
            if v:
                ax.text(xi, v + 150, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.axhline(24576, color=RED, linewidth=1.0, linestyle="--")
    ax.text(len(scenarios) - 0.5, 24576, "24 GiB", color=RED, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right", fontsize=8, color=INK2)
    ax.set_ylabel("peak memory.used (MiB)", color=INK2)
    ax.set_title("Peak device memory by scenario (includes display service on GPU1)", loc="left",
                 color=INK, fontsize=12, fontweight="bold")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "gpu_memory_peak")


def playback(summary):
    rows = summary.get("playback_simulation", [])
    if not rows:
        return
    x = [r["initial_buffer_ms"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    y = [r.get("first_play_delay_ms", {}).get("p95") for r in rows]
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=6)
    for xi, yi in zip(x, y):
        if yi is not None:
            ax.text(xi, yi + 5, f"{yi:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("initial buffer (ms)", color=INK2)
    ax.set_ylabel("first-play delay P95 (ms)", color=INK2)
    ax.set_ylim(bottom=0)
    ax.set_title("SIMULATED: first-play delay", loc="left", color=INK, fontsize=11, fontweight="bold")
    style(ax)
    ax = axes[1]
    y = [r.get("underrun_total_ms", {}).get("p50") for r in rows]
    ax.plot(x, y, color=ORANGE, linewidth=2, marker="o", markersize=6)
    for xi, yi in zip(x, y):
        if yi is not None:
            ax.text(xi, yi + max(y) * 0.03 + 1, f"{yi:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("initial buffer (ms)", color=INK2)
    ax.set_ylabel("underrun total P50 (ms)", color=INK2)
    ax.set_title("SIMULATED: underrun", loc="left", color=INK, fontsize=11, fontweight="bold")
    style(ax)
    fig.text(0.01, 0.98, "Virtual playback buffer; no real audio device used",
             ha="left", va="top", color=INK, fontsize=12, fontweight="bold")
    fig.subplots_adjust(top=0.80)
    save(fig, "playback_buffer", tight=False)


def distribution(rows, key, threshold, ylabel, title, name, unit=""):
    groups = []
    for scenario, label in [
        ("D01_fixed_greeting", "D01 greeting"),
        ("D02_varied_real_speech", "D02 varied"),
        ("D02N_natural_qa", "D02N natural QA"),
        ("D03_pause_hesitation", "D03 pause"),
    ]:
        vals = values(rows, scenario, key)
        if vals:
            groups.append({"label": label, "values": vals})
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(9, 4.2))
    box_strip(ax, groups, threshold, ylabel, title, unit)
    save(fig, name)


def stage_latency(rows):
    groups = []
    for key, label in [
        ("stage0_ttft_ms", "Stage0 TTFT"),
        ("stage1_gen_ms", "Stage1 Talker gen"),
        ("ttfa_turn_ms", "Client TTFA_turn"),
    ]:
        vals = []
        for r in rows:
            if r.get("scenario") not in {"D01_fixed_greeting", "D02_varied_real_speech", "D02N_natural_qa", "D03_pause_hesitation"}:
                continue
            v = (r.get("normal_metrics") or {}).get(key)
            if isinstance(v, (int, float)):
                vals.append(float(v))
        if vals:
            groups.append({"label": label, "values": vals})
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    box_strip(ax, groups, None, "milliseconds", "Stage / client latency distributions", "")
    save(fig, "stage_latency")


def optimization():
    p = RUN / "OPTIMIZATION_SUMMARY.json"
    if not p.is_file():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("status") != "COMPLETE":
        return
    keys = [("ttfa_turn_ms", "TTFA_turn"), ("rtf_gen", "RTF_gen")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (key, label) in zip(axes, keys):
        b0 = d["b0"]["metrics"][key]["p50"]
        b1 = d["b1"]["metrics"][key]["p50"]
        ax.bar([0, 1], [b0, b1], color=[BLUE, ORANGE], width=0.5)
        for i, v in enumerate([b0, b1]):
            ax.text(i, v + (max(b0, b1) * 0.02 + 1e-9), f"{v:.3f}", ha="center",
                    va="bottom", fontsize=9, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["B0 200 ms", "B1 100 ms"], color=INK2)
        ax.set_ylabel(label, color=INK2)
        ax.set_title(f"{label} P50", loc="left", color=INK, fontsize=11, fontweight="bold")
        style(ax)
    fig.suptitle("Single-variable client input chunk comparison (N=10, not formal)",
                 x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    save(fig, "optimization")


def interruption(rows):
    case = next((r for r in rows if r.get("scenario") == "D04_barge_in" and
                 any(str(x.get("status")) == "cancelled" for x in (r.get("responses") or []))), None)
    if not case:
        return
    origin = case.get("request_start_s")
    events_path = RUN / "raw" / case["case_id"] / "events.jsonl"
    if origin is None or not events_path.is_file():
        return
    points = []
    seen = set()
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = e.get("_client_received_at_s")
        if not isinstance(t, (int, float)):
            continue
        et = e.get("type")
        meta = e.get("metadata") if isinstance(e.get("metadata"), dict) else {}
        reason = str(meta.get("reason") or "")
        if et == "response.speak":
            key = "response.speak"
        elif et == "input_audio_buffer.speech_started":
            key = "input speech_started"
        elif et == "overlap.decision" and "speech_started" in reason:
            key = "server_vad_speech_started"
        elif et == "response.done":
            resp = e.get("response") if isinstance(e.get("response"), dict) else {}
            if str(resp.get("status")) != "cancelled":
                continue
            key = "old response cancelled"
        else:
            continue
        if key in seen:
            continue
        seen.add(key)
        points.append(((t - origin) * 1000.0, key))
    starts = case.get("segment_start_offsets_ms") or []
    if len(starts) >= 2:
        points.append((float(starts[1]), "second segment starts"))
    points.sort()
    if not points:
        return
    max_t = max(p[0] for p in points)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(-100, max_t * 1.05)
    ax.set_ylim(-1.8, 1.8)
    ax.axhline(0.4, color="#c2c2c2", linewidth=1)
    colors = {
        "response.speak": BLUE,
        "input speech_started": ORANGE,
        "server_vad_speech_started": AQUA,
        "old response cancelled": RED,
        "second segment starts": ORANGE,
    }
    for i, (t, label) in enumerate(points, 1):
        top = 0.9 + ((i - 1) % 4) * 0.28
        ax.plot([t, t], [0.4, top], color=colors.get(label, INK2), linewidth=1.2, alpha=0.85)
        ax.scatter([t], [top], color=colors.get(label, INK2), s=45, zorder=3, edgecolor=SURFACE)
        ax.text(t, top + 0.10, str(i), ha="center", va="bottom", fontsize=8, color=INK)
    listing = "\n".join(f"{i}. {t:.0f} ms  {label}" for i, (t, label) in enumerate(points, 1))
    ax.text(0, -1.7, listing, ha="left", va="bottom", fontsize=8, color=INK2, linespacing=1.45)
    ax.set_yticks([])
    ax.set_xlabel("client monotonic time from request start (ms)", color=INK2)
    ax.set_title(f"Interruption event chain — {case['case_id']} (server events; no speaker-stop timestamp)",
                 loc="left", color=INK, fontsize=11, fontweight="bold")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    save(fig, "interruption_timeline")


def main():
    summary = load_summary()
    rows = load_results()
    architecture()
    distribution(rows, "ttfa_turn_ms", 1200, "TTFA_turn (ms)", "TTFA_turn distribution", "ttfa_distribution", " ms")
    distribution(rows, "rtf_gen", 1.0, "RTF_gen", "RTF_gen distribution", "rtf_distribution", "")
    gpu_utilization()
    gpu_memory(summary)
    playback(summary)
    stage_latency(rows)
    optimization()
    interruption(rows)
    print("charts written to", OUT)


if __name__ == "__main__":
    main()
