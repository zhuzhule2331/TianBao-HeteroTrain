#!/usr/bin/env python3
"""Charts for the V3.2.1 reliability increment.

All values come from local B0/B1 result JSON or the frozen V3.2 summary.
No simulated benefit curve is drawn.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RUN = Path(__file__).resolve().parent
OUT = RUN / "charts"
OUT.mkdir(exist_ok=True)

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


def setup(ax):
    ax.set_facecolor(SURFACE)
    ax.figure.patch.set_facecolor(SURFACE)
    ax.tick_params(colors=INK2, labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c2c2c2")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)


def save(fig, name, tight=True):
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, bbox_inches="tight" if tight else None, facecolor=SURFACE)
    plt.close(fig)


def load(arm: str):
    root = RUN / arm
    rows = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        p = d / "result.json"
        if p.is_file():
            r = json.loads(p.read_text(encoding="utf-8"))
            r["_dir"] = d
            rows.append(r)
    return rows


def strict_count(rows, scenario):
    vals = [r for r in rows if r.get("scenario") == scenario]
    out = 0
    for r in vals:
        res = r.get("responses") or []
        pre = int(r.get("precommit_speak_after_gate", r.get("precommit_speak") or 0))
        if scenario == "D06_false_trigger":
            out += bool(r.get("vad_gate_skipped_commit") and not res)
        elif scenario in {"D04_barge_in", "D05_modify_intent"}:
            old = res[0] if res else {}
            new = next((x for x in res[1:] if x.get("created_rel_ms") is not None), None)
            out += bool(old.get("status") == "cancelled" and new and (new.get("audio_duration_s") or 0) > 0)
        else:
            first = res[0].get("first_audio_rel_ms") if res else None
            end = r.get("input_end_offset_ms")
            out += bool(pre == 0 and res and isinstance(first, (int, float)) and isinstance(end, (int, float)) and first >= end)
    return out, len(vals)


b0 = load("b0")
b1 = load("b1")
scenarios = [
    ("D02N_natural_qa", "D02N\nnatural QA"),
    ("D03_pause_hesitation", "D03\npause"),
    ("D04_barge_in", "D04\nbarge-in"),
    ("D05_modify_intent", "D05\nmodify"),
    ("D06_false_trigger", "D06\nfalse trigger"),
]

# 1. Strict/transport success.
fig, ax = plt.subplots(figsize=(8.2, 3.6))
setup(ax)
labels = [s[1] for s in scenarios]
x = range(len(scenarios))
w = 0.36
b0v = [strict_count(b0, s[0])[0] for s in scenarios]
b1v = [strict_count(b1, s[0])[0] for s in scenarios]
ns = [strict_count(b1, s[0])[1] for s in scenarios]
ax.bar([i - w / 2 for i in x], b0v, width=w, color=BLUE, label="B0 native policy", edgecolor=SURFACE)
ax.bar([i + w / 2 for i in x], b1v, width=w, color=ORANGE, label="B1 VAD/turn gate", edgecolor=SURFACE)
for i, (a, b, n) in enumerate(zip(b0v, b1v, ns)):
    ax.text(i - w / 2, a + 0.06, str(a), ha="center", va="bottom", fontsize=8, color=INK2)
    ax.text(i + w / 2, b + 0.06, str(b), ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_xticks(list(x))
ax.set_xticklabels(labels, color=INK2, fontsize=9)
ax.set_ylabel("strict passes", color=INK2)
ax.set_ylim(0, max(max(b0v), max(b1v)) + 1.0)
ax.set_title("Paired reliability subset: strict outcome by scenario", loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)
ax.legend(frameon=False, loc="upper right", fontsize=8)
save(fig, "reliability_comparison")

# 2. Early speech before source end.
fig, ax = plt.subplots(figsize=(6.4, 3.2))
setup(ax)
sub = ["D02N_natural_qa", "D03_pause_hesitation"]
labels = ["D02N natural QA", "D03 pause"]
b0e = [sum(1 for r in b0 if r.get("scenario") == s and int(r.get("precommit_speak_after_gate", r.get("precommit_speak") or 0)) > 0) for s in sub]
b1e = [sum(1 for r in b1 if r.get("scenario") == s and int(r.get("precommit_speak_after_gate", r.get("precommit_speak") or 0)) > 0) for s in sub]
ns = [sum(1 for r in b1 if r.get("scenario") == s) for s in sub]
x = range(len(sub))
w = 0.36
ax.bar([i - w / 2 for i in x], b0e, width=w, color=BLUE, label="B0", edgecolor=SURFACE)
ax.bar([i + w / 2 for i in x], b1e, width=w, color=ORANGE, label="B1", edgecolor=SURFACE)
for i, n in enumerate(ns):
    ax.text(i - w / 2, b0e[i] + 0.06, str(b0e[i]), ha="center", va="bottom", fontsize=8, color=INK2)
    ax.text(i + w / 2, b1e[i] + 0.06, str(b1e[i]), ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_xticks(list(x))
ax.set_xticklabels(labels, color=INK2)
ax.set_ylabel("cases speaking before source end", color=INK2)
ax.set_ylim(0, max(max(b0e), max(b1e), 1) + 1.0)
ax.set_title("Early speech before the source clip ends", loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)
ax.legend(frameon=False, loc="upper right", fontsize=8)
save(fig, "early_response_gate")

# 3. D06 false triggers by case.
fig, ax = plt.subplots(figsize=(7.2, 3.2))
setup(ax)
ids = sorted({r.get("case_id") for r in b1 if r.get("scenario") == "D06_false_trigger"} | {r.get("case_id") for r in b0 if r.get("scenario") == "D06_false_trigger"})
labels = [i.replace("D06_", "") for i in ids]
b0f = [int(any((r.get("responses") or []) for r in b0 if r.get("case_id") == i)) for i in ids]
b1f = [int(any((r.get("responses") or []) for r in b1 if r.get("case_id") == i)) for i in ids]
x = range(len(ids))
w = 0.36
ax.bar([i - w / 2 for i in x], b0f, width=w, color=BLUE, label="B0", edgecolor=SURFACE)
ax.bar([i + w / 2 for i in x], b1f, width=w, color=ORANGE, label="B1", edgecolor=SURFACE)
ax.set_xticks(list(x))
ax.set_xticklabels(labels, rotation=15, ha="right", color=INK2, fontsize=8)
ax.set_yticks([0, 1])
ax.set_yticklabels(["no response", "speech"], color=INK2)
ax.set_title("D06: whether a response was produced (lower is better)", loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)
ax.legend(frameon=False, loc="upper right", fontsize=8)
save(fig, "false_trigger_gate")

# 4. Interruption timeline for D04_001, B0 vs B1.
def event_series(case_dir: Path):
    p = case_dir / "events.jsonl"
    if not p.is_file():
        return None
    ev = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    t0 = min(e.get("_client_received_at_s", 0) for e in ev if isinstance(e.get("_client_received_at_s"), (int, float)))
    def at(e):
        t = e.get("_client_received_at_s")
        return None if not isinstance(t, (int, float)) else (t - t0) * 1000
    out = {"old_created": None, "old_cancel": None, "new_created": None, "new_audio": None, "commit": None, "seg2": None}
    for e in ev:
        t = e.get("type")
        if t == "response.created" and out["old_created"] is None:
            out["old_created"] = at(e)
        elif t == "response.done" and (e.get("response") or {}).get("status") == "cancelled" and out["old_cancel"] is None:
            out["old_cancel"] = at(e)
        elif t == "response.created" and out["old_created"] is not None:
            out["new_created"] = at(e)
        elif t == "response.audio.delta" and out["new_created"] is not None and out["new_audio"] is None:
            out["new_audio"] = at(e)
        elif t == "input_audio_buffer.speech_started" and out["seg2"] is None:
            out["seg2"] = at(e)
    return out

fig, ax = plt.subplots(figsize=(9.2, 3.2))
setup(ax)
rows = [("B0", RUN / "b0" / "D04_001"), ("B1", RUN / "b1" / "D04_001")]
ylabels = []
for y, (label, d) in enumerate(rows):
    s = event_series(d)
    if not s:
        continue
    ylabels.append(label)
    vals = [(s["old_created"], "old created", BLUE), (s["old_cancel"], "old cancelled", ORANGE),
            (s["new_created"], "new response", AQUA), (s["new_audio"], "", MAGENTA)]
    for xx, name, c in vals:
        if xx is not None:
            ax.scatter([xx], [y], color=c, s=55, zorder=3, edgecolor=SURFACE, linewidth=1)
            if name:
                ax.annotate(name, (xx, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7, color=INK2)
ax.set_yticks([0, 1])
ax.set_yticklabels(ylabels, color=INK2)
ax.set_xlabel("client monotonic time from first event (ms)", color=INK2)
ax.set_title("D04_001: cancellation and recovery path", loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)
ax.set_ylim(-0.6, 1.6)
save(fig, "interruption_recovery_timeline")

# 5. Roadmap / architecture.
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3)
ax.axis("off")
steps = [
    ("Training", "FSDP2\nCPU/GPU AdamW", "#e8f2ff", BLUE),
    ("Single GPU", "vLLM BASE\nmultimodal", "#eaf7f1", AQUA),
    ("Dual GPU Omni", "Thinker / Talker\nCode2Wav", "#fff3e8", ORANGE),
    ("V3.2.1", "VAD gate\nrecovery", "#fdecef", RED),
    ("Next", "Real playback\nStage2 timing", "#f4f4f4", INK2),
]
for i, (title, body, fc, ec) in enumerate(steps):
    x = 0.25 + i * 1.95
    box = FancyBboxPatch((x, 0.75), 1.65, 1.35, boxstyle="round,pad=0.04", linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(box)
    ax.text(x + 0.82, 1.85, title, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.text(x + 0.82, 1.32, body, ha="center", va="center", fontsize=8, color=INK2, linespacing=1.3)
    if i < len(steps) - 1:
        ax.add_patch(FancyArrowPatch((x + 1.65, 1.4), (x + 1.95, 1.4), arrowstyle="-|>", mutation_scale=12, color=INK2, linewidth=1))
ax.text(0.25, 2.6, "TianBao project roadmap: training → evaluation → deployment research", fontsize=12, fontweight="bold", color=INK)
ax.text(0.25, 0.35, "V3.2.1 is a deployment/reliability increment, not a training checkpoint promotion.", fontsize=8, color=INK2)
save(fig, "project_roadmap", tight=False)
print("charts written", sorted(p.name for p in OUT.glob("*.svg")))
