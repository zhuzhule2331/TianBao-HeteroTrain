#!/usr/bin/env python3
"""Generate the README architecture and training charts from verified values.

All numbers are taken from benchmarks/verified_metrics.json and
docs/omnieval/v3.3|v3.4 aggregate summaries. No GPU run is performed.
"""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parents[1] / "reports" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#111827"
MUTED = "#4b5563"
BLUE = "#1d4ed8"
BLUE_BG = "#dbeafe"
ORANGE = "#b45309"
ORANGE_BG = "#fef3c7"
GREEN = "#047857"
GREEN_BG = "#d1fae5"
RED = "#b91c1c"
RED_BG = "#fee2e2"
GREY = "#6b7280"
GREY_BG = "#f3f4f6"
SURFACE = "#ffffff"
FONT = "DejaVu Sans, Noto Sans CJK SC, Arial, sans-serif"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=14, fill=INK, weight="normal", anchor="start", opacity=1.0):
    return (
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" '
        f'fill="{fill}" font-weight="{weight}" text-anchor="{anchor}" '
        f'opacity="{opacity}">{esc(s)}</text>'
    )


def box(x, y, w, h, fill, stroke, rx=10, sw=2):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    )


def arrow(x1, y1, x2, y2, color=GREY, sw=2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
        f'stroke-width="{sw}" marker-end="url(#arrow)"{d}/>'
    )


def header(w, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="620" '
        f'viewBox="0 0 {w} 620" role="img" aria-labelledby="title desc">',
        "<title id=\"title\">" + esc(title) + "</title>",
        "<desc id=\"desc\">" + esc(subtitle) + "</desc>",
        "<defs>",
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#6b7280"/></marker>',
        "</defs>",
        f'<rect width="{w}" height="620" fill="{SURFACE}"/>',
        text(40, 48, title, 24, INK, "bold"),
        text(40, 76, subtitle, 13, MUTED),
    ]


def footer(w, lines, y=575):
    out = [f'<line x1="40" y1="{y-20}" x2="{w-40}" y2="{y-20}" stroke="#e5e7eb"/>']
    for i, line in enumerate(lines):
        out.append(text(40, y + i * 18, line, 11, MUTED))
    out.append("</svg>")
    return out


def overall_architecture():
    w = 1200
    out = header(w, "TianBao engineering loop: train, evaluate, deploy",
                 "Evidence-first chain. Each stage has a different topology; none is PP=2.")
    out += [
        text(40, 112, "1  TRAINING", 13, BLUE, "bold"),
        text(40, 140, "2 x RTX 3090, FSDP2, pageable CPU offload", 13, MUTED),
        box(40, 156, 330, 300, "#f8fafc", BLUE),
        text(60, 190, "Supervised-token plan", 15, INK, "bold"),
        text(60, 214, "language backbone only: 8.19B params", 12, MUTED),
        box(60, 236, 130, 70, BLUE_BG, BLUE),
        text(125, 264, "Rank 0", 14, INK, "bold", "middle"),
        text(125, 286, "FSDP shard", 12, MUTED, anchor="middle"),
        box(220, 236, 130, 70, BLUE_BG, BLUE),
        text(285, 264, "Rank 1", 14, INK, "bold", "middle"),
        text(285, 286, "FSDP shard", 12, MUTED, anchor="middle"),
        arrow(190, 271, 220, 271, BLUE),
        text(60, 340, "All-Gather / Reduce-Scatter over SHM", 12, MUTED),
        text(60, 364, "No NVLink, no direct P2P", 12, RED),
        box(60, 384, 290, 52, GREEN_BG, GREEN),
        text(75, 407, "Hybrid AdamW: FP32 CPU master", 12, INK, "bold"),
        text(75, 426, "BF16 moments + stochastic rounding", 11, MUTED),
        text(40, 494, "Step 2516  ·  76.27 GiB logical state", 12, INK, "bold"),
        text(40, 516, "checkpoint TT_RAW_V1, 2 ranks", 11, MUTED),

        text(405, 112, "2  EVALUATION", 13, ORANGE, "bold"),
        text(405, 140, "Independent replicas, frozen protocol", 13, MUTED),
        box(405, 156, 360, 300, "#fffdf7", ORANGE),
        box(425, 184, 150, 100, ORANGE_BG, ORANGE),
        text(500, 212, "GPU0", 12, MUTED, anchor="middle"),
        text(500, 238, "Step2516", 16, INK, "bold", "middle"),
        text(500, 260, ":18025", 12, MUTED, anchor="middle"),
        box(600, 184, 145, 100, ORANGE_BG, ORANGE),
        text(672, 212, "GPU1", 12, MUTED, anchor="middle"),
        text(672, 238, "Base + QLoRA", 15, INK, "bold", "middle"),
        text(672, 260, ":18026", 12, MUTED, anchor="middle"),
        text(425, 316, "Same prompts, decoding, seed", 12, MUTED),
        text(425, 340, "524 rows/model: 324 core + 200 general", 12, INK, "bold"),
        text(425, 364, "paired right->wrong / wrong->right", 12, MUTED),
        box(425, 384, 320, 52, GREY_BG, GREY),
        text(440, 407, "Text, ChartQA, AISHELL, persona", 12, INK, "bold"),
        text(440, 426, "aggregate scores only in public artifacts", 11, MUTED),
        text(405, 494, "Not PP=2  ·  different GPU topology", 12, RED, "bold"),
        text(405, 516, "latency is not a training-speed claim", 11, MUTED),

        text(810, 112, "3  DEPLOYMENT", 13, GREEN, "bold"),
        text(810, 140, "vLLM-Omni module-stage split", 13, MUTED),
        box(810, 156, 350, 300, "#f7fdfa", GREEN),
        box(830, 184, 145, 100, GREEN_BG, GREEN),
        text(902, 212, "GPU0", 12, MUTED, anchor="middle"),
        text(902, 238, "Thinker", 16, INK, "bold", "middle"),
        text(902, 260, "language + audio encoder", 11, MUTED, anchor="middle"),
        box(1000, 184, 140, 100, GREEN_BG, GREEN),
        text(1070, 212, "GPU1", 12, MUTED, anchor="middle"),
        text(1070, 238, "Talker", 15, INK, "bold", "middle"),
        text(1070, 260, "+ Code2Wav", 13, INK, anchor="middle"),
        arrow(975, 234, 1000, 234, GREEN),
        text(830, 316, "Display service stays on GPU1", 12, MUTED),
        text(830, 340, "Client audio chunks + turn gate", 12, INK, "bold"),
        text(830, 364, "VAD / force-listen / no-speech guard", 11, MUTED),
        box(830, 384, 310, 52, GREY_BG, GREY),
        text(845, 407, "90 native + 13 paired cases", 12, INK, "bold"),
        text(845, 426, "real playback NOT tested", 11, RED),
        text(810, 494, "Module split is not language PP=2", 12, RED, "bold"),
        text(810, 516, "48 GiB total is not one 48 GiB pool", 11, MUTED),
    ]
    out += footer(w, [
        "Source: docs/architecture.md, docs/memory_model.md, V3.1-V3.4 run configs.",
        "Status: research system, no production promotion, no M1 acceptance claim.",
    ])
    (OUT / "overall_architecture.svg").write_text("\n".join(out) + "\n")
    return "overall_architecture.svg"


def training_architecture():
    w = 1100
    out = header(w, "Dual-GPU FSDP2 training without NVLink or P2P",
                 "Two FSDP shards, pageable CPU offload, hybrid optimizer, transactional checkpoint.")
    out += [
        box(40, 120, 480, 220, "#f8fafc", BLUE),
        text(60, 152, "GPU0  ·  24 GiB", 16, BLUE, "bold"),
        text(60, 178, "16 resident transformer layers", 12, INK),
        text(60, 202, "1.5436B CUDA-resident params", 12, MUTED),
        box(60, 224, 200, 76, BLUE_BG, BLUE),
        text(160, 254, "FSDP shard 0", 15, INK, "bold", "middle"),
        text(160, 278, "forward / backward", 12, MUTED, anchor="middle"),
        box(300, 224, 200, 76, GREEN_BG, GREEN),
        text(400, 254, "grads BF16", 15, INK, "bold", "middle"),
        text(400, 278, "reduce-scatter", 12, MUTED, anchor="middle"),
        text(60, 324, "activation checkpointing: non-reentrant", 11, MUTED),

        box(580, 120, 480, 220, "#f7fdfa", GREEN),
        text(600, 152, "GPU1  ·  24 GiB", 16, GREEN, "bold"),
        text(600, 178, "16 resident transformer layers", 12, INK),
        text(600, 202, "1.5436B CUDA-resident params", 12, MUTED),
        box(600, 224, 200, 76, GREEN_BG, GREEN),
        text(700, 254, "FSDP shard 1", 15, INK, "bold", "middle"),
        text(700, 278, "forward / backward", 12, MUTED, anchor="middle"),
        box(840, 224, 200, 76, BLUE_BG, BLUE),
        text(940, 254, "grads BF16", 15, INK, "bold", "middle"),
        text(940, 278, "all-gather", 12, MUTED, anchor="middle"),
        text(600, 324, "SHM transport; no direct P2P", 11, RED),

        text(520, 200, "All-Gather", 12, MUTED, anchor="middle"),
        text(520, 220, "Reduce-Scatter", 12, MUTED, anchor="middle"),
        arrow(480, 252, 580, 252, GREY, 2, "7 5"),
        arrow(580, 290, 480, 290, GREY, 2, "7 5"),

        box(40, 370, 1020, 130, GREY_BG, GREY),
        text(60, 402, "CPU pageable offload  ·  2.5510B params/rank  ·  pin_memory=False", 15, INK, "bold"),
        text(60, 430, "FP32 master weights + BF16 AdamW moments + stochastic rounding; no pinned-memory assumption in WSL2.", 12, MUTED),
        text(60, 458, "CPU state is roughly 68.52 GiB with gradients (static arithmetic); GPU resident state is about 11.50 GiB/GPU before activations.", 12, MUTED),
        text(60, 484, "Logical checkpoint: 76.2678 GiB; 40,945,976,320 bytes/rank; TT_RAW_V1, two independent rank files.", 12, INK),

        text(40, 540, "Max verified real sequence: 7,939 tokens   ·   final step: 2,516   ·   trained params: 8,189,195,264", 13, INK, "bold"),
    ]
    out += footer(w, [
        "Source: docs/architecture.md, docs/memory_model.md, docs/checkpoint_protocol.md, benchmarks/verified_metrics.json.",
        "Static budget excludes activations, communication buffers, allocator fragmentation and driver residency.",
    ])
    (OUT / "training_architecture.svg").write_text("\n".join(out) + "\n")
    return "training_architecture.svg"


def parallel_eval():
    w = 1000
    out = header(w, "Dual-GPU evaluation: independent replicas, not PP=2",
                 "Step2516 and Base+QLoRA run concurrently on separate GPUs under one frozen protocol.")
    out += [
        box(40, 130, 920, 100, "#f8fafc", BLUE),
        text(60, 165, "Client harness: identical prompts, temperature 0, top_p 1, seed 42, enable_thinking=false", 15, INK, "bold"),
        text(60, 194, "BF16, max_model_len 4096, TP1/PP1, enforce_eager=true, prefix caching off", 12, MUTED),
        text(60, 216, "324 core rows + 200 general rows per model; Base rows reuse frozen V3.1 raw outputs.", 12, MUTED),
        arrow(260, 230, 260, 280, GREY),
        arrow(740, 230, 740, 280, GREY),

        box(60, 280, 390, 210, "#fffdf7", ORANGE),
        text(80, 314, "GPU0  ·  Step2516 full checkpoint", 16, ORANGE, "bold"),
        text(80, 340, "vLLM 0.28.0+cu129  ·  127.0.0.1:18025", 12, MUTED),
        text(80, 368, "GSM8K 100  ·  IFEval 100  ·  FollowBench 100", 12, INK),
        text(80, 392, "C-Eval 100  ·  CMMLU 100  ·  persona 12 unique", 12, INK),
        text(80, 416, "ChartQA 100  ·  AISHELL 30", 12, INK),
        text(80, 450, "Outputs: scores, finish reasons, anomaly flags", 11, MUTED),

        box(550, 280, 390, 210, "#f7fdfa", GREEN),
        text(570, 314, "GPU1  ·  Base + QLoRA adapter", 16, GREEN, "bold"),
        text(570, 340, "vLLM 0.28.0+cu129  ·  127.0.0.1:18026", 12, MUTED),
        text(570, 368, "Base alias qlora-base  ·  adapter alias qlora", 12, INK),
        text(570, 392, "r=8 on q_proj/v_proj  ·  3,833,856 trainable", 12, INK),
        text(570, 416, "QLoRA ChartQA only 20 paired cases", 11, MUTED),
        text(570, 450, "182/324 core outputs differ from Base", 11, MUTED),

        box(260, 510, 480, 40, GREY_BG, GREY),
        text(500, 536, "Paired analysis: absolute delta, Wilson 95% CI, transitions", 12, INK, "bold", "middle"),
    ]
    out += footer(w, [
        "Source: V3.3_RUN_CONFIG.json, V3.4_RUN_CONFIG.json, V3.3 model comparison summary.",
        "Different GPUs and different actual output lengths; no strict same-GPU fixed-token speed claim.",
    ], y=588)
    (OUT / "parallel_eval_architecture.svg").write_text("\n".join(out) + "\n")
    return "parallel_eval_architecture.svg"


def training_abba():
    w = 900
    out = header(w, "Historical fixed-sample 8K ABBA: 1.8735x input throughput",
                 "Dual RTX 3090, WSL2, historical batch; 16,371 inputs / 17 supervised targets; H grade.")
    base_x, cand_x = 220, 490
    base_h, cand_h = 170, 318
    base_y, cand_y = 470 - base_h, 470 - cand_h
    out += [
        f'<line x1="150" y1="470" x2="780" y2="470" stroke="{GREY}"/>',
        f'<rect x="{base_x}" y="{base_y}" width="150" height="{base_h}" rx="8" fill="{GREY_BG}" stroke="{GREY}"/>',
        f'<rect x="{cand_x}" y="{cand_y}" width="150" height="{cand_h}" rx="8" fill="{BLUE_BG}" stroke="{BLUE}"/>',
        text(base_x + 75, base_y - 16, "141.65", 20, INK, "bold", "middle"),
        text(base_x + 75, base_y - 38, "input tok/s", 11, MUTED, anchor="middle"),
        text(cand_x + 75, cand_y - 16, "265.39", 20, BLUE, "bold", "middle"),
        text(cand_x + 75, cand_y - 38, "input tok/s", 11, MUTED, anchor="middle"),
        text(base_x + 75, 496, "F2c baseline", 13, INK, "bold", "middle"),
        text(cand_x + 75, 496, "Native optimizer path", 13, INK, "bold", "middle"),
        text(450, 120, "1.873542x", 34, GREEN, "bold", "middle"),
        text(450, 144, "ratio of input-token rates", 12, MUTED, anchor="middle"),
        text(40, 540, "Do not mix with 32K synthetic, 40K capacity, or DP evaluation numbers.", 12, RED, "bold"),
        text(40, 562, "Not a real-corpus full-run speedup and not a 1.874x end-to-end training guarantee.", 12, MUTED),
    ]
    out += footer(w, [
        "Source: benchmarks/verified_metrics.json historical_abba; claims.json C004.",
        "16,371 inputs / 17 targets; fixed 8K sample; historical H record; baseline not re-run locally.",
    ], y=592)
    (OUT / "training_abba.svg").write_text("\n".join(out) + "\n")
    return "training_abba.svg"


def training_optimization():
    w = 900
    out = header(w, "Optimizer overlap: local gain is not the full-step gain",
                 "Two different denominators. The 18.90% native-update reduction becomes 1.44% on the complete step.")
    # panel 1
    out += [
        text(40, 130, "Native update stage (seconds)", 14, INK, "bold"),
        text(40, 154, "2 threads per rank; serial vs overlap", 11, MUTED),
    ]
    for i, (label, val, color, bg) in enumerate([
        ("Serial", 10.445390, GREY, GREY_BG),
        ("Overlap", 8.471331, BLUE, BLUE_BG),
    ]):
        x = 60 + i * 180
        h = val * 15
        y = 430 - h
        out += [
            f'<rect x="{x}" y="{y}" width="120" height="{h}" rx="7" fill="{bg}" stroke="{color}"/>',
            text(x + 60, y - 12, f"{val:.3f} s", 16, color, "bold", "middle"),
            text(x + 60, 452, label, 12, INK, anchor="middle"),
        ]
    out += [
        text(420, 250, "-18.90%", 30, GREEN, "bold", "middle"),
        text(420, 278, "native stage only", 12, MUTED, anchor="middle"),
        text(420, 310, "10.445 -> 8.471 s", 12, INK, anchor="middle"),
        f'<line x1="40" y1="474" x2="430" y2="474" stroke="{GREY}"/>',
        text(40, 500, "Complete training step (seconds)", 14, INK, "bold"),
        text(40, 522, "Same overlap schedule, 2 threads", 11, MUTED),
    ]
    # panel 2 bars (small, separate scale)
    for i, (label, val, color, bg) in enumerate([
        ("Serial", 41.334711, GREY, GREY_BG),
        ("Overlap", 40.738258, BLUE, BLUE_BG),
    ]):
        x = 500 + i * 150
        h = (val - 35) * 6
        y = 430 - h
        out += [
            f'<rect x="{x}" y="{y}" width="100" height="{h}" rx="7" fill="{bg}" stroke="{color}"/>',
            text(x + 50, y - 12, f"{val:.3f} s", 14, color, "bold", "middle"),
            text(x + 50, 452, label, 12, INK, anchor="middle"),
        ]
    out += [
        text(780, 250, "-1.44%", 26, ORANGE, "bold", "middle"),
        text(780, 278, "complete step", 12, MUTED, anchor="middle"),
        text(780, 310, "41.335 -> 40.738 s", 12, INK, anchor="middle"),
        f'<line x1="470" y1="474" x2="860" y2="474" stroke="{GREY}"/>',
        text(40, 552, "Do not convert the 18.90% local reduction into an 18.90% training speedup.", 12, RED, "bold"),
    ]
    out += footer(w, [
        "Source: benchmarks/verified_metrics.json overlap; docs/optimizer_design.md.",
        "The thread screen (12 vs 2: 40.658 vs 41.335 s, +1.64%) is a separate short screen, not a production optimum.",
    ], y=594)
    (OUT / "training_optimization.svg").write_text("\n".join(out) + "\n")
    return "training_optimization.svg"


def training_memory():
    w = 900
    out = header(w, "Training state is distributed, not resident on one GPU",
                 "Logical state 76.27 GiB checkpoint / 91.52 GiB with gradients versus 24 GiB per GPU.")
    rows = [
        ("Checkpoint state", 76.268, BLUE, BLUE_BG),
        ("With gradients", 91.523, ORANGE, ORANGE_BG),
        ("Single GPU capacity", 24.0, GREY, GREY_BG),
    ]
    for i, (label, val, color, bg) in enumerate(rows):
        y = 150 + i * 92
        width = val * 6.2
        out += [
            text(40, y + 24, label, 13, INK, "bold"),
            f'<rect x="250" y="{y}" width="{width}" height="34" rx="6" fill="{bg}" stroke="{color}"/>',
            text(250 + width + 12, y + 24, f"{val:.2f} GiB", 13, color, "bold"),
        ]
    out += [
        text(40, 450, "Per-rank placement (P16)", 14, INK, "bold"),
        text(60, 478, "CPU: 2.5510B params/rank, pageable offload, FP32 master, BF16 moments", 12, INK),
        text(60, 502, "CUDA: 1.5436B params/rank, 16 resident layers, BF16 weights/grads", 12, INK),
        text(60, 526, "32K synthetic one-step peak: 14.410 GiB allocated / 20.725 GiB reserved", 12, MUTED),
        text(40, 560, "48 GiB total physical memory is two separate 24 GiB pools, not one shared 48 GiB pool.", 12, RED, "bold"),
    ]
    out += footer(w, [
        "Source: docs/memory_model.md, docs/architecture.md, benchmarks/verified_metrics.json.",
        "Static arithmetic excludes activations, communication buffers, fragmentation and driver residency.",
    ], y=596)
    (OUT / "training_memory.svg").write_text("\n".join(out) + "\n")
    return "training_memory.svg"


def normalize(path: Path):
    lines = [line.rstrip() for line in path.read_text().splitlines()]
    path.write_text("\n".join(lines) + "\n")
    ET.parse(path)


def main():
    names = [
        overall_architecture(),
        training_architecture(),
        parallel_eval(),
        training_abba(),
        training_optimization(),
        training_memory(),
    ]
    for name in names:
        normalize(OUT / name)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
