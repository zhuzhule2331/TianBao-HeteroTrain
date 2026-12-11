#!/usr/bin/env python3
"""Compare B0 (200 ms client input chunk) vs B1 (100 ms) on D01 first 10 cases."""
from __future__ import annotations

import json
import sys
from pathlib import Path

BENCH = Path("/workspace/benchmark")
sys.path.insert(0, str(BENCH))
from omnieval_v3.core.metrics import summarize  # noqa: E402

RUN = Path(__file__).resolve().parent
CASES = [f"D01_{i:03d}" for i in range(1, 11)]
KEYS = [
    "ttfa_request_ms",
    "ttfa_turn_ms",
    "rtf_gen",
    "rtf_stream",
    "max_chunk_gap_ms",
    "stage0_ttft_ms",
    "stage0_tpot_ms",
    "stage1_gen_ms",
]


def load(root: Path) -> list[dict]:
    rows = []
    for cid in CASES:
        p = root / cid / "result.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        r = (d.get("responses") or [{}])[0]
        st = r.get("stage_metrics") or {}
        s0 = st.get("0") or {}
        s1 = st.get("1") or {}
        rows.append({
            "case_id": cid,
            "ttfa_request_ms": (d.get("metrics") or {}).get("ttfa_request_ms"),
            "ttfa_turn_ms": r.get("first_audio_after_final_commit_ms"),
            "rtf_gen": r.get("rtf_gen"),
            "rtf_stream": r.get("rtf_stream"),
            "max_chunk_gap_ms": max(r.get("chunk_gaps_ms") or [0]),
            "stage0_ttft_ms": s0.get("vllm_ttft_ms"),
            "stage0_tpot_ms": s0.get("vllm_tpot_ms"),
            "stage1_gen_ms": s1.get("stage_gen_time_ms"),
        })
    return rows


def stats(rows: list[dict]) -> dict:
    return {k: summarize([r.get(k) for r in rows]) for k in KEYS}


def main() -> int:
    b0 = load(RUN / "raw")
    b1 = load(RUN / "raw_opt100")
    if not b0 or not b1:
        result = {"status": "INCOMPLETE", "b0_n": len(b0), "b1_n": len(b1)}
    else:
        s0, s1 = stats(b0), stats(b1)
        deltas = {}
        for k in KEYS:
            a = s0[k].get("p50")
            b = s1[k].get("p50")
            deltas[k] = {
                "b0_p50": a,
                "b1_p50": b,
                "delta_pct": None if not a else round((b - a) / a * 100, 3),
            }
        result = {
            "status": "COMPLETE",
            "experiment": "single-variable client input chunk size",
            "b0": {"label": "200 ms client chunk", "n": len(b0), "metrics": s0},
            "b1": {"label": "100 ms client chunk", "n": len(b1), "metrics": s1},
            "delta": deltas,
            "controls": {
                "model": "MiniCPM-o 4.5 BASE",
                "input": "same D01 greeting 2.48 s",
                "seed": 42,
                "temperature": 0.0,
                "server_restart": False,
                "changed_variable_only": "client stream_pcm16 chunk_ms 200 -> 100",
            },
            "warnings": [
                "B0 and B1 are separate sequential sessions; no interleaved randomization.",
                "N=10 per arm; not a formal optimization study.",
                "No output quality score; only protocol/performance metrics.",
            ],
        }
    (RUN / "OPTIMIZATION_SUMMARY.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# OPTIMIZATION_REPORT — EXP-DUPLEX-01",
        "",
        "- 对照：B0 客户端输入 chunk 200 ms vs B1 100 ms",
        "- 固定：BASE 模型、D01 同一 2.48 s 输入、seed 42、temperature 0、服务不重启",
        "- N=10/组，顺序执行，非交错随机化；仅作单变量 pilot",
        "",
        "| 指标 | B0 P50 | B1 P50 | Δ% |",
        "|---|---:|---:|---:|",
    ]
    if result["status"] == "COMPLETE":
        for k in KEYS:
            d = result["delta"][k]
            lines.append(f"| {k} | {d['b0_p50']} | {d['b1_p50']} | {d['delta_pct']} |")
    else:
        lines.append(f"| INCOMPLETE | B0 n={len(b0)} | B1 n={len(b1)} | N/A |")
    lines += [
        "",
        "## 结论",
        "",
        "- 只有 B0/B1 都完成的指标才计算百分比；未完成/不可观测不补。",
        "- 该优化只改变客户端输入分块，不是模型或服务端 stage 优化；收益不能外推到 Code2Wav/Talker。",
        "- 若 B1 没有稳定收益或引入更多请求开销，保留 B0。",
        "",
    ]
    (RUN / "OPTIMIZATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
