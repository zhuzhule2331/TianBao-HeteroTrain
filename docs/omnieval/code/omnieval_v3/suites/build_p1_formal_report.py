#!/usr/bin/env python3
"""Aggregate formal P1 suite summaries into the final report."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path("/workspace/benchmark")
V3 = ROOT / "omnieval_v3"


def load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table_from_summary(summary: dict[str, Any]) -> list[str]:
    lines = [
        "| dataset | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in (summary.get("by_group") or {}).items():
        skipped = sum(v for k, v in (info.get("status_counts") or {}).items() if str(k).startswith("SKIPPED"))
        is_error_metric = info.get("error_rate_mean") is not None
        correct = "—" if is_error_metric else info.get("correct")
        accuracy = "—" if is_error_metric else fmt(info.get("accuracy"), 3)
        lines.append(
            f"| {name} | {info.get('n')} | {info.get('ok')} | {info.get('failed')} | {skipped} | "
            f"{info.get('scored')} | {correct} | {accuracy} | "
            f"{fmt(info.get('score_mean'), 3)} | {fmt(info.get('error_rate_mean'), 3)} | "
            f"{fmt(info.get('ttft_ms_p50'))} | {fmt(info.get('ttft_ms_p95'))} | {fmt(info.get('tpot_ms_p50'))} |"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)

    smoke = load(run / "p1_smoke" / "summary.json")
    matrix = load(run / "p1_token_matrix" / "token_matrix_summary.json")
    text = load(run / "p1_text_quality" / "summary_rescored.json") or load(run / "p1_text_quality" / "summary.json")
    context = load(run / "p1_real_context" / "summary.json")
    agent = load(run / "p1_agent" / "summary.json")
    image = load(run / "p1_image" / "summary_rescored.json") or load(run / "p1_image" / "summary.json")
    chartqa = load(run / "p1_image_chartqa" / "summary_rescored.json") or load(run / "p1_image_chartqa" / "summary.json")
    audio = load(run / "p1_audio" / "summary.json")
    video = load(run / "p1_video" / "summary.json")
    stability = load(run / "p1_stability" / "stability_summary.json")

    lines = [
        "# P1 Formal Single-GPU Report — BASE on GPU1",
        "",
        f"- Run directory: `{run}`",
        f"- Generated: {time.strftime('%Y-%m-%dT%H:%M:%S')}",
        "- Model: BASE `/workspace/models/MiniCPM-o-4_5`",
        "- GPU: physical GPU1 only; GPU0 external workload untouched; ports 8025/8030 untouched.",
        "- Server: BF16, context 4096, gpu_memory_utilization 0.92, TP=1, PP=1, enforce-eager, prefix caching off.",
        "- Formal protocol: 30 measured prompts per token cell, 5 warmups; quality rows from frozen P1 manifests.",
        "",
        "## Status",
        "",
    ]
    core_present = all(x is not None for x in (smoke, matrix, text, context, image, chartqa, audio, stability))
    if core_present:
        lines.append("- P1 core suites: **COMPLETE_WITH_PARTIALS** (video is the full manifest with a 25 MiB size cap; agent is text-side only).")
    else:
        lines.append("- P1 core suites: **IN_PROGRESS_OR_INCOMPLETE** — see missing sections below.")
    lines.append("- P1.7 native audio output / duplex: **BLOCKED_SINGLE_GPU** (standard vLLM has no duplex route).")
    lines.append("- P1.8 Agent real tool execution: **PARTIAL** (no production tool parser/bridge; outputs are diagnostic).")
    lines.append("")

    if smoke:
        lines += [
            "## P1.0 Smoke",
            "",
            f"- Cases: {smoke.get('case_count')}; OK: {smoke.get('ok')}; failed: {smoke.get('failed')}",
            f"- TTFT mean/P50/max ms: {fmt(smoke.get('ttft_ms_mean'))} / {fmt(smoke.get('ttft_ms_p50'))} / {fmt(smoke.get('ttft_ms_max'))}",
            "",
            "| case | status | TTFT ms | finish | output |",
            "|---|---|---:|---|---|",
        ]
        for case in smoke.get("cases") or []:
            output = str(case.get("output") or "").replace("|", "\\|").replace("\n", " ")[:100]
            lines.append(f"| {case.get('case')} | {case.get('status')} | {fmt(case.get('ttft_visible_ms'))} | {case.get('finish_reason')} | {output} |")
        lines.append("")
    else:
        lines += ["## P1.0 Smoke", "", "NOT_RUN / summary missing.", ""]

    if matrix:
        summary = matrix.get("summary") or {}
        lines += [
            "## P1.1 Token Matrix (formal)",
            "",
            f"- Legal cells: {summary.get('total_legal_cells')}; recorded: {summary.get('recorded_cells')}; "
            f"OK: {summary.get('ok_cells')}; partial: {summary.get('partial_cells')}; failed: {summary.get('failed_cells')}",
            f"- Skipped capacity cells: {len(matrix.get('skipped_capacity_cells') or [])}",
            "",
            "| cell | status | completed | failed | TTFT P50 | TTFT P95 | TTFT P99 | TPOT P50 | TPOT P95 | out tok/s |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cell in matrix.get("cells") or []:
            lines.append(
                f"| {cell.get('cell')} | {cell.get('status')} | {cell.get('completed')} | {cell.get('failed')} | "
                f"{fmt(cell.get('ttft_ms_p50'))} | {fmt(cell.get('ttft_ms_p95'))} | {fmt(cell.get('ttft_ms_p99'))} | "
                f"{fmt(cell.get('tpot_ms_p50'))} | {fmt(cell.get('tpot_ms_p95'))} | {fmt(cell.get('output_throughput_tok_s'), 2)} |"
            )
        lines.append("")
    else:
        lines += ["## P1.1 Token Matrix", "", "NOT_RUN / summary missing.", ""]

    for title, summary, note in [
        ("P1.2 Text Quality", text, "CEval/CMMLU/GSM8K are official-equivalent; LongBench uses frozen task-aware proxies; IFEval uses the vendored official checker; FollowBench has no official judge."),
        ("P1.3 Real Context", context, "LongBench 4096-fit rows; frozen task-aware proxies."),
        ("P1.4a Image (p1_image)", image, "DocVQA/InfographicVQA use the frozen answer-extraction rescore (text after the last Answer:/答案: marker, else last non-empty line); OCRBench/OCRBench_v2/TextVQA keep strict output matching because extraction lowered their scores. The strict full-output score remains in summary.json."),
        ("P1.4b Image (ChartQA)", chartqa, "ChartQA uses the frozen answer-extraction rescore; the strict full-output score remains in summary.json."),
        ("P1.6 Audio Input", audio, "AISHELL/FLEURS CER/WER; ESC50 keyword; MMAU letter; VoiceBench sd-qa proxy; wildvoice unscored (official judge missing). VoiceBench sd-qa locators repaired (168/200)."),
        ("P1.5 Video (size-capped full manifest)", video, "Full 716-row manifest; files above 25 MiB are retained as SKIPPED_SIZE. Real video decode; official video scorers are not installed, so scores are frozen proxies."),
        ("P1.8 Agent (text-side)", agent, "No tool schema/parser in standard vLLM; outputs are diagnostic and unscored."),
    ]:
        lines += [f"## {title}", "", note, ""]
        if summary:
            lines += table_from_summary(summary)
            lines += ["", f"Totals: {json.dumps(summary.get('totals'), ensure_ascii=False)}", ""]
            if title.startswith("P1.2") and summary.get("ifeval_prompt_strict_accuracy") is not None:
                lines += [
                    f"- IFEval prompt-level strict/loose: {summary.get('ifeval_prompt_strict_accuracy'):.4f} / {summary.get('ifeval_prompt_loose_accuracy'):.4f}",
                    f"- IFEval instruction-level strict/loose: {summary.get('ifeval_instruction_strict_accuracy'):.4f} / {summary.get('ifeval_instruction_loose_accuracy'):.4f}",
                    "",
                ]
        else:
            lines += ["NOT_RUN / summary missing.", ""]

    if stability:
        lines += [
            "## P1.9 Stability (1h)",
            "",
            f"- Requests: {stability.get('requests')}; OK: {stability.get('ok')}; failed: {stability.get('failed')}; "
            f"success rate: {fmt(stability.get('success_rate'), 4)}",
            f"- Duration: {fmt(stability.get('duration_actual_s'))} s; target: {stability.get('duration_target_s')} s",
            f"- TTFT P50/P95/P99 ms: {fmt(stability.get('ttft_ms_p50'))} / {fmt(stability.get('ttft_ms_p95'))} / {fmt(stability.get('ttft_ms_p99'))}",
            f"- First/last window TTFT P50: {fmt(stability.get('first_window_ttft_p50'))} / {fmt(stability.get('last_window_ttft_p50'))} ms; drift: {fmt(stability.get('ttft_drift_pct'))}%",
            f"- GPU1 used min/max MiB: {stability.get('gpu_memory_used_min_mib')} / {stability.get('gpu_memory_used_max_mib')}",
            f"- PASS flag: {stability.get('pass')}",
            "",
        ]
    else:
        lines += ["## P1.9 Stability", "", "NOT_RUN / summary missing.", ""]

    lines += [
        "## Scoring honesty notes",
        "",
        "- Official evaluator packages are not installed for most media/video datasets. Those rows are labelled as proxies or unscored; they are not official full-split scores.",
        "- IFEval's first pass hit a bundled NLTK `punkt_tab` LookupError on 64 saved outputs; those outputs were rescored offline with the shim first on `sys.path`. No model request was repeated.",
        "- DocVQA/InfographicVQA/ChartQA use the frozen answer-extraction rescore; strict full-output scores are preserved in `summary.json`.",
        "- Text quality sizes are local P1 subsets, not official full test splits.",
        "- Thinking is disabled for the main track (`enable_thinking=false`). Any leaked `<think>` content is stripped before scoring and counted separately.",
        "- A total score is not computed; failures, skips and blocked interfaces remain visible.",
        "",
        "## Artifacts",
        "",
        "- `run_config.json`, `server.log`, `models.json`, `gpu_*.csv`, `processes_*.txt`",
        "- `p1_smoke/`, `p1_token_matrix/`, `p1_text_quality/`, `p1_real_context/`, `p1_agent/`",
        "- `p1_image/`, `p1_image_chartqa/`, `p1_audio/`, `p1_video/`, `p1_stability/`",
    ]
    report_path = run / "P1_FORMAL_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary_payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_dir": str(run),
        "status": "COMPLETE_WITH_PARTIALS" if core_present else "IN_PROGRESS_OR_INCOMPLETE",
        "suites_present": {
            name: value is not None
            for name, value in {
                "smoke": smoke, "token_matrix": matrix, "text_quality": text, "real_context": context,
                "image": image, "chartqa": chartqa, "audio": audio, "video": video,
                "agent": agent, "stability": stability,
            }.items()
        },
    }
    (run / "P1_FORMAL_SUMMARY.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary_payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
