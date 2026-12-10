#!/usr/bin/env python3
"""P1 text pilot runner.

Runs a deterministic per-dataset pilot from a frozen P1 manifest and saves raw
outputs plus lightweight scoring.  It is a pilot, not the 30-repeat formal
matrix; formal results require a separate run_id and frozen config hash.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.adapters.vllm_text import stream_chat  # noqa: E402

MC_LETTER = re.compile(r"\b([A-D])\b")


def extract_letter(text: str) -> str | None:
    text = text.strip()
    if not text:
        return None
    # Prefer an explicit answer marker; do not take the first option letter
    # from an explanation such as "A. ... B. ...".
    marked = re.search(r"(?:正确答案|答案|Answer)\s*[:：]?\s*([A-D])\b", text, re.I)
    if marked:
        return marked.group(1).upper()
    compact = text.strip(" \t\r\n。.，,;；:：()（）[]【】")
    if re.fullmatch(r"[A-D]", compact, re.I):
        return compact.upper()
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    if re.fullmatch(r"[A-D][.。、)],?\s*", first_line, re.I):
        return first_line[0].upper()
    return None


def extract_number(text: str) -> str | None:
    if not text:
        return None
    if "####" in text:
        text = text.split("####")[-1]
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text.replace(",", ""))
    return numbers[-1] if numbers else None


def score_case(row: dict[str, Any], output: str) -> dict[str, Any]:
    dataset = str(row.get("dataset"))
    expected = row.get("expected_answer")
    if expected is None:
        return {"scored": False, "reason": "no_reference"}
    expected_s = str(expected)
    if dataset in {"CEval", "CMMLU", "LongBench_v2"}:
        got = extract_letter(output)
        exp = extract_letter(expected_s)
        return {"scored": exp is not None, "metric": "mc_letter", "expected": exp, "got": got, "correct": got == exp if exp else None}
    if dataset == "GSM8K":
        got = extract_number(output)
        exp = extract_number(expected_s)
        return {"scored": exp is not None, "metric": "final_number", "expected": exp, "got": got, "correct": got == exp if exp else None}
    if dataset == "LongBench":
        def norm(value: str) -> str:
            return re.sub(r"\s+", " ", value.strip().lower())
        return {"scored": True, "metric": "normalized_exact", "expected": expected_s[:200], "got": output[:200], "correct": norm(output) == norm(expected_s)}
    return {"scored": False, "reason": f"no_scorer_for_{dataset}"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18025")
    parser.add_argument("--model", default="minicpm-o-4_5")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit-per-dataset", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--include-non-executable", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--enable-thinking", action="store_true", help="default false")
    parser.add_argument("--no-mc-instruction", action="store_true", help="do not add the frozen MC answer-format instruction")
    args = parser.parse_args()
    extra_body = {"chat_template_kwargs": {"enable_thinking": bool(args.enable_thinking)}}
    mc_datasets = {"CEval", "CMMLU", "LongBench_v2"}
    mc_instruction = "\n\n请只输出正确选项的字母（A/B/C/D），不要解释。"


    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(args.manifest).open(encoding="utf-8") if line.strip()]
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row.get("dataset"))].append(row)
    selected: list[dict[str, Any]] = []
    for dataset in sorted(by_dataset):
        eligible = [
            row
            for row in by_dataset[dataset]
            if args.include_non_executable or (row.get("p1_executable") or {}).get("4096", True)
        ]
        selected.extend(eligible[: args.limit_per_dataset])

    results = []
    started = time.time()
    for index, row in enumerate(selected, 1):
        is_mc = str(row.get("dataset")) in mc_datasets
        max_tokens = args.max_tokens or int(row.get("p1_default_max_new_tokens") or 256)
        if is_mc:
            max_tokens = min(max_tokens, 16)
        messages = list(row.get("messages") or [{"role": "user", "content": ""}])
        if is_mc and not args.no_mc_instruction and messages:
            messages = [dict(m) for m in messages]
            messages[-1]["content"] = str(messages[-1].get("content") or "") + mc_instruction
        result = stream_chat(
            args.base_url,
            args.model,
            messages,
            max_tokens=max_tokens,
            timeout_s=args.timeout,
            extra_body=extra_body,
        )
        score = score_case(row, result.get("output", ""))
        record = {
            "sample_id": row.get("sample_id"),
            "dataset": row.get("dataset"),
            "task_type": row.get("task_type"),
            "status": result.get("status"),
            "ttft_visible_ms": result.get("ttft_visible_ms"),
            "tpot_usage_proxy_ms": result.get("tpot_usage_proxy_ms"),
            "e2e_last_text_ms": result.get("e2e_last_text_ms"),
            "finish_reason": result.get("finish_reason"),
            "completion_tokens": result.get("completion_tokens"),
            "max_tokens": max_tokens,
            "output": result.get("output", ""),
            "reasoning_text": result.get("reasoning_text", ""),
            "usage": result.get("usage"),
            "error": result.get("error"),
            "score": score,
        }
        results.append(record)
        print(
            f"[{index}/{len(selected)}] {record['dataset']} {record['sample_id']} "
            f"{record['status']} ttft={record['ttft_visible_ms']} "
            f"correct={score.get('correct')}",
            flush=True,
        )

    with (out / "raw_outputs.jsonl").open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    by_ds: dict[str, dict[str, Any]] = {}
    for dataset in sorted(by_dataset):
        subset = [record for record in results if record["dataset"] == dataset]
        ok = [record for record in subset if record["status"] == "OK"]
        scored = [record for record in subset if record["score"].get("scored")]
        correct = [record for record in scored if record["score"].get("correct")]
        ttfts = [record["ttft_visible_ms"] for record in ok if record["ttft_visible_ms"] is not None]
        by_ds[dataset] = {
            "n": len(subset),
            "ok": len(ok),
            "failed": len(subset) - len(ok),
            "scored": len(scored),
            "correct": len(correct),
            "accuracy": len(correct) / len(scored) if scored else None,
            "ttft_ms_mean": statistics.fmean(ttfts) if ttfts else None,
            "ttft_ms_p50": statistics.median(ttfts) if ttfts else None,
        }
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "manifest": str(Path(args.manifest).resolve()),
        "base_url": args.base_url,
        "model": args.model,
        "limit_per_dataset": args.limit_per_dataset,
        "enable_thinking": bool(args.enable_thinking),
        "mc_instruction": (not args.no_mc_instruction),
        "rows": len(results),
        "elapsed_s": round(time.time() - started, 2),
        "by_dataset": by_ds,
        "note": "Pilot, not formal 30-repeat matrix. Long/IFEval/FollowBench outputs are saved but not all scored.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# P1 Text Pilot",
        "",
        f"- Manifest: `{args.manifest}`",
        f"- Rows: {len(results)}; elapsed {summary['elapsed_s']} s",
        "",
        "| dataset | n | OK | failed | scored | correct | accuracy | TTFT mean ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, info in by_ds.items():
        lines.append(
            f"| {dataset} | {info['n']} | {info['ok']} | {info['failed']} | {info['scored']} | {info['correct']} | {info['accuracy']} | {info['ttft_ms_mean']} |"
        )
    (out / "P1_TEXT_PILOT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if all(info["failed"] == 0 for info in by_ds.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
