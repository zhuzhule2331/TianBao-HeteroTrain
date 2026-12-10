#!/usr/bin/env python3
"""Formal P1 text runner: text quality, real context, and agent text-side.

Resumable by sample_id.  The same frozen manifest row set is used for BASE and
FFT2516; do not edit the manifest between models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "omnieval_v3"
# Insert in reverse priority so the final sys.path order is:
# ifeval_stubs (nltk shim), ifeval_deps, third_party, ROOT.
for extra in (
    ROOT,
    V3 / "third_party",
    V3 / "third_party" / "ifeval_deps",
    V3 / "third_party" / "ifeval_stubs",
):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from omnieval_v3.adapters.vllm_text import stream_chat  # noqa: E402
from omnieval_v3.suites.formal_common import (  # noqa: E402
    JsonlAppender,
    score_text_row,
    strip_think,
    summarize,
    write_markdown_table,
    write_summary,
)

MC_DATASETS = {"CEval", "CMMLU", "LongBench_v2"}
MC_INSTRUCTION = "\n\n请只输出正确选项的字母（A/B/C/D），不要解释。"


def load_ifeval_sources() -> dict[str, dict[str, Any]]:
    path = ROOT / "datasets" / "text" / "IFEval" / "ifeval_input_data.jsonl"
    sources: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return sources
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            sources[str(item.get("key"))] = item
    return sources


def score_ifeval(row: dict[str, Any], output: str, sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from instruction_following_eval import evaluation_lib  # type: ignore

    key = str(row.get("source_group_id", "")).split(":", 1)[-1]
    source = sources.get(key)
    if source is None:
        return {"scored": False, "metric": "ifeval_missing_source_kwargs", "score": None, "correct": None}
    example = evaluation_lib.InputExample(
        key=int(source.get("key", 0)),
        instruction_id_list=list(source.get("instruction_id_list") or []),
        prompt=str(source.get("prompt") or ""),
        kwargs=list(source.get("kwargs") or []),
    )
    prompt_to_response = {example.prompt: output}
    strict = evaluation_lib.test_instruction_following_strict(example, prompt_to_response)
    loose = evaluation_lib.test_instruction_following_loose(example, prompt_to_response)
    return {
        "scored": True,
        "metric": "ifeval_official_strict_and_loose",
        "score": 1.0 if strict.follow_all_instructions else 0.0,
        "correct": bool(strict.follow_all_instructions),
        "strict_all": bool(strict.follow_all_instructions),
        "loose_all": bool(loose.follow_all_instructions),
        "strict_list": list(strict.follow_instruction_list),
        "loose_list": list(loose.follow_instruction_list),
        "instruction_count": len(example.instruction_id_list),
    }


def apply_mc_instruction(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    copied = [dict(message) for message in messages]
    for message in reversed(copied):
        if message.get("role") == "user":
            message["content"] = str(message.get("content") or "") + MC_INSTRUCTION
            break
    return copied


def max_tokens_for(row: dict[str, Any], suite: str) -> int:
    dataset = str(row.get("dataset"))
    value = int(row.get("p1_default_max_new_tokens") or 256)
    if dataset in MC_DATASETS:
        return min(value, 16)
    if dataset == "IFEval":
        # The official prompts contain 300+ word constraints; 256 truncates them.
        return max(value, 512)
    if suite == "agent":
        return min(value, 256)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["text_quality", "real_context", "agent"], required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18025")
    parser.add_argument("--model", default="minicpm-o-4_5")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0, help="0 = all rows (validation only)")
    parser.add_argument("--only", default="", help="comma-separated dataset filter (validation only)")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw_outputs.jsonl"
    appender = JsonlAppender(raw_path)
    if appender.done:
        print(f"resume: {len(appender.done)} rows already present", flush=True)

    rows = [json.loads(line) for line in Path(args.manifest).open(encoding="utf-8") if line.strip()]
    only = {part.strip() for part in args.only.split(",") if part.strip()}
    if only:
        rows = [row for row in rows if str(row.get("dataset")) in only]
    if args.limit:
        selected = []
        seen: dict[str, int] = {}
        for row in rows:
            dataset = str(row.get("dataset"))
            if seen.get(dataset, 0) >= args.limit:
                continue
            seen[dataset] = seen.get(dataset, 0) + 1
            selected.append(row)
        rows = selected

    ifeval_sources = load_ifeval_sources() if any(str(r.get("dataset")) == "IFEval" for r in rows) else {}
    extra_body = {"chat_template_kwargs": {"enable_thinking": bool(args.enable_thinking)}}
    config = {
        "protocol": "omnieval-v3-formal-P1",
        "suite": args.suite,
        "manifest": str(Path(args.manifest).resolve()),
        "base_url": args.base_url,
        "model": args.model,
        "context": args.context,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "enable_thinking": bool(args.enable_thinking),
        "mc_instruction": MC_INSTRUCTION.strip(),
        "ifeval_max_tokens": 512,
        "stream_client": "adapters/vllm_text.stream_chat",
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    config["config_hash"] = config_hash
    (out / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    started = time.time()
    total = len(rows)
    for index, row in enumerate(rows, 1):
        sample_id = str(row.get("sample_id"))
        if sample_id in appender.done:
            continue
        dataset = str(row.get("dataset"))
        task_type = str(row.get("task_type") or "")
        executable = (row.get("p1_executable") or {}).get(str(args.context), True)
        if not executable:
            record = {
                "sample_id": sample_id,
                "dataset": dataset,
                "task_type": task_type,
                "status": "SKIPPED_CAPACITY",
                "reason": f"p1_executable[{args.context}] is false",
                "score": {"scored": False, "metric": "skipped_capacity", "score": None, "correct": None},
            }
            appender.write(record)
            records.append(record)
            print(f"[{index}/{total}] {dataset} {sample_id} SKIPPED_CAPACITY", flush=True)
            continue

        messages = list(row.get("messages") or [{"role": "user", "content": ""}])
        mc_instruction_applied = False
        if dataset in MC_DATASETS:
            messages = apply_mc_instruction(messages)
            mc_instruction_applied = True
        max_tokens = max_tokens_for(row, args.suite)
        result = stream_chat(
            args.base_url,
            args.model,
            messages,
            max_tokens=max_tokens,
            timeout_s=args.timeout,
            extra_body=extra_body,
        )
        raw_output = result.get("output", "") or ""
        cleaned_output, had_think = strip_think(raw_output)
        try:
            if dataset == "IFEval":
                score = score_ifeval(row, cleaned_output, ifeval_sources)
            else:
                score = score_text_row(row, cleaned_output)
        except Exception as exc:  # one bad scorer input must not stop the suite
            score = {
                "scored": False,
                "metric": "scorer_error",
                "score": None,
                "correct": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        record = {
            "sample_id": sample_id,
            "dataset": dataset,
            "task_type": task_type,
            "status": result.get("status"),
            "error": result.get("error"),
            "ttft_visible_ms": result.get("ttft_visible_ms"),
            "tpot_usage_proxy_ms": result.get("tpot_usage_proxy_ms"),
            "e2e_last_text_ms": result.get("e2e_last_text_ms"),
            "protocol_wall_ms": result.get("protocol_wall_ms"),
            "finish_reason": result.get("finish_reason"),
            "completion_tokens": result.get("completion_tokens"),
            "usage": result.get("usage"),
            "max_tokens": max_tokens,
            "mc_instruction_applied": mc_instruction_applied,
            "had_think": had_think,
            "output": raw_output[:4000],
            "scored_output": cleaned_output[:4000],
            "reasoning_text": str(result.get("reasoning_text", ""))[:2000],
            "score": score,
            "config_hash": config_hash,
        }
        appender.write(record)
        records.append(record)
        score_value = score.get("score")
        print(
            f"[{index}/{total}] {dataset} {sample_id} {record['status']} "
            f"ttft={record['ttft_visible_ms']} finish={record['finish_reason']} "
            f"score={score_value}",
            flush=True,
        )
    appender.close()

    all_records = []
    with raw_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "suite": args.suite,
        "manifest": str(Path(args.manifest).resolve()),
        "config": config,
        "rows_in_manifest": total,
        "rows_recorded": len(all_records),
        "elapsed_s": round(time.time() - started, 2),
        **summarize(all_records),
    }
    if args.suite == "text_quality":
        ifeval_rows = [r for r in all_records if r["dataset"] == "IFEval" and (r.get("score") or {}).get("scored")]
        if ifeval_rows:
            summary["ifeval_prompt_strict_accuracy"] = sum(1 for r in ifeval_rows if r["score"].get("strict_all")) / len(ifeval_rows)
            summary["ifeval_prompt_loose_accuracy"] = sum(1 for r in ifeval_rows if r["score"].get("loose_all")) / len(ifeval_rows)
            strict_flags = [flag for r in ifeval_rows for flag in r["score"].get("strict_list", [])]
            loose_flags = [flag for r in ifeval_rows for flag in r["score"].get("loose_list", [])]
            summary["ifeval_instruction_strict_accuracy"] = sum(1 for f in strict_flags if f) / len(strict_flags) if strict_flags else None
            summary["ifeval_instruction_loose_accuracy"] = sum(1 for f in loose_flags if f) / len(loose_flags) if loose_flags else None
    write_summary(out / "summary.json", summary)
    write_markdown_table(out / f"P1_{args.suite.upper()}.md", f"P1 formal {args.suite}", summary)
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["totals"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
