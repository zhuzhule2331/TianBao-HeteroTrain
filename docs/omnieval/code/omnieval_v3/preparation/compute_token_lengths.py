#!/usr/bin/env python3
"""Tokenize frozen text manifests with the actual MiniCPM-o tokenizer/template.

Outputs per-sample token counts and a length-bucket summary.  The count is an
audit estimate; the serving backend's own usage remains authoritative at run
time.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.core.manifest import iter_jsonl  # noqa: E402

TEXT_MANIFESTS = [
    "text_performance.jsonl",
    "text_quality.jsonl",
    "text_context.jsonl",
    "text_real.jsonl",
    "agent_heldout.jsonl",
]
CONTEXTS = [2048, 4096, 8192, 16384, 24576, 32768, 40960]
BUCKETS = [
    (0, 512, "0-512"),
    (512, 1024, "512-1K"),
    (1024, 2048, "1K-2K"),
    (2048, 4096, "2K-4K"),
    (4096, 8192, "4K-8K"),
    (8192, 16384, "8K-16K"),
    (16384, 32768, "16K-32K"),
    (32768, 40961, "32K-40K"),
]
DEFAULT_MAX_NEW = {
    "LongBench": 128,
    "LongBench_v2": 64,
    "IFEval": 256,
    "FollowBench": 256,
    "GSM8K": 256,
    "CEval": 64,
    "CMMLU": 64,
    "ShareGPT": 256,
    "TianBao-Local": 256,
    "BFCL": 256,
    "tau2-bench": 512,
    "LoCoMo": 256,
    "LongMemEval": 256,
    "TianBao-Persona-Heldout": 256,
}


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def bucket_for(tokens: int) -> str:
    for low, high, name in BUCKETS:
        if low <= tokens < high:
            return name
    return "40K+"


def message_text(row: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    messages = row.get("messages") or []
    prompt_messages: list[dict[str, str]] = []
    output_text = ""
    if messages and messages[-1].get("role") == "assistant":
        prompt_messages = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content") or "")}
            for m in messages[:-1]
        ]
        output_text = str(messages[-1].get("content") or "")
    else:
        prompt_messages = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content") or "")}
            for m in messages
        ]
    if not output_text:
        answer = row.get("expected_answer")
        if isinstance(answer, (str, int, float)):
            output_text = str(answer)
    return prompt_messages, output_text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--progress-every", type=int, default=200)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, Any]] = {}
    started = time.time()

    with out_path.open("w", encoding="utf-8") as output:
        for manifest_name in TEXT_MANIFESTS:
            manifest_path = Path(args.manifest_dir) / manifest_name
            if not manifest_path.is_file():
                continue
            stats: dict[str, list[int]] = defaultdict(list)
            dataset_counts: Counter[str] = Counter()
            fits: dict[int, Counter[str]] = {ctx: Counter() for ctx in CONTEXTS}
            count = 0
            invalid_empty = 0
            for row in iter_jsonl(manifest_path):
                count += 1
                prompt_messages, output_text = message_text(row)
                dataset = str(row.get("dataset"))
                max_new = DEFAULT_MAX_NEW.get(dataset, 256)
                if not prompt_messages:
                    invalid_empty += 1
                    record = {
                        "sample_id": row.get("sample_id"),
                        "manifest": manifest_name,
                        "dataset": dataset,
                        "split": row.get("split"),
                        "task_type": row.get("task_type"),
                        "input_tokens": None,
                        "output_tokens": 0,
                        "total_tokens_for_quality": None,
                        "bucket": "invalid_empty_prompt",
                        "default_max_new_tokens": max_new,
                        "fits_context": {str(ctx): False for ctx in CONTEXTS},
                        "usable": False,
                        "note": "empty prompt and no media; source manifest row is not executable",
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    dataset_counts[dataset] += 1
                    continue
                rendered = tokenizer.apply_chat_template(
                    prompt_messages, tokenize=False, add_generation_prompt=True
                )
                input_tokens = len(tokenizer(rendered, add_special_tokens=False).input_ids)
                output_tokens = (
                    len(tokenizer(output_text, add_special_tokens=False).input_ids)
                    if output_text
                    else 0
                )
                row_fits = {
                    str(ctx): (input_tokens + max_new <= ctx) for ctx in CONTEXTS
                }
                record = {
                    "sample_id": row.get("sample_id"),
                    "manifest": manifest_name,
                    "dataset": dataset,
                    "split": row.get("split"),
                    "task_type": row.get("task_type"),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens_for_quality": input_tokens + output_tokens,
                    "bucket": bucket_for(input_tokens),
                    "default_max_new_tokens": max_new,
                    "fits_context": row_fits,
                    "usable": True,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                stats[dataset].append(input_tokens)
                dataset_counts[dataset] += 1
                for ctx in CONTEXTS:
                    fits[ctx]["fit" if row_fits[str(ctx)] else "skip"] += 1
                if count % args.progress_every == 0:
                    print(f"{manifest_name}: {count} rows", flush=True)
            summary[manifest_name] = {
                "rows": count,
                "invalid_empty_prompt": invalid_empty,
                "datasets": {
                    dataset: {
                        "n": len(values),
                        "min": min(values),
                        "median": statistics.median(values),
                        "mean": statistics.fmean(values),
                        "p90": sorted(values)[max(0, int(0.9 * (len(values) - 1)))],
                        "max": max(values),
                        "buckets": dict(Counter(bucket_for(v) for v in values)),
                        "fits_context": {
                            str(ctx): {
                                "fit": sum(1 for v in values if v + DEFAULT_MAX_NEW.get(dataset, 256) <= ctx),
                                "skip": sum(1 for v in values if v + DEFAULT_MAX_NEW.get(dataset, 256) > ctx),
                            }
                            for ctx in CONTEXTS
                        },
                    }
                    for dataset, values in sorted(stats.items())
                },
                "fits_context_total": {str(ctx): dict(counter) for ctx, counter in fits.items()},
            }
            print(f"done {manifest_name}: {count} rows", flush=True)

    result = {
        "generated_at": now(),
        "model": args.model,
        "manifest_dir": str(Path(args.manifest_dir).resolve()),
        "elapsed_s": round(time.time() - started, 2),
        "contexts": CONTEXTS,
        "manifests": summary,
        "note": "Token counts use the model chat template and tokenizer; runtime usage is authoritative.",
    }
    summary_path = out_path.with_name(out_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path} and {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
