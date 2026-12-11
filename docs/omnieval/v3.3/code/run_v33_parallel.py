#!/usr/bin/env python3
"""Concurrent V3.3 text evaluation with the frozen P1 prompt/score protocol."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path("/workspace/llm/MiniCPM/benchmark")
V3 = ROOT / "omnieval_v3"
for extra in (ROOT, V3 / "third_party", V3 / "third_party" / "ifeval_deps", V3 / "third_party" / "ifeval_stubs"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from omnieval_v3.adapters.vllm_text import stream_chat  # noqa: E402
from omnieval_v3.suites.formal_common import score_text_row, strip_think, summarize  # noqa: E402
from omnieval_v3.suites.run_p1_formal_text import (  # noqa: E402
    apply_mc_instruction,
    load_ifeval_sources,
    max_tokens_for,
    score_ifeval,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw_outputs.jsonl"
    done = set()
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try: done.add(str(json.loads(line)["sample_id"]))
                except Exception: pass
    rows = [json.loads(x) for x in Path(args.manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit: rows = rows[: args.limit]
    rows = [r for r in rows if str(r.get("sample_id")) not in done]
    ifeval_sources = load_ifeval_sources() if any(r.get("dataset") == "IFEval" for r in rows) else {}
    lock = threading.Lock()
    started = time.time()
    (out / "run_config.json").write_text(json.dumps({
        "protocol": "V3.3 frozen P1 prompt/score",
        "manifest": str(Path(args.manifest).resolve()),
        "base_url": args.base_url, "model": args.model,
        "temperature": 0, "top_p": 1, "seed": 42,
        "enable_thinking": False, "concurrency": args.concurrency,
        "ignore_eos": False,
    }, indent=2), encoding="utf-8")

    def one(row: dict[str, Any]) -> dict[str, Any]:
        messages = list(row.get("messages") or [{"role": "user", "content": ""}])
        if str(row.get("dataset")) in {"CEval", "CMMLU"}:
            messages = apply_mc_instruction(messages)
        max_tokens = max_tokens_for(row, "text_quality")
        result = stream_chat(args.base_url, args.model, messages, max_tokens=max_tokens,
                             timeout_s=300, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        raw = result.get("output", "") or ""
        cleaned, had_think = strip_think(raw)
        if str(row.get("dataset")) == "IFEval":
            score = score_ifeval(row, cleaned, ifeval_sources)
        else:
            score = score_text_row(row, cleaned)
        return {
            "sample_id": str(row.get("sample_id")), "dataset": row.get("dataset"),
            "task_type": row.get("task_type"), "status": result.get("status"),
            "error": result.get("error"), "finish_reason": result.get("finish_reason"),
            "completion_tokens": result.get("completion_tokens"),
            "ttft_visible_ms": result.get("ttft_visible_ms"),
            "tpot_usage_proxy_ms": result.get("tpot_usage_proxy_ms"),
            "e2e_last_text_ms": result.get("e2e_last_text_ms"),
            "protocol_wall_ms": result.get("protocol_wall_ms"),
            "max_tokens": max_tokens, "had_think": had_think,
            "output": raw[:8000], "scored_output": cleaned[:8000], "score": score,
        }

    records = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(one, r): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                with raw_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records.append(rec)
            print(f"[{i}/{len(rows)}] {rec['dataset']} {rec['sample_id']} {rec['status']} finish={rec['finish_reason']} score={rec.get('score',{}).get('score') if isinstance(rec.get('score'),dict) else None}", flush=True)
    all_records = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip(): all_records.append(json.loads(line))
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": args.model, "base_url": args.base_url,
        "manifest": str(Path(args.manifest).resolve()), "n": len(all_records),
        "elapsed_s": round(time.time() - started, 2),
        "finish_reasons": dict(Counter(r.get("finish_reason") for r in all_records)),
        "datasets": {},
        **summarize(all_records),
    }
    for ds in sorted({r.get("dataset") for r in all_records}):
        rr = [r for r in all_records if r.get("dataset") == ds]
        scored = [r for r in rr if isinstance(r.get("score"), dict) and r["score"].get("scored")]
        summary["datasets"][ds] = {
            "n": len(rr),
            "ok": sum(1 for r in rr if r.get("status") == "OK"),
            "scored": len(scored),
            "mean_score": (sum(float(r["score"].get("score") or 0) for r in scored) / len(scored)) if scored else None,
            "finish_reasons": dict(Counter(r.get("finish_reason") for r in rr)),
        }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["datasets"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
