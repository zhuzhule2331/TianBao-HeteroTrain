#!/usr/bin/env python3
"""Small fixed-load latency comparison for V3.3."""
from __future__ import annotations

import argparse, json, subprocess, time
from pathlib import Path
import sys
sys.path.insert(0, "/workspace/llm/MiniCPM/benchmark")
from omnieval_v3.adapters.vllm_text import stream_chat  # noqa: E402


def prompt_for(inp: int) -> str:
    base = "请根据以下材料用一句话回答：这段文字主要说明了什么？材料："
    unit = "田宝项目在双卡消费级GPU上进行异构训练、评测和部署研究，强调可复现、可审计和真实测量。"
    text = base + unit * max(1, inp // 24)
    return text[: max(40, inp * 2)]


def gpu_mem() -> dict[str, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    d = {}
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 2:
            d[p[0]] = int(p[1])
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    configs = [(16,32),(16,128),(128,32),(128,128),(512,32),(512,128),(2048,32),(2048,128)]
    rows = []
    with out.open("w") as f:
        for inp, outp in configs:
            messages = [{"role": "user", "content": prompt_for(inp)}]
            # warmup
            try: stream_chat(args.base_url, args.model, messages, max_tokens=outp, timeout_s=120)
            except Exception as e: print("warmup", e, flush=True)
            for i in range(args.runs):
                before = gpu_mem()
                r = stream_chat(args.base_url, args.model, messages, max_tokens=outp, timeout_s=120)
                after = gpu_mem()
                rec = {"model": args.model, "target_in": inp, "target_out": outp, "run": i,
                       "status": r.get("status"), "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                       "completion_tokens": r.get("completion_tokens"), "finish_reason": r.get("finish_reason"),
                       "ttft_ms": r.get("ttft_visible_ms"), "tpot_proxy_ms": r.get("tpot_usage_proxy_ms"),
                       "e2e_ms": r.get("e2e_last_text_ms"), "protocol_wall_ms": r.get("protocol_wall_ms"),
                       "gpu_mem_before": before.get(args.gpu), "gpu_mem_after": after.get(args.gpu)}
                f.write(json.dumps(rec, ensure_ascii=False)+"\n"); f.flush(); rows.append(rec)
                print(rec, flush=True)
    summary = {"model": args.model, "base_url": args.base_url, "runs_per_cell": args.runs, "rows": rows}
    (out.parent / "PERFORMANCE_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
