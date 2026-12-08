"""Minimal streaming client for the OpenAI-compatible vLLM endpoint.

This is intentionally small and dependency-light: it measures client-observed
first visible content, chunk gaps, protocol completion, and usage.  It does not
invent per-token ITL when the server emits multi-token chunks.
"""
from __future__ import annotations

import json
import time
from typing import Any

import requests


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    timeout_s: float = 300.0,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if extra_body:
        body.update(extra_body)
    url = base_url.rstrip("/") + "/v1/chat/completions"
    start_ns = time.perf_counter_ns()
    chunks: list[dict[str, Any]] = []
    usage = None
    finish_reason = None
    role_seen = False
    done = False
    response_id = None
    try:
        with requests.post(url, json=body, stream=True, timeout=(10, timeout_s)) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                arrived_ns = time.perf_counter_ns()
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done = True
                    break
                event = json.loads(payload)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                if event.get("usage"):
                    usage = event["usage"]
                response_id = event.get("id") or response_id
                for choice in event.get("choices", []):
                    if choice.get("index", 0) != 0:
                        continue
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    text = delta.get("content")
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning:
                        chunks.append({"arrived_ns": arrived_ns, "kind": "reasoning", "text": str(reasoning)})
                    if isinstance(text, str) and text:
                        chunks.append({"arrived_ns": arrived_ns, "kind": "content", "text": text})
                    elif delta.get("role"):
                        role_seen = True
    except Exception as exc:
        end_ns = time.perf_counter_ns()
        return {
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "error": str(exc)[:2000],
            "protocol_wall_ms": (end_ns - start_ns) / 1e6,
            "chunks": chunks,
            "request": body,
        }
    end_ns = time.perf_counter_ns()
    content_chunks = [c for c in chunks if c["kind"] == "content"]
    times = [c["arrived_ns"] for c in content_chunks]
    output = "".join(c["text"] for c in content_chunks)
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    ttft = (times[0] - start_ns) / 1e6 if times else None
    tpot_proxy = None
    if times and isinstance(completion_tokens, int) and completion_tokens > 1:
        tpot_proxy = (times[-1] - times[0]) / 1e6 / (completion_tokens - 1)
    return {
        "status": "OK" if done and content_chunks else "INCOMPLETE",
        "response_id": response_id,
        "ttft_visible_ms": ttft,
        "tpot_usage_proxy_ms": tpot_proxy,
        "chunk_gaps_ms": [(b - a) / 1e6 for a, b in zip(times, times[1:])],
        "e2e_last_text_ms": (times[-1] - start_ns) / 1e6 if times else None,
        "protocol_wall_ms": (end_ns - start_ns) / 1e6,
        "done": done,
        "role_seen": role_seen,
        "finish_reason": finish_reason,
        "usage": usage,
        "completion_tokens": completion_tokens,
        "output": output,
        "reasoning_text": "".join(c["text"] for c in chunks if c["kind"] == "reasoning"),
        "chunks": chunks,
        "request": body,
    }


def get_models(base_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    response = requests.get(base_url.rstrip("/") + "/v1/models", timeout=timeout_s)
    response.raise_for_status()
    return response.json()
