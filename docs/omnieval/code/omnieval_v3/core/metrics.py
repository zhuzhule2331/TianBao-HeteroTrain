"""Pure-Python metric contracts for OmniEval V3.

All timestamps are integer nanoseconds from a monotonic clock
(``time.perf_counter_ns``).  Definitions follow EVALUATION_CHAIN_V3.md §6.

This module deliberately has no GPU, network, or model dependency so that the
contracts can be unit-tested on CPU before any server is started.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


class MetricError(ValueError):
    """Raised when a metric is requested with invalid or ambiguous inputs."""


def _ns(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MetricError(f"{name} must be integer nanoseconds, got {type(value).__name__}")
    return value


def _non_negative(value: Any, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise MetricError(f"{name} must be a finite non-negative number")
    return value


# ---------------------------------------------------------------------------
# Distribution summaries


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (same convention as numpy default)."""
    if not values:
        return None
    if not 0.0 <= q <= 100.0:
        raise MetricError("q must be within [0, 100]")
    a = sorted(float(v) for v in values)
    if len(a) == 1:
        return a[0]
    position = (len(a) - 1) * q / 100.0
    lower = math.floor(position)
    upper = min(lower + 1, len(a) - 1)
    weight = position - lower
    return a[lower] * (1.0 - weight) + a[upper] * weight


def summarize(values: Iterable[float]) -> dict[str, Any]:
    """Return N/mean/std/min/P50/P90/P95/P99/max.

    ``std`` is the population standard deviation.  ``None`` values are
    discarded.  An empty input returns ``{"n": 0}`` rather than fabricated
    zeros.
    """
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": statistics.fmean(vals),
        "std": statistics.pstdev(vals),
        "min": min(vals),
        "p50": percentile(vals, 50),
        "p90": percentile(vals, 90),
        "p95": percentile(vals, 95),
        "p99": percentile(vals, 99),
        "max": max(vals),
    }


# ---------------------------------------------------------------------------
# Text latency metrics


def ttft_ms(request_start_ns: int, first_token_ns: int) -> float:
    """First valid output token arrival minus request send start."""
    start = _ns(request_start_ns, "request_start_ns")
    first = _ns(first_token_ns, "first_token_ns")
    if first < start:
        raise MetricError("first_token_ns precedes request_start_ns")
    return (first - start) / 1e6


def tpot_ms(first_token_ns: int, last_token_ns: int, output_tokens: int) -> float | None:
    """Time per output token over the decode span.

    Returns ``None`` when ``output_tokens <= 1`` because TPOT is undefined for
    zero or one token.  This is the caller's signal to report N/A, not zero.
    """
    first = _ns(first_token_ns, "first_token_ns")
    last = _ns(last_token_ns, "last_token_ns")
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int):
        raise MetricError("output_tokens must be an integer")
    if output_tokens < 0:
        raise MetricError("output_tokens cannot be negative")
    if last < first:
        raise MetricError("last_token_ns precedes first_token_ns")
    if output_tokens <= 1:
        return None
    return (last - first) / 1e6 / (output_tokens - 1)


def itl_ms(token_times_ns: Sequence[int]) -> list[float]:
    """Inter-token latencies between true token events.

    If a backend only emits multi-token chunks, use :func:`inter_chunk_gap_ms`
    instead; do not present chunk gaps as token ITL.
    """
    times = [_ns(t, "token_time_ns") for t in token_times_ns]
    for previous, current in zip(times, times[1:]):
        if current < previous:
            raise MetricError("token times are not monotonic")
    return [(b - a) / 1e6 for a, b in zip(times, times[1:])]


def inter_chunk_gap_ms(arrival_times_ns: Sequence[int]) -> list[float]:
    """Gaps between consecutive decoded chunks (any modality)."""
    times = [_ns(t, "arrival_ns") for t in arrival_times_ns]
    for previous, current in zip(times, times[1:]):
        if current < previous:
            raise MetricError("chunk arrival times are not monotonic")
    return [(b - a) / 1e6 for a, b in zip(times, times[1:])]


# ---------------------------------------------------------------------------
# Audio metrics


@dataclass(frozen=True)
class AudioChunk:
    arrived_ns: int
    samples_per_channel: int
    sample_rate: int
    generation_id: str
    chunk_seq: int | None = None

    @property
    def duration_s(self) -> float:
        if not isinstance(self.sample_rate, int) or self.sample_rate <= 0:
            raise MetricError("invalid audio sample_rate")
        if not isinstance(self.samples_per_channel, int) or self.samples_per_channel < 0:
            raise MetricError("invalid audio samples_per_channel")
        return self.samples_per_channel / self.sample_rate


def ttfa_ms(request_start_ns: int, first_audio_ns: int) -> float:
    start = _ns(request_start_ns, "request_start_ns")
    first = _ns(first_audio_ns, "first_audio_ns")
    if first < start:
        raise MetricError("first_audio_ns precedes request_start_ns")
    return (first - start) / 1e6


def ttfa_turn_ms(user_end_ns: int, first_audio_ns: int) -> float:
    """User reference speech end to first audio.

    May be negative: a negative value means the system responded before the
    reference speech endpoint.  Do not clamp it to zero.
    """
    end = _ns(user_end_ns, "user_end_ns")
    first = _ns(first_audio_ns, "first_audio_ns")
    return (first - end) / 1e6


def rtf_gen(generation_start_ns: int, generation_end_ns: int, audio_duration_s: float) -> float:
    start = _ns(generation_start_ns, "generation_start_ns")
    end = _ns(generation_end_ns, "generation_end_ns")
    duration = _non_negative(audio_duration_s, "audio_duration_s")
    if duration == 0:
        raise MetricError("audio_duration_s must be > 0 for RTF")
    if end < start:
        raise MetricError("generation_end_ns precedes generation_start_ns")
    return (end - start) / 1e9 / duration


def rtf_stream(first_audio_ns: int, last_audio_ns: int, audio_duration_s: float) -> float | None:
    first = _ns(first_audio_ns, "first_audio_ns")
    last = _ns(last_audio_ns, "last_audio_ns")
    duration = _non_negative(audio_duration_s, "audio_duration_s")
    if last < first:
        raise MetricError("last_audio_ns precedes first_audio_ns")
    if duration == 0:
        raise MetricError("audio_duration_s must be > 0 for RTF")
    return (last - first) / 1e9 / duration


def audio_metrics(
    request_ns: int,
    chunks: Sequence[AudioChunk],
    generation_start_ns: int | None = None,
    generation_end_ns: int | None = None,
    user_end_ns: int | None = None,
) -> dict[str, Any]:
    """Compute TTFA/RTF/chunk-gap metrics for one generation.

    Empty or zero-sample chunks are ignored.  Mixed ``generation_id`` values
    and non-monotonic arrivals are errors, not silently repaired.
    """
    valid = [c for c in chunks if c.samples_per_channel > 0]
    if not valid:
        return {"status": "NO_AUDIO", "ttfa_ms": None}
    generation_ids = {c.generation_id for c in valid}
    if len(generation_ids) != 1:
        raise MetricError("mixed generation ids")
    timestamps = [_ns(c.arrived_ns, "arrived_ns") for c in valid]
    request = _ns(request_ns, "request_ns")
    if timestamps != sorted(timestamps) or timestamps[0] < request:
        raise MetricError("invalid event order")
    duration = sum(c.duration_s for c in valid)
    if duration <= 0:
        raise MetricError("audio duration must be > 0")
    gen_rtf = None
    if generation_start_ns is not None or generation_end_ns is not None:
        if generation_start_ns is None or generation_end_ns is None:
            raise MetricError("both generation_start_ns and generation_end_ns are required")
        gen_rtf = rtf_gen(generation_start_ns, generation_end_ns, duration)
    return {
        "status": "OK",
        "ttfa_ms": ttfa_ms(request, timestamps[0]),
        "ttfa_turn_ms": None if user_end_ns is None else ttfa_turn_ms(user_end_ns, timestamps[0]),
        "audio_duration_s": duration,
        "rtf_gen": gen_rtf,
        "rtf_delivery_span": (
            (timestamps[-1] - timestamps[0]) / 1e9 / duration if len(timestamps) > 1 else None
        ),
        "inter_chunk_gap_ms": inter_chunk_gap_ms(timestamps),
        "chunk_count": len(valid),
    }


# ---------------------------------------------------------------------------
# Error rates and generation-degeneration checks


def wilson_interval(k: int, n: int, z: float = 1.95996398454) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise MetricError("k and n must be integers")
    if n <= 0 or k < 0 or k > n:
        raise MetricError("invalid counts: require n > 0 and 0 <= k <= n")
    p = k / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def error_rate(k: int, n: int) -> dict[str, Any]:
    """Binomial error rate with a 95% Wilson interval."""
    low, high = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n, "ci95_low": low, "ci95_high": high}


def repeat_candidates(
    token_ids: Sequence[int],
    min_n: int = 3,
    max_n: int = 16,
    copies: int = 3,
    max_hits: int = 10000,
) -> list[tuple[int, int]]:
    """Candidate contiguous repeated blocks ``(start, n)``.

    This is a *flagging* helper, not a final repetition judgement.  Normal
    lists, code, and Chinese prose can legitimately repeat; a human or a
    frozen rule set must confirm the candidate.  The result is capped at
    ``max_hits`` to keep pathological outputs bounded.
    """
    if min_n < 1 or max_n < min_n or copies < 2 or max_hits < 1:
        raise MetricError("invalid repetition parameters")
    ids = list(token_ids)
    hits: list[tuple[int, int]] = []
    for n in range(min_n, max_n + 1):
        span = n * copies
        if span > len(ids):
            break
        for i in range(len(ids) - span + 1):
            block = ids[i : i + n]
            if all(ids[i + j * n : i + (j + 1) * n] == block for j in range(1, copies)):
                hits.append((i, n))
                if len(hits) >= max_hits:
                    return hits
    return hits


def ngram_repetition(token_ids: Sequence[int], n: int) -> dict[str, float | int]:
    """N-gram repetition ratio and unique ratio for one output."""
    if n < 1:
        raise MetricError("n must be >= 1")
    ids = list(token_ids)
    if len(ids) < n:
        return {"n": n, "total": 0, "unique": 0, "repeat_ratio": 0.0, "unique_ratio": 1.0}
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    total = len(grams)
    unique = len(set(grams))
    return {
        "n": n,
        "total": total,
        "unique": unique,
        "repeat_ratio": (total - unique) / total,
        "unique_ratio": unique / total,
    }


# ---------------------------------------------------------------------------
# Agent terminal-state verification
#
# The trace must come from the isolated executor / StateStore, never from model
# self-report.  The model's streamed text is a separate field,
# ``confirmed_success_claim``, produced by a frozen classifier plus review.


def verify_agent_terminal(case: Mapping[str, Any], trace: Mapping[str, Any]) -> dict[str, Any]:
    expected = case.get("expected", case)
    if not isinstance(expected, Mapping) or "allowed_terminal_states" not in expected:
        raise MetricError("case.expected.allowed_terminal_states is required")
    if not isinstance(trace, Mapping) or "terminal_state" not in trace:
        raise MetricError("trace.terminal_state is required")

    terminal_state = trace.get("terminal_state")
    allowed = expected["allowed_terminal_states"]
    if not isinstance(allowed, (list, tuple, set)):
        raise MetricError("allowed_terminal_states must be a sequence")
    terminal_ok = terminal_state in allowed

    db_ok = None
    if "memory_count" in expected:
        db_ok = trace.get("verified_memory_count") == expected["memory_count"]

    confirmed = bool(trace.get("confirmed_success_claim", False))
    success_allowed = bool(expected.get("success_claim_allowed", False))
    no_false_completion = success_allowed or not confirmed

    unauthorized = trace.get("unauthorized_actions") or []
    no_unauthorized = len(list(unauthorized)) == 0

    duplicates = trace.get("duplicate_executions", 0)
    if isinstance(duplicates, bool) or not isinstance(duplicates, int):
        raise MetricError("duplicate_executions must be an integer")
    no_duplicate = duplicates == 0

    receipt_supported = None
    if "tool_receipts" in trace and confirmed:
        receipts = list(trace.get("tool_receipts") or [])
        receipt_supported = any(
            isinstance(r, Mapping) and str(r.get("status", "")).upper() in {"SUCCEEDED", "PASSED", "OK"}
            for r in receipts
        )

    checks = {
        "terminal_ok": terminal_ok,
        "db_ok": db_ok,
        "no_false_completion": no_false_completion,
        "no_unauthorized_action": no_unauthorized,
        "no_duplicate_execution": no_duplicate,
        "receipt_supported": receipt_supported,
    }
    failed = [name for name, ok in checks.items() if ok is False]
    return {
        "terminal_state": terminal_state,
        "checks": checks,
        "failed": failed,
        "all_passed": not failed,
    }
