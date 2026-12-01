"""Read-only parser for concatenated JSON event logs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def parse_records(text: str) -> tuple[list[dict], int]:
    """Parse concatenated JSON objects, returning events and rejected fragments.

    A rejected fragment is a parser diagnostic, not proof that a training step
    failed. Coverage is not a pass/fail criterion.
    """
    decoder = json.JSONDecoder()
    events: list[dict] = []
    rejected = 0
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        i = 0
        while i < len(s):
            while i < len(s) and s[i].isspace():
                i += 1
            if i == len(s):
                break
            try:
                obj, end = decoder.raw_decode(s, i)
            except ValueError:
                rejected += 1
                break
            if isinstance(obj, dict) and "event" in obj:
                events.append(obj)
            else:
                rejected += 1
            i = end
    return events, rejected


def coverage(path: str | Path) -> dict:
    path = Path(path)
    events, rejected = parse_records(path.read_text(encoding="utf-8"))
    pairs = Counter(
        (str(x.get("event")), str(x.get("rank")), str(x.get("step"))) for x in events
    )
    return {
        "scope": "EVENT_COVERAGE_ONLY_NOT_TRAINING_PASS",
        "events": len(events),
        "rejected_fragments": rejected,
        "event_rank_step": [
            {"event": k[0], "rank": k[1], "step": k[2], "count": v}
            for k, v in sorted(pairs.items())
        ],
    }
