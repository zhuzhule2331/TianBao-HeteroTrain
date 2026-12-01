"""Validation and summarization of the frozen claims ledger."""

from __future__ import annotations

import json
from pathlib import Path

VALID_GRADES = {"A", "H", "D", "N"}


def _find_ledger() -> Path:
    candidates = [
        Path(__file__).resolve().parents[2] / "benchmarks" / "claims.json",
        Path.cwd() / "benchmarks" / "claims.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("benchmarks/claims.json not found")


def load_claims(path: str | Path | None = None) -> dict:
    path = Path(path) if path else _find_ledger()
    data = json.loads(path.read_text(encoding="utf-8"))
    claims = data.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("claims ledger has no claims")
    ids = set()
    for claim in claims:
        cid = claim.get("claim_id")
        if not cid or cid in ids:
            raise ValueError(f"missing/duplicate claim id: {cid}")
        ids.add(cid)
        if claim.get("grade") not in VALID_GRADES:
            raise ValueError(f"invalid grade for {cid}")
        if claim.get("acceptance") == "VERIFIED" and claim.get("grade") == "N":
            raise ValueError(f"N claim marked verified: {cid}")
    return data


def summarize_claims(data: dict) -> dict:
    counts = {g: 0 for g in sorted(VALID_GRADES)}
    for claim in data["claims"]:
        counts[claim["grade"]] += 1
    return {
        "total": len(data["claims"]),
        "by_grade": counts,
        "archive_sha256": data.get("archive", {}).get("sha256"),
        "scope": data.get("scope"),
    }


def load_metrics(path: str | Path | None = None) -> dict:
    path = Path(path) if path else _find_ledger().with_name("verified_metrics.json")
    return json.loads(path.read_text(encoding="utf-8"))
