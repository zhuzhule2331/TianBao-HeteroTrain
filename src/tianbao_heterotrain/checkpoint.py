"""Structural checks for a TT_RAW_V1 manifest.

The final archive contains a manifest and rank metadata, not the multi-GiB
rank binaries. This module deliberately validates only JSON structure.
"""

from __future__ import annotations

from pathlib import Path


def validate_manifest(path: str | Path) -> dict:
    import json

    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if data.get("format") != "TT_RAW_V1":
        errors.append("format must be TT_RAW_V1")
    if data.get("complete") is not True:
        errors.append("complete must be true")
    if not isinstance(data.get("step"), int) or data["step"] <= 0:
        errors.append("step must be a positive integer")
    if data.get("world") != 2:
        errors.append("world must be 2")
    files = data.get("files")
    if not isinstance(files, list) or [x.get("rank") for x in files] != [0, 1]:
        errors.append("files must contain ranks [0, 1]")
    else:
        for item in files:
            if not isinstance(item.get("size"), int) or item["size"] <= 0:
                errors.append(f"rank {item.get('rank')} has invalid size")
            for key in ("sha256", "metadata_sha256"):
                value = item.get(key)
                if not isinstance(value, str) or len(value) != 64:
                    errors.append(f"rank {item.get('rank')} has invalid {key}")
    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "step": data.get("step")}
