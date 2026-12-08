#!/usr/bin/env python3
"""Assemble the frozen V3 manifest index with source and P1 selection hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.core.manifest import iter_jsonl, summary  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest-dir", required=True)
    parser.add_argument("--p1-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--validation", default=None)
    parser.add_argument("--manifest-index", default=None)
    args = parser.parse_args()

    source_dir = Path(args.source_manifest_dir)
    p1_dir = Path(args.p1_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    index = {}
    if args.manifest_index:
        index = json.loads(Path(args.manifest_index).read_text(encoding="utf-8"))

    sources: dict[str, Any] = {}
    total_rows = 0
    for path in sorted(source_dir.glob("*.jsonl")):
        rows = list(iter_jsonl(path))
        total_rows += len(rows)
        sources[path.name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "rows": len(rows),
            "summary": summary(rows),
            "roles": (index.get("roles") or {}).get(path.stem, []),
            "source_manifest_version": index.get("manifest_version"),
        }

    p1 = json.loads((p1_dir / "p1_selection_summary.json").read_text(encoding="utf-8"))
    derived = {}
    source_names = set(sources)
    for path in sorted(p1_dir.glob("*.jsonl")):
        if path.name in source_names or path.name.startswith("token_lengths"):
            continue
        derived[path.name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "rows": sum(1 for _ in iter_jsonl(path)),
        }
    validation = None
    if args.validation and Path(args.validation).is_file():
        validation = json.loads(Path(args.validation).read_text(encoding="utf-8"))

    result = {
        "protocol": "omnieval-v3",
        "manifest_version": "v20261206_p0_v3",
        "frozen_at": "2026-12-06",
        "seed": 42,
        "source_manifest_version": index.get("manifest_version", "v20261205_p0b"),
        "source_manifests": sources,
        "source_total_rows": total_rows,
        "derived_manifests": derived,
        "p1_selection": p1,
        "validation": {
            "manifest_validation": args.validation,
            "manifest_validation_summary": None
            if validation is None
            else {
                "total_rows": validation.get("total_rows"),
                "total_media_rows": validation.get("total_media_rows"),
                "total_decoded_or_probed": validation.get("total_decoded_or_probed"),
                "total_failures": validation.get("total_failures"),
            },
        },
        "rules": [
            "Source manifests are read-only; P1 selections are derived files with source line numbers.",
            "sample_id and seed=42 are fixed; BASE and FFT2516 must use the same case IDs.",
            "training_overlap=unknown is not a claim of no overlap.",
            "A sample whose media cannot be resolved and decoded is not READY.",
            "No synthetic media is used as a substitute for real media.",
        ],
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path} ({total_rows} source rows, {len(sources)} manifests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
