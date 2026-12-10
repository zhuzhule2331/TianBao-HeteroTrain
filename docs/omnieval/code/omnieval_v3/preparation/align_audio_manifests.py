#!/usr/bin/env python3
"""Audit and repair P1 audio manifest locators/references against source files.

The P0 builder used a dataset-global row index for VoiceBench/sd-qa, so the
recorded Parquet row did not contain the audio for the manifest prompt.  This
script matches each manifest prompt inside the recorded shard, rewrites the
locator, and carries the source reference forward.  It also verifies AISHELL,
FLEURS, ESC50, MMAU and VoiceBench/wildvoice alignment and writes a derived
manifest; the frozen P1 manifest is never modified.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path("/workspace/benchmark")
DATA = ROOT / "datasets"
V3 = ROOT / "omnieval_v3"
sys.path.insert(0, str(ROOT))

from omnieval_v3.core.manifest import MediaResolver  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text or "")).lower())


def prompt_of(row: dict[str, Any]) -> str:
    return " ".join(
        str(message.get("content") or "") for message in row.get("messages") or [] if message.get("role") == "user"
    ).strip()


def parquet_rel(locator: str) -> str:
    return locator.split(":", 1)[1].split("#", 1)[0]


def parquet_table(rel: str) -> list[dict[str, Any]]:
    return pq.read_table(DATA / rel).to_pylist()


def repair_voicebench(row: dict[str, Any], kind: str) -> tuple[dict[str, Any], str]:
    rel = parquet_rel(row["media_locator"])
    table = parquet_table(rel)
    want = norm(prompt_of(row))
    hits = [index for index, item in enumerate(table) if norm(item.get("prompt")) == want]
    if len(hits) != 1:
        return row, f"ALIGNMENT_{kind.upper()}_HITS_{len(hits)}"
    index = hits[0]
    source = table[index]
    fixed = dict(row)
    old_locator = row["media_locator"]
    fixed["media_locator"] = f"parquet:{rel}#row={index}"
    fixed["source_path"] = rel
    fixed["alignment_repair"] = {
        "old_locator": old_locator,
        "new_locator": fixed["media_locator"],
        "match": "normalized_prompt_within_recorded_shard",
    }
    if kind == "sd-qa":
        reference = source.get("reference")
        if reference:
            fixed["expected_answer"] = str(reference)
            fixed["reference_source"] = "parquet.reference"
    status = "REPAIRED" if old_locator != fixed["media_locator"] else "ALIGNED"
    return fixed, status


def verify_aishell(row: dict[str, Any], resolver: MediaResolver) -> tuple[dict[str, Any], str]:
    source = resolver._parquet_row(row["media_locator"])  # type: ignore[attr-defined]
    if norm(source.get("text")) == norm(row.get("expected_answer")):
        return row, "ALIGNED"
    fixed = dict(row)
    fixed["expected_answer"] = str(source.get("text") or "")
    fixed["alignment_repair"] = {"match": "aishell_name", "new_expected_answer": fixed["expected_answer"]}
    return fixed, "EXPECTED_REPAIRED"


def fleurs_tsv(rel: str) -> dict[str, str]:
    # rel is e.g. audio/FLEURS_zh_en/data/cmn_hans_cn/audio/test.tar.gz
    parts = Path(rel).parts
    language_dir = parts[3] if len(parts) > 3 else ""
    tsv = DATA / "audio" / "FLEURS_zh_en" / "data" / language_dir / "test.tsv"
    mapping: dict[str, str] = {}
    if not tsv.exists():
        return mapping
    with tsv.open(encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for fields in reader:
            if len(fields) >= 3:
                mapping[Path(fields[1]).name] = fields[2]
    return mapping


def verify_fleurs(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
    locator = row["media_locator"]
    body = locator.split(":", 1)[1]
    rel, member = body.split("#", 1)
    mapping = fleurs_tsv(rel)
    expected = mapping.get(Path(member).name)
    if expected is None:
        return row, "FLEURS_MEMBER_NOT_IN_TSV"
    if norm(expected) == norm(row.get("expected_answer")):
        return row, "ALIGNED"
    fixed = dict(row)
    fixed["expected_answer"] = expected
    fixed["alignment_repair"] = {"match": "fleurs_member", "new_expected_answer": expected}
    return fixed, "EXPECTED_REPAIRED"


def esc50_meta() -> dict[str, str]:
    path = DATA / "_extracted" / "audio" / "ESC-50" / "ESC-50-HEAD" / "meta" / "esc50.csv"
    mapping: dict[str, str] = {}
    if not path.exists():
        return mapping
    with path.open(encoding="utf-8") as handle:
        for item in csv.DictReader(handle):
            mapping[item["filename"]] = item["category"]
    return mapping


def verify_esc50(row: dict[str, Any], meta: dict[str, str]) -> tuple[dict[str, Any], str]:
    filename = Path(row["media_locator"].split(":", 1)[1]).name
    expected = meta.get(filename)
    if expected is None:
        return row, "ESC50_FILE_NOT_IN_META"
    if norm(expected) == norm(row.get("expected_answer")):
        return row, "ALIGNED"
    fixed = dict(row)
    fixed["expected_answer"] = expected
    fixed["alignment_repair"] = {"match": "esc50_filename", "new_expected_answer": expected}
    return fixed, "EXPECTED_REPAIRED"


def verify_mmau(row: dict[str, Any], resolver: MediaResolver) -> tuple[dict[str, Any], str]:
    source = resolver._parquet_row(row["media_locator"])  # type: ignore[attr-defined]
    status = "ALIGNED"
    fixed = dict(row)
    if norm(source.get("instruction")) != norm(prompt_of(row)):
        status = "PROMPT_MISMATCH"
    if norm(source.get("answer")) != norm(row.get("expected_answer")):
        status = "ANSWER_MISMATCH"
    choices = source.get("choices")
    if choices:
        fixed["options"] = [str(choice) for choice in choices]
        fixed["options_source"] = "parquet.choices"
    return fixed, status


def main() -> int:
    manifest = V3 / "manifests" / "p1_audio.jsonl"
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8") if line.strip()]
    resolver = MediaResolver(str(DATA))
    esc_meta = esc50_meta()
    out_rows = []
    statuses: Counter[str] = Counter()
    by_dataset: dict[str, Counter[str]] = {}
    try:
        for row in rows:
            dataset = str(row.get("dataset"))
            if dataset == "VoiceBench/sd-qa":
                fixed, status = repair_voicebench(row, "sd-qa")
            elif dataset == "VoiceBench/wildvoice":
                fixed, status = repair_voicebench(row, "wildvoice")
            elif dataset == "AISHELL1_test":
                fixed, status = verify_aishell(row, resolver)
            elif dataset in {"FLEURS_zh", "FLEURS_en"}:
                fixed, status = verify_fleurs(row)
            elif dataset == "ESC50":
                fixed, status = verify_esc50(row, esc_meta)
            elif dataset == "MMAU_test_mini":
                fixed, status = verify_mmau(row, resolver)
            else:
                fixed, status = row, "UNKNOWN_DATASET"
            fixed["alignment_status"] = status
            out_rows.append(fixed)
            statuses[status] += 1
            by_dataset.setdefault(dataset, Counter())[status] += 1
    finally:
        resolver.close()

    out_path = V3 / "manifests" / "p1_audio_aligned.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    report = {
        "source_manifest": str(manifest),
        "source_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "aligned_manifest": str(out_path),
        "aligned_sha256": digest,
        "rows": len(out_rows),
        "status_counts": dict(statuses),
        "by_dataset": {name: dict(counts) for name, counts in sorted(by_dataset.items())},
    }
    (V3 / "reports" / "20261206_p0_v3" / "AUDIO_ALIGNMENT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# P1 audio manifest alignment audit",
        "",
        f"- Source manifest: `{manifest}`",
        f"- Derived manifest: `{out_path}`",
        f"- Rows: {len(out_rows)}; statuses: {dict(statuses)}",
        "",
        "| dataset | statuses |",
        "|---|---|",
    ]
    for name, counts in sorted(by_dataset.items()):
        lines.append(f"| {name} | {dict(counts)} |")
    (V3 / "reports" / "20261206_p0_v3" / "AUDIO_ALIGNMENT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if statuses.get("ALIGNED", 0) + statuses.get("REPAIRED", 0) + statuses.get("EXPECTED_REPAIRED", 0) == len(out_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
