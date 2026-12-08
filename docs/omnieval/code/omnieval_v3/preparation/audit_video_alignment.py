#!/usr/bin/env python3
"""Check that P1 video manifest prompts/answers match the source annotations."""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path("/workspace/benchmark")
DATA = ROOT / "datasets"
V3 = ROOT / "omnieval_v3"


def norm(text: Any) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text or "")).lower())


def prompt_of(row: dict[str, Any]) -> str:
    return "\n".join(
        str(message.get("content") or "") for message in row.get("messages") or [] if message.get("role") == "user"
    ).strip()


def audit_avqa(rows: list[dict[str, Any]]) -> dict[str, Counter]:
    source = json.loads((DATA / "video/AVQA/val_qa.json").read_text(encoding="utf-8"))
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in source:
        by_video[str(item.get("video_name"))].append(item)
    counts: Counter = Counter()
    for row in rows:
        video = row["source_group_id"].split(":", 1)[1]
        candidates = by_video.get(video, [])
        question = prompt_of(row)
        hits = [c for c in candidates if norm(c.get("question_text")) == norm(question)]
        if not hits:
            counts["PROMPT_NOT_FOUND"] += 1
            continue
        item = hits[0]
        counts["PROMPT_MATCH"] += 1
        if list(item.get("multi_choice") or []) == list(row.get("options") or []):
            counts["OPTIONS_MATCH"] += 1
        else:
            counts["OPTIONS_MISMATCH"] += 1
        if int(item.get("answer", -1)) == int(row.get("expected_answer", -2)):
            counts["ANSWER_MATCH"] += 1
        else:
            counts["ANSWER_MISMATCH"] += 1
    return {"AVQA": counts}


def audit_mvbench(rows: list[dict[str, Any]]) -> dict[str, Counter]:
    counts: Counter = Counter()
    cache: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {}
    for row in rows:
        task, video = row["source_group_id"].split(":")[1:]
        source_path = DATA / "video/MVBench/json" / f"{task}.json"
        if task not in cache:
            data = json.loads(source_path.read_text(encoding="utf-8"))
            index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for item in data:
                key = (Path(str(item.get("video"))).name, norm(item.get("question")))
                index[key].append(item)
            cache[task] = index
        key = (video, norm(prompt_of(row)))
        hits = cache[task].get(key, [])
        if len(hits) != 1:
            counts[f"SOURCE_HITS_{len(hits)}"] += 1
            continue
        item = hits[0]
        counts["PROMPT_MATCH"] += 1
        if [str(x) for x in item.get("candidates") or []] == [str(x) for x in row.get("options") or []]:
            counts["OPTIONS_MATCH"] += 1
        else:
            counts["OPTIONS_MISMATCH"] += 1
        if norm(item.get("answer")) == norm(row.get("expected_answer")):
            counts["ANSWER_MATCH"] += 1
        else:
            counts["ANSWER_MISMATCH"] += 1
    return {"MVBench": counts}


def audit_videomme(rows: list[dict[str, Any]]) -> dict[str, Counter]:
    table = pq.read_table(DATA / "video/Video-MME/videomme/test-00000-of-00001.parquet").to_pylist()
    by_id = {str(item.get("question_id")): item for item in table}
    counts: Counter = Counter()
    for row in rows:
        qid = row["sample_id"].split("_", 2)[-1]
        item = by_id.get(qid)
        if item is None:
            counts["SOURCE_NOT_FOUND"] += 1
            continue
        prompt = prompt_of(row)
        if norm(prompt).startswith(norm(item.get("question"))):
            counts["PROMPT_PREFIX_MATCH"] += 1
        else:
            counts["PROMPT_MISMATCH"] += 1
        if norm(item.get("answer")) == norm(row.get("expected_answer")):
            counts["ANSWER_MATCH"] += 1
        else:
            counts["ANSWER_MISMATCH"] += 1
    return {"Video-MME": counts}


def audit_streamingbench(rows: list[dict[str, Any]]) -> dict[str, Counter]:
    cache: dict[str, dict[str, dict[str, Any]]] = {}
    counts: Counter = Counter()
    for row in rows:
        source_rel = row.get("source_path")
        if not source_rel:
            counts["NO_SOURCE_PATH"] += 1
            continue
        source_path = DATA / source_rel
        key = str(source_path)
        if key not in cache:
            with source_path.open(encoding="utf-8") as handle:
                cache[key] = {str(item.get("question_id")): item for item in csv.DictReader(handle)}
        # sample_id: streamingbench_<task>_sNNN_<CSV question_id>
        parts = row["sample_id"].split("_", 3)
        qid = parts[3] if len(parts) == 4 else row["sample_id"]
        item = cache[key].get(qid)
        if item is None:
            # Fall back to stripping the leading "streamingbench_<task>_sNNN_" prefix.
            candidates = [v for k, v in cache[key].items() if k.replace(" ", "_") in row["sample_id"]]
            item = candidates[0] if len(candidates) == 1 else None
        if item is None:
            counts["SOURCE_NOT_FOUND"] += 1
            continue
        if norm(item.get("question")) == norm(prompt_of(row)):
            counts["PROMPT_MATCH"] += 1
        else:
            counts["PROMPT_MISMATCH"] += 1
        expected = item.get("answer") or item.get("ground_truth_output")
        if norm(expected) == norm(row.get("expected_answer")):
            counts["ANSWER_MATCH"] += 1
        else:
            counts["ANSWER_MISMATCH"] += 1
    return {"StreamingBench": counts}


def audit_egocentric(rows: list[dict[str, Any]]) -> dict[str, Counter]:
    source = json.loads((DATA / "video/Egocentric_sample/annotations/nlq.json").read_text(encoding="utf-8"))
    by_video: dict[str, list[str]] = defaultdict(list)
    for clip in source.get("clips", []):
        for annotation in clip.get("annotations", []):
            for query in annotation.get("queries", []):
                by_video[str(query.get("video_uid"))].append(str(query.get("query")))
    counts: Counter = Counter()
    for row in rows:
        video = row["source_group_id"].split(":", 1)[1]
        queries = by_video.get(video, [])
        if norm(prompt_of(row)) in {norm(q) for q in queries}:
            counts["PROMPT_MATCH"] += 1
        else:
            counts["PROMPT_MISMATCH"] += 1
    return {"Egocentric_sample": counts}


def main() -> int:
    rows = [json.loads(line) for line in (V3 / "manifests/p1_video.jsonl").open(encoding="utf-8") if line.strip()]
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row.get("dataset"))].append(row)
    results: dict[str, dict[str, int]] = {}
    if by_dataset.get("AVQA"):
        results.update(audit_avqa(by_dataset["AVQA"]))
    if by_dataset.get("MVBench"):
        results.update(audit_mvbench(by_dataset["MVBench"]))
    if by_dataset.get("Video-MME"):
        results.update(audit_videomme(by_dataset["Video-MME"]))
    if by_dataset.get("StreamingBench"):
        results.update(audit_streamingbench(by_dataset["StreamingBench"]))
    if by_dataset.get("Egocentric_sample"):
        results.update(audit_egocentric(by_dataset["Egocentric_sample"]))
    report = {"rows": len(rows), "datasets": {name: dict(counts) for name, counts in results.items()}}
    (V3 / "reports/20261206_p0_v3/VIDEO_ALIGNMENT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
