#!/usr/bin/env python3
"""Audit actual Step2516 plan/selected-row contact, not just the admitted pool.

The admitted pool (20,201) is not the same as the samples the trainer actually
consumed.  This script decodes the current plan, the selected rows, and the
parent plan, then checks exact and near-duplicate overlap against the frozen
benchmark prompts.  It answers: "did the actual plan contain this prompt?"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.preparation.overlap_audit import (  # noqa: E402
    BANDS,
    JACCARD_THRESHOLD,
    MAX_SHINGLE_TOKENS,
    MINHASH_N,
    ROWS_PER_BAND,
    ShingleHasher,
    all_tokens,
    chat_user_text,
    jaccard,
    load_benchmarks,
    text_hash,
)


def decode_rows(tokenizer, path: Path) -> list[dict[str, Any]]:
    rows = []
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    row = json.loads(line)
                    rows.append({"ids": row.get("ids") or [], "record_id": row.get("record_id") or line_no,
                                 "source_kind": row.get("source_kind") or path.stem})
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        for index, row in enumerate(data.get("rows") or []):
            rows.append({"ids": row.get("ids") or [], "record_id": row.get("record_id") or index,
                         "source_kind": row.get("source_kind") or path.stem})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--training-dir", required=True)
    parser.add_argument("--parent-plan", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    training_dir = Path(args.training_dir)
    plan_sources = [
        ("plan_current", training_dir / "training/plan.json", False),
        ("selected_rows", training_dir / "training/selected_rows.jsonl", True),
        ("plan_parent", Path(args.parent_plan), False),
    ]
    docs: list[dict[str, Any]] = []
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for source, path, is_jsonl in plan_sources:
        if not path.is_file():
            counts[f"missing_{source}"] += 1
            continue
        rows = decode_rows(tokenizer, path)
        counts[f"{source}_rows"] = len(rows)
        for row in rows:
            text = chat_user_text(tokenizer.decode(row["ids"], skip_special_tokens=False))
            if len(text) < 8:
                continue
            digest = text_hash(text)
            if digest in seen:
                counts[f"{source}_duplicate_text"] += 1
                continue
            seen.add(digest)
            docs.append({"source": source, "record_id": row["record_id"], "text": text})
    print(f"plan documents: {len(docs)} from {dict(counts)}", flush=True)

    bench_docs = load_benchmarks(Path(args.manifest_dir))
    hasher = ShingleHasher()

    for doc in docs:
        shingles = hasher.hashes(all_tokens(doc["text"])[:MAX_SHINGLE_TOKENS])
        doc["shingles"] = shingles
        doc["signature"] = hasher.signature(shingles)

    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for index, doc in enumerate(docs):
        for band in range(BANDS):
            key = (band, tuple(int(x) for x in doc["signature"][band * ROWS_PER_BAND : (band + 1) * ROWS_PER_BAND]))
            buckets[key].append(index)

    exact_index = {text_hash(doc["text"]): doc for doc in docs}
    exact_hits = []
    near_hits = []
    flags: dict[str, dict[str, Any]] = {}
    for bdoc in bench_docs:
        all_toks = all_tokens(bdoc["text"])
        head_toks = all_toks[:MAX_SHINGLE_TOKENS]
        tail_toks = all_toks[-MAX_SHINGLE_TOKENS:] if len(all_toks) > MAX_SHINGLE_TOKENS else head_toks
        head = hasher.hashes(head_toks)
        tail = hasher.hashes(tail_toks) if tail_toks is not head_toks else head
        signature = hasher.signature(head)
        tail_signature = hasher.signature(tail) if tail is not head else signature
        exact = exact_index.get(text_hash(bdoc["text"]))
        candidates: set[int] = set()
        for sig in (signature, tail_signature):
            for band in range(BANDS):
                key = (band, tuple(int(x) for x in sig[band * ROWS_PER_BAND : (band + 1) * ROWS_PER_BAND]))
                candidates.update(buckets.get(key, []))
        best = (0.0, None)
        for index in candidates:
            score = max(jaccard(head, docs[index]["shingles"]), jaccard(tail, docs[index]["shingles"]))
            if score > best[0]:
                best = (score, index)
        sample_id = str(bdoc["sample_id"])
        if exact is not None:
            exact_hits.append(
                {
                    "manifest": bdoc["manifest"],
                    "dataset": bdoc["dataset"],
                    "sample_id": sample_id,
                    "plan_source": exact["source"],
                    "plan_record_id": exact["record_id"],
                    "text": bdoc["text"][:200],
                }
            )
        if best[1] is not None and best[0] >= JACCARD_THRESHOLD:
            near_hits.append(
                {
                    "manifest": bdoc["manifest"],
                    "dataset": bdoc["dataset"],
                    "sample_id": sample_id,
                    "plan_source": docs[best[1]]["source"],
                    "plan_record_id": docs[best[1]]["record_id"],
                    "jaccard": round(best[0], 4),
                    "text": bdoc["text"][:200],
                }
            )
        flags[sample_id] = {
            "sample_id": sample_id,
            "manifest": bdoc["manifest"],
            "dataset": bdoc["dataset"],
            "plan_exact": exact is not None,
            "plan_near": best[1] is not None and best[0] >= JACCARD_THRESHOLD,
            "plan_max_jaccard": round(best[0], 4),
        }

    result = {
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
        "plan_sources": {
            source: str(path.resolve()) for source, path, _ in plan_sources if path.is_file()
        },
        "plan_rows": dict(counts),
        "unique_plan_documents": len(docs),
        "benchmark_prompts": len(bench_docs),
        "exact_matches": len(exact_hits),
        "near_matches_jaccard_ge_0.8": len(near_hits),
        "exact_by_manifest": dict(Counter(hit["manifest"] for hit in exact_hits)),
        "near_by_manifest": dict(Counter(hit["manifest"] for hit in near_hits)),
        "exact_examples": exact_hits[:50],
        "near_examples": near_hits[:50],
        "method": {
            "ngram": 5,
            "minhash": MINHASH_N,
            "bands": BANDS,
            "rows_per_band": ROWS_PER_BAND,
            "jaccard_threshold": JACCARD_THRESHOLD,
            "max_shingle_tokens": MAX_SHINGLE_TOKENS,
        },
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan_contact_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "plan_contact_flags.jsonl").open("w", encoding="utf-8") as handle:
        for sample_id in sorted(flags):
            handle.write(json.dumps(flags[sample_id], ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("plan_rows", "unique_plan_documents", "benchmark_prompts", "exact_matches", "near_matches_jaccard_ge_0.8", "exact_by_manifest", "near_by_manifest")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
