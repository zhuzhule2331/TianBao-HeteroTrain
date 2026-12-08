#!/usr/bin/env python3
"""Training-vs-evaluation overlap audit for OmniEval V3 P0.

Indexes the actual Step2516 admitted/selected token rows (decoded with the
MiniCPM-o tokenizer), plus local persona/mock sources, against every frozen
benchmark prompt.  Reports exact normalized matches and near-duplicates
(5-gram Jaccard >= 0.8, deterministic MinHash/LSH candidate generation).

This is a positive-evidence audit.  It does not turn ``training_overlap=unknown``
into a claim of no overlap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.core.manifest import iter_jsonl  # noqa: E402

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[㐀-鿿]")
CHAT_USER_RE = re.compile(r"<\|im_start\|>\s*user\s*\n?(.*?)<\|im_end\|>", re.S)
MAX_SHINGLE_TOKENS = 2000
NGRAM = 5
MINHASH_N = 32
BANDS = 4
ROWS_PER_BAND = 8
JACCARD_THRESHOLD = 0.8


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^\w㐀-鿿]+", "", text)
    return text


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def all_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(unicodedata.normalize("NFKC", text or "").lower())


def tokens(text: str, limit: int = MAX_SHINGLE_TOKENS) -> list[str]:
    return all_tokens(text)[:limit]


class ShingleHasher:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.base = np.uint64(1099511628211)
        self.salts = np.array(
            [random.Random(42 + i).getrandbits(63) for i in range(MINHASH_N)],
            dtype=np.uint64,
        )

    def hashes(self, toks: list[str]) -> np.ndarray:
        if len(toks) < NGRAM:
            return np.array([], dtype=np.uint64)
        ids = np.fromiter(
            (self.vocab.setdefault(tok, len(self.vocab) + 1) for tok in toks),
            dtype=np.uint64,
            count=len(toks),
        )
        span = len(ids) - NGRAM + 1
        values = np.zeros(span, dtype=np.uint64)
        for offset in range(NGRAM):
            values = values * self.base + ids[offset : offset + span]
        return np.unique(values)

    def signature(self, shingles: np.ndarray) -> np.ndarray:
        if shingles.size == 0:
            return np.zeros(MINHASH_N, dtype=np.uint64)
        return np.array([int(np.min(shingles ^ salt)) for salt in self.salts], dtype=np.uint64)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    intersection = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - intersection
    return intersection / union if union else 0.0


def chat_user_text(decoded: str) -> str:
    blocks = CHAT_USER_RE.findall(decoded)
    return "\n".join(blocks).strip() if blocks else decoded.strip()


def load_training(
    tokenizer,
    training_dir: Path,
    enable_local: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    eval_only: list[dict[str, Any]] = []
    seen: set[str] = set()
    stats: Counter[str] = Counter()

    def add(source: str, source_kind: str, record_id: str, text: str) -> None:
        text = (text or "").strip()
        if len(text) < 8:
            return
        digest = text_hash(text)
        if not digest or digest in seen:
            return
        seen.add(digest)
        docs.append({"source": source, "source_kind": source_kind, "record_id": record_id, "text": text})
        stats[source_kind] += 1

    admitted_path = training_dir / "admitted_tokens.jsonl"
    if admitted_path.is_file():
        with admitted_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                decoded = tokenizer.decode(row.get("ids") or [], skip_special_tokens=False)
                add(
                    "admitted_tokens",
                    str(row.get("source_kind") or "admitted"),
                    str(row.get("record_id") or line_no),
                    chat_user_text(decoded),
                )
                if line_no % 2000 == 0:
                    print(f"admitted decoded {line_no}", flush=True)

    selected_path = training_dir / "selected_rows.jsonl"
    if selected_path.is_file():
        with selected_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                decoded = tokenizer.decode(row.get("ids") or [], skip_special_tokens=False)
                add(
                    "selected_rows",
                    f"selected_{row.get('source_kind')}",
                    str(row.get("record_id") or line_no),
                    chat_user_text(decoded),
                )

    if enable_local:
        local_sources = [
            ("persona_identity_v4_sft", ROOT.parent / "loratrain/data_ready/persona_identity_v4_sft.jsonl", True),
            ("agent_mock_preview", ROOT.parent / "loratrain/train_agent_mock_preview.jsonl", True),
        ]
        for name, path, is_training in local_sources:
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    messages = row.get("messages") or []
                    text = "\n".join(
                        str(m.get("content") or "") for m in messages if m.get("role") == "user"
                    ).strip()
                    if not text:
                        text = str(row.get("question") or "")
                    add(name, name, str(row.get("id") or line_no), text)
        heldout = ROOT.parent / "loratrain/data_ready/persona_identity_v3_heldout.jsonl"
        if heldout.is_file():
            with heldout.open(encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    text = str(row.get("question") or "").strip()
                    if text:
                        eval_only.append(
                            {"source": "persona_identity_v3_heldout", "record_id": str(line_no), "text": text}
                        )

    return docs, eval_only, {"unique_training_docs": len(docs), "by_source_kind": dict(stats), "eval_only_docs": len(eval_only)}


def load_benchmarks(manifest_dir: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for path in sorted(manifest_dir.glob("*.jsonl")):
        count = 0
        for row in iter_jsonl(path):
            text = "\n".join(
                str(m.get("content") or "") for m in (row.get("messages") or []) if m.get("role") == "user"
            ).strip()
            if not text:
                text = str(row.get("question") or "").strip()
            if len(text) < 8:
                continue
            docs.append(
                {
                    "manifest": path.name,
                    "dataset": row.get("dataset"),
                    "sample_id": row.get("sample_id"),
                    "training_overlap": row.get("training_overlap"),
                    "split": row.get("split"),
                    "text": text,
                }
            )
            count += 1
        print(f"benchmark {path.name}: {count} text prompts", flush=True)
    return docs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--training-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--no-local", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    training_docs, eval_only_docs, training_stats = load_training(
        tokenizer, Path(args.training_dir), enable_local=not args.no_local
    )
    bench_docs = load_benchmarks(Path(args.manifest_dir))
    print(f"prepared training={len(training_docs)} eval_only={len(eval_only_docs)} benchmark={len(bench_docs)}", flush=True)

    hasher = ShingleHasher()

    def build(doc: dict[str, Any], text: str) -> None:
        shingles = hasher.hashes(tokens(text))
        doc["shingles"] = shingles
        doc["signature"] = hasher.signature(shingles)

    # Training exact index and near index.
    exact_train: dict[str, dict[str, Any]] = {}
    for index, doc in enumerate(training_docs):
        build(doc, doc["text"])
        exact_train.setdefault(text_hash(doc["text"]), doc)
        if index % 2000 == 0:
            print(f"training shingles {index}/{len(training_docs)}", flush=True)

    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for index, doc in enumerate(training_docs):
        signature = doc["signature"]
        for band in range(BANDS):
            key = (band, tuple(int(x) for x in signature[band * ROWS_PER_BAND : (band + 1) * ROWS_PER_BAND]))
            buckets[key].append(index)

    # Benchmark signatures.  Use head and tail shingles so a question at the end
    # of a long LongBench context is still compared.
    for index, doc in enumerate(bench_docs):
        all_toks = all_tokens(doc["text"])
        head_toks = all_toks[:MAX_SHINGLE_TOKENS]
        tail_toks = all_toks[-MAX_SHINGLE_TOKENS:] if len(all_toks) > MAX_SHINGLE_TOKENS else head_toks
        head = hasher.hashes(head_toks)
        tail = hasher.hashes(tail_toks) if tail_toks is not head_toks else head
        doc["shingles"] = head
        doc["tail_shingles"] = tail
        doc["signature"] = hasher.signature(head)
        doc["tail_signature"] = hasher.signature(tail) if tail is not head else doc["signature"]
        if index % 2000 == 0:
            print(f"benchmark shingles {index}/{len(bench_docs)}", flush=True)

    exact_hits: list[dict[str, Any]] = []
    near_hits: list[dict[str, Any]] = []
    flags: dict[str, dict[str, Any]] = {}
    for doc in bench_docs:
        digest = text_hash(doc["text"])
        exact = exact_train.get(digest)
        candidates: set[int] = set()
        for signature in (doc["signature"], doc["tail_signature"]):
            for band in range(BANDS):
                key = (band, tuple(int(x) for x in signature[band * ROWS_PER_BAND : (band + 1) * ROWS_PER_BAND]))
                candidates.update(buckets.get(key, []))
        best: tuple[float, int | None, str] = (0.0, None, "")
        for index in candidates:
            train = training_docs[index]
            score = max(
                jaccard(doc["shingles"], train["shingles"]),
                jaccard(doc["tail_shingles"], train["shingles"]),
            )
            if score > best[0]:
                best = (score, index, "tail" if jaccard(doc["tail_shingles"], train["shingles"]) >= jaccard(doc["shingles"], train["shingles"]) else "head")
        sample_id = str(doc["sample_id"])
        if exact is not None:
            exact_hits.append(
                {
                    "manifest": doc["manifest"],
                    "dataset": doc["dataset"],
                    "sample_id": sample_id,
                    "training_source": exact["source"],
                    "training_kind": exact["source_kind"],
                    "training_id": exact["record_id"],
                    "text": doc["text"][:200],
                }
            )
        if best[1] is not None and best[0] >= JACCARD_THRESHOLD:
            train = training_docs[best[1]]
            near_hits.append(
                {
                    "manifest": doc["manifest"],
                    "dataset": doc["dataset"],
                    "sample_id": sample_id,
                    "training_source": train["source"],
                    "training_kind": train["source_kind"],
                    "training_id": train["record_id"],
                    "jaccard": round(best[0], 4),
                    "matched_region": best[2],
                    "text": doc["text"][:200],
                }
            )
        flags[sample_id] = {
            "sample_id": sample_id,
            "manifest": doc["manifest"],
            "dataset": doc["dataset"],
            "exact_match": exact is not None,
            "near_match": best[1] is not None and best[0] >= JACCARD_THRESHOLD,
            "max_jaccard": round(best[0], 4),
            "training_overlap_field": doc.get("training_overlap"),
        }

    # Self-match check for explicitly held-out local rows: report, do not hide.
    heldout_self = []
    for doc in eval_only_docs:
        digest = text_hash(doc["text"])
        if digest in exact_train:
            heldout_self.append({"heldout_id": doc["record_id"], "matched_training": exact_train[digest]["record_id"]})

    exceeded = [
        doc for doc in training_docs if len(all_tokens(doc["text"])) >= MAX_SHINGLE_TOKENS
    ]
    result = {
        "generated_at": now(),
        "elapsed_s": round(time.time() - started, 2),
        "training_stats": training_stats,
        "eval_only_self_matches": heldout_self,
        "benchmark_prompts": len(bench_docs),
        "exact_matches": len(exact_hits),
        "near_matches_jaccard_ge_0.8": len(near_hits),
        "exact_examples": exact_hits[:50],
        "near_examples": near_hits[:50],
        "exact_by_manifest": dict(Counter(hit["manifest"] for hit in exact_hits)),
        "near_by_manifest": dict(Counter(hit["manifest"] for hit in near_hits)),
        "training_docs_truncated_for_near_dup": len(exceeded),
        "method": {
            "normalization": "NFKC lower, remove whitespace/punctuation for exact; head/tail 5-gram tokens for near",
            "ngram": NGRAM,
            "minhash": MINHASH_N,
            "lsh_bands": BANDS,
            "rows_per_band": ROWS_PER_BAND,
            "jaccard_threshold": JACCARD_THRESHOLD,
            "max_shingle_tokens": MAX_SHINGLE_TOKENS,
            "note": "Near-dup is candidate flagging; examples are in the report. Unknown provenance remains unknown.",
        },
    }
    (out_dir / "overlap_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "overlap_flags.jsonl").open("w", encoding="utf-8") as handle:
        for sample_id in sorted(flags):
            handle.write(json.dumps(flags[sample_id], ensure_ascii=False) + "\n")
    with (out_dir / "overlap_hits.jsonl").open("w", encoding="utf-8") as handle:
        for hit in exact_hits:
            row = dict(hit)
            row["match_type"] = "exact"
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        for hit in near_hits:
            row = dict(hit)
            row["match_type"] = "near"
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    lines = [
        "# DATA_LEAKAGE_REPORT — OmniEval V3 P0",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Training documents indexed: {len(training_docs)}",
        f"- Benchmark prompts indexed: {len(bench_docs)}",
        f"- Exact normalized-text matches: {len(exact_hits)}",
        f"- Near-duplicate matches (5-gram Jaccard >= 0.8): {len(near_hits)}",
        f"- Explicit held-out self-matches: {len(heldout_self)}",
        f"- Training docs truncated for near-dup at {MAX_SHINGLE_TOKENS} tokens: {len(exceeded)}",
        "",
        "## Source breakdown",
        "",
        "```json",
        json.dumps(training_stats, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Exact matches by manifest",
        "",
        "```json",
        json.dumps(result["exact_by_manifest"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Near matches by manifest",
        "",
        "```json",
        json.dumps(result["near_by_manifest"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Examples",
        "",
        "```json",
        json.dumps({"exact": exact_hits[:20], "near": near_hits[:20]}, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Interpretation",
        "",
        "- This is positive-evidence detection, not a proof of no leakage. `training_overlap=unknown` remains unknown.",
        "- The audit indexes the actual Step2516 admitted/selected token rows decoded with the model tokenizer.",
        "- `persona_identity_v3_heldout` is treated as eval-only; any self-match is reported separately.",
        "- `private_long.exact_eval_overlap=165` in admission.json is a documented exclusion from the training pool; this audit checks what was admitted, not what was excluded.",
        "- Standard benchmarks are not relabelled held-out. Only explicit `training_overlap=false` local rows are holdout candidates.",
        "",
    ]
    (out_dir / "DATA_LEAKAGE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["training_stats", "benchmark_prompts", "exact_matches", "near_matches_jaccard_ge_0.8", "elapsed_s"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
