#!/usr/bin/env python3
"""Validate frozen manifests and physically decode/ffprobe their media.

This is a P0 read-only audit.  It does not modify datasets, manifests, or
models.  Failures are recorded individually in JSONL; a clean path-existence
check is not treated as proof that media is usable.

Run from the benchmark root, for example:

  /workspace/.venv/bin/python -I \
      omnieval_v3/preparation/validate_manifests.py \
      --manifest-dir datasets/manifests/v20261205_p0b \
      --data-root datasets \
      --out-dir omnieval_v3/reports/20261206_p0_v3 \
      --decode-images --decode-audio --ffprobe-videos
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import soundfile as sf
from PIL import Image

# Running with -I removes cwd from sys.path; add this checkout explicitly.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnieval_v3.core.manifest import (  # noqa: E402
    MediaResolver,
    read_jsonl,
    summary,
    validate_manifest,
)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def ffprobe(path: Path) -> tuple[bool, str, dict[str, Any]]:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", {}
    if proc.returncode != 0:
        return False, proc.stderr.strip()[:800], {}
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return False, f"ffprobe JSON error: {exc}", {}
    streams = info.get("streams") or []
    if not streams:
        return False, "no streams", info
    suffix = path.suffix.lower()
    if suffix in {".mp4", ".mkv", ".webm", ".mov", ".avi"}:
        if not any(s.get("codec_type") == "video" for s in streams):
            return False, "no video stream", info
    return True, "", info


def decode_audio(item: Any) -> tuple[bool, str, float | None]:
    try:
        if isinstance(item, Path):
            data, rate = sf.read(str(item), always_2d=False)
        elif isinstance(item, (bytes, bytearray)):
            data, rate = sf.read(io.BytesIO(bytes(item)), always_2d=False)
        else:
            return False, f"unsupported audio item {type(item).__name__}", None
        frames = int(len(data))
        duration = frames / rate if rate else None
        if frames == 0:
            return False, "zero audio frames", duration
        return True, "", duration
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", None


def decode_image(item: Any) -> tuple[bool, str]:
    try:
        if isinstance(item, Image.Image):
            item.load()
            if item.width <= 0 or item.height <= 0:
                return False, "zero image dimensions"
            return True, ""
        if isinstance(item, (bytes, bytearray)):
            with Image.open(io.BytesIO(bytes(item))) as image:
                image.load()
                if image.width <= 0 or image.height <= 0:
                    return False, "zero image dimensions"
            return True, ""
        if isinstance(item, Path):
            with Image.open(item) as image:
                image.load()
            return True, ""
        return False, f"unsupported image item {type(item).__name__}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def locator_sort_key(row: dict[str, Any]) -> tuple:
    """Group rows by media file/row group to avoid Parquet cache thrashing.

    The result order is irrelevant to the audit; this only makes each row group
    be read once for randomly ordered manifests such as VoiceBench.
    """
    locator = row.get("media_locator") or ""
    sample = str(row.get("sample_id"))
    if locator.startswith("parquet:"):
        body = locator[len("parquet:") :]
        relative, _, fragment = body.partition("#")
        if fragment.startswith("row="):
            value = fragment[len("row=") :]
            if ":" in value:
                row_group, local = (int(part) for part in value.split(":", 1))
            else:
                row_group, local = int(value), 0
            return (0, relative, row_group, local, sample)
        return (0, relative, 10**12, 0, fragment, sample)
    if locator.startswith("tar:"):
        return (1, locator[len("tar:") :].split("#", 1)[0], 0, 0, sample)
    if locator.startswith("file:"):
        return (2, locator[len("file:") :], 0, 0, sample)
    paths = row.get("media_paths") or []
    if paths:
        return (2, str(paths[0]), 0, 0, sample)
    return (9, "", 0, 0, sample)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--decode-images", action="store_true")
    parser.add_argument("--decode-audio", action="store_true")
    parser.add_argument("--ffprobe-videos", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="debug only; not a formal audit")
    parser.add_argument("--only", action="append", default=None, help="debug only: manifest filename")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    failures_path = out_dir / "manifest_validation_failures.jsonl"
    log_path = out_dir / "manifest_validation.log"
    start = time.time()

    def log(message: str) -> None:
        line = f"[{now()}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    resolver = MediaResolver(data_root)
    files: dict[str, Any] = {}
    all_failures: list[dict[str, Any]] = []
    total_rows = 0
    total_media = 0
    total_decoded = 0
    total_ffprobed = 0
    ffprobe_cache: dict[str, tuple[bool, str, dict[str, Any]]] = {}

    with failures_path.open("w", encoding="utf-8") as failure_handle:
        for manifest_path in sorted(manifest_dir.glob("*.jsonl")):
            name = manifest_path.name
            if args.only and name not in set(args.only):
                continue
            log(f"start {name}")
            rows = read_jsonl(manifest_path)
            if args.limit:
                rows = rows[: args.limit]
            schema_errors = validate_manifest(rows, source=name)
            rows = sorted(rows, key=locator_sort_key)
            counts: Counter[str] = Counter()
            dataset_counts: dict[str, Counter[str]] = defaultdict(Counter)
            for index, row in enumerate(rows):
                total_rows += 1
                dataset = str(row.get("dataset"))
                dataset_counts[dataset]["rows"] += 1
                modality = set(row.get("modality") or [])
                has_media = bool(row.get("media_paths") or row.get("media_locator"))
                if not has_media:
                    counts["text_only_rows"] += 1
                    dataset_counts[dataset]["text_only_rows"] += 1
                    continue
                total_media += 1
                dataset_counts[dataset]["media_rows"] += 1
                problems = resolver.check_reference(row)
                for problem in problems:
                    failure = {
                        "manifest": name,
                        "sample_id": row.get("sample_id"),
                        "dataset": dataset,
                        "stage": "reference",
                        "error": problem,
                    }
                    all_failures.append(failure)
                    failure_handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    counts["reference_failures"] += 1
                    dataset_counts[dataset]["reference_failures"] += 1
                if problems:
                    continue
                try:
                    items = resolver.resolve(row, decode_image=args.decode_images)
                except Exception as exc:
                    failure = {
                        "manifest": name,
                        "sample_id": row.get("sample_id"),
                        "dataset": dataset,
                        "stage": "resolve",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    all_failures.append(failure)
                    failure_handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    counts["resolve_failures"] += 1
                    dataset_counts[dataset]["resolve_failures"] += 1
                    continue
                for item in items:
                    try:
                        if "image" in modality and args.decode_images and not isinstance(item, Path):
                            ok, error = decode_image(item)
                            stage = "image_decode"
                        elif "audio" in modality and args.decode_audio and "video" not in modality:
                            ok, error, _ = decode_audio(item)
                            stage = "audio_decode"
                        elif isinstance(item, Path) and args.ffprobe_videos:
                            cache_key = str(item)
                            if cache_key not in ffprobe_cache:
                                ffprobe_cache[cache_key] = ffprobe(item)
                            ok, error, _ = ffprobe_cache[cache_key]
                            stage = "ffprobe"
                            total_ffprobed += 1
                        elif isinstance(item, Path) and "video" in modality:
                            ok, error = item.is_file(), "" if item.is_file() else "missing file"
                            stage = "file_exists"
                        else:
                            ok, error = True, ""
                            stage = "metadata_only"
                    except Exception as exc:
                        ok, error = False, f"{type(exc).__name__}: {exc}"
                        stage = "exception"
                    if ok:
                        counts[f"{stage}_ok"] += 1
                        dataset_counts[dataset][f"{stage}_ok"] += 1
                        total_decoded += 1
                    else:
                        failure = {
                            "manifest": name,
                            "sample_id": row.get("sample_id"),
                            "dataset": dataset,
                            "stage": stage,
                            "error": error,
                        }
                        all_failures.append(failure)
                        failure_handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
                        counts[f"{stage}_failures"] += 1
                        dataset_counts[dataset][f"{stage}_failures"] += 1
                if (index + 1) % args.progress_every == 0:
                    log(f"  {name}: {index + 1}/{len(rows)} rows; failures so far {len(all_failures)}")
            files[name] = {
                "rows": len(rows),
                "schema_errors": schema_errors[:50],
                "schema_error_count": len(schema_errors),
                "counts": dict(counts),
                "datasets": {key: dict(value) for key, value in sorted(dataset_counts.items())},
                "summary": summary(rows),
            }
            log(f"done {name}: rows={len(rows)} schema_errors={len(schema_errors)} failures={sum(v for k,v in counts.items() if k.endswith('_failures'))}")

    resolver.close()
    elapsed = time.time() - start
    result = {
        "generated_at": now(),
        "manifest_dir": str(manifest_dir.resolve()),
        "data_root": str(data_root.resolve()),
        "elapsed_s": round(elapsed, 2),
        "total_rows": total_rows,
        "total_media_rows": total_media,
        "total_decoded_or_probed": total_decoded,
        "total_ffprobed": total_ffprobed,
        "total_failures": len(all_failures),
        "files": files,
        "failures_file": str(failures_path.resolve()),
        "note": "Text-only rows are not media-validated. A reference check is not a decode.",
    }
    (out_dir / "manifest_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(
        "SUMMARY "
        + json.dumps(
            {
                "rows": total_rows,
                "media_rows": total_media,
                "decoded_or_probed": total_decoded,
                "failures": len(all_failures),
                "elapsed_s": round(elapsed, 2),
            },
            ensure_ascii=False,
        )
    )
    return 1 if all_failures or any(
        item["schema_error_count"] for item in files.values()
    ) else 0


if __name__ == "__main__":
    raise SystemExit(main())
