"""Frozen-manifest loading and media resolution.

The locator grammar is the one established by the frozen P0C manifests
(``preparation/dataset_loader.py``):

* ``parquet:<path>#row=<global_index>``
* ``parquet:<path>#row=<row_group>:<local_index>``
* ``parquet:<path>#name=<column_value>``
* ``tar:<archive>#<member>``
* ``file:<path>``

This module adds per-file caches so a full manifest audit does not reopen the
same Parquet row group for every sample.  It is intentionally read-only.
"""
from __future__ import annotations

import bisect
import io
import json
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq
from PIL import Image

REQUIRED = ["sample_id", "dataset", "split", "task_type", "modality", "messages"]
ID_COLUMNS = ("name", "id", "question_id", "video_id", "image_id")


class ManifestError(ValueError):
    pass


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ManifestError(f"{path}:{line_no}: row is not an object")
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"{path}:{line_no}: invalid JSON: {exc}") from exc


def validate_manifest(rows: list[dict[str, Any]], source: str = "<memory>") -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        for key in REQUIRED:
            if key not in row:
                errors.append(f"{source}:row {index}: missing {key}")
        sample_id = row.get("sample_id")
        if not sample_id:
            errors.append(f"{source}:row {index}: empty sample_id")
        elif sample_id in seen:
            errors.append(f"{source}:row {index}: duplicate sample_id {sample_id}")
        else:
            seen.add(sample_id)
        modality = row.get("modality")
        if not isinstance(modality, list) or not all(isinstance(x, str) for x in modality):
            errors.append(f"{source}:row {index}: modality must be a list[str]")
        messages = row.get("messages")
        if not isinstance(messages, list):
            errors.append(f"{source}:row {index}: messages must be a list")
        elif (
            not messages
            and not row.get("media_paths")
            and not row.get("media_locator")
            and not row.get("question")
        ):
            errors.append(f"{source}:row {index}: empty prompt and no media")
    return errors


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "datasets": dict(Counter(r.get("dataset") for r in rows)),
        "splits": dict(Counter(r.get("split") for r in rows)),
        "task_types": dict(Counter(r.get("task_type") for r in rows)),
        "modalities": dict(Counter("+".join(r.get("modality") or []) for r in rows)),
        "validation_status": dict(Counter(str(r.get("validation_status")) for r in rows)),
        "training_overlap": dict(Counter(str(r.get("training_overlap")) for r in rows)),
    }


class MediaResolver:
    """Resolve manifest media with bounded, per-file caches."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self._parquet: dict[str, pq.ParquetFile] = {}
        self._last_row_group: dict[str, tuple[int, list[dict[str, Any]]]] = {}
        self._row_group_offsets: dict[str, list[tuple[int, int]]] = {}
        self._name_index: dict[str, dict[str, tuple[int, int]]] = {}
        self._tar_members: dict[str, dict[str, bytes]] = {}
        self._tar_names: dict[str, set[str]] = {}

    def close(self) -> None:
        self._tar_members.clear()
        self._tar_names.clear()
        self._parquet.clear()
        self._last_row_group.clear()
        self._row_group_offsets.clear()
        self._name_index.clear()

    def __enter__(self) -> "MediaResolver":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- public ---------------------------------------------------------

    def resolve(self, sample: dict[str, Any], decode_image: bool = True) -> list[Any]:
        out: list[Any] = []
        for relative in sample.get("media_paths") or []:
            out.append(self.root / relative)
        locator = sample.get("media_locator")
        if locator:
            out.append(self._resolve_locator(sample, locator, decode_image))
        return out

    def check_reference(self, sample: dict[str, Any]) -> list[str]:
        """Check existence without decoding embedded bytes."""
        problems: list[str] = []
        for relative in sample.get("media_paths") or []:
            if not (self.root / relative).is_file():
                problems.append(f"missing media path {relative}")
        locator = sample.get("media_locator")
        if locator:
            try:
                if locator.startswith("file:"):
                    if not (self.root / locator[len("file:") :]).is_file():
                        problems.append(f"missing file locator {locator}")
                elif locator.startswith("parquet:"):
                    path = self._locator_path(locator)
                    if not path.is_file():
                        problems.append(f"missing parquet locator {locator}")
                    else:
                        self._parquet_row(locator)
                elif locator.startswith("tar:"):
                    _, member = self._split_locator(locator)
                    path = self._locator_path(locator)
                    if not path.is_file():
                        problems.append(f"missing tar locator {locator}")
                    else:
                        self._tar_bytes(path, member)
                else:
                    problems.append(f"unknown locator scheme {locator.split(':', 1)[0]}")
            except Exception as exc:
                problems.append(f"{type(exc).__name__}: {exc}")
        return problems

    # -- locators -------------------------------------------------------

    def _resolve_locator(self, sample: dict[str, Any], locator: str, decode_image: bool) -> Any:
        if locator.startswith("parquet:"):
            row = self._parquet_row(locator)
            media = row.get("image") or row.get("audio") or row.get("context") or row
            if isinstance(media, dict) and media.get("bytes") is not None:
                media = media["bytes"]
            if isinstance(media, (bytes, bytearray)):
                raw = bytes(media)
                if decode_image and "image" in (sample.get("modality") or []):
                    return Image.open(io.BytesIO(raw))
                return raw
            if isinstance(media, dict) and media.get("path"):
                return self.root / media["path"]
            return media
        if locator.startswith("tar:"):
            arch, member = self._split_locator(locator)
            return self._tar_bytes(arch, member)
        if locator.startswith("file:"):
            return self.root / locator[len("file:") :]
        raise ManifestError(f"unknown media_locator {locator!r}")

    @staticmethod
    def _split_locator(locator: str) -> tuple[str, str]:
        body = locator.split(":", 1)[1]
        if "#" not in body:
            raise ManifestError(f"locator missing '#': {locator!r}")
        return body.split("#", 1)

    def _locator_path(self, locator: str) -> Path:
        relative = self._split_locator(locator)[0]
        return self.root / relative

    def _parquet_row(self, locator: str) -> dict[str, Any]:
        relative, fragment = self._split_locator(locator)
        path = str(self.root / relative)
        if path not in self._parquet:
            self._parquet[path] = pq.ParquetFile(path)
        parquet = self._parquet[path]
        if fragment.startswith("row="):
            value = fragment[len("row=") :]
            if ":" in value:
                row_group, local = (int(x) for x in value.split(":", 1))
                return self._row_group(path, parquet, row_group)[local]
            index = int(value)
            offsets = self._row_group_offsets_for(path, parquet)
            starts = [start for start, _ in offsets]
            row_group = bisect.bisect_right(starts, index) - 1
            if row_group < 0 or row_group >= len(offsets):
                raise IndexError(f"row {index} out of range in {relative}")
            start, count = offsets[row_group]
            if index >= start + count:
                raise IndexError(f"row {index} out of range in {relative}")
            return self._row_group(path, parquet, row_group)[index - start]
        if fragment.startswith("name="):
            wanted = fragment[len("name=") :]
            index = self._name_index_for(path, parquet)
            if wanted not in index:
                raise KeyError(f"name {wanted!r} not found in {relative}")
            row_group, local = index[wanted]
            return self._row_group(path, parquet, row_group)[local]
        raise ManifestError(f"unsupported parquet fragment {fragment!r}")

    def _row_group_offsets_for(
        self, path: str, parquet: pq.ParquetFile
    ) -> list[tuple[int, int]]:
        if path not in self._row_group_offsets:
            offsets = []
            cursor = 0
            for row_group in range(parquet.metadata.num_row_groups):
                count = parquet.metadata.row_group(row_group).num_rows
                offsets.append((cursor, count))
                cursor += count
            self._row_group_offsets[path] = offsets
        return self._row_group_offsets[path]

    def _row_group(self, path: str, parquet: pq.ParquetFile, row_group: int) -> list[dict[str, Any]]:
        cached = self._last_row_group.get(path)
        if cached and cached[0] == row_group:
            return cached[1]
        table = parquet.read_row_group(row_group).to_pylist()
        self._last_row_group[path] = (row_group, table)
        return table

    def _name_index_for(self, path: str, parquet: pq.ParquetFile) -> dict[str, tuple[int, int]]:
        if path in self._name_index:
            return self._name_index[path]
        schema_names = set(parquet.schema_arrow.names)
        columns = [name for name in ID_COLUMNS if name in schema_names]
        index: dict[str, tuple[int, int]] = {}
        if columns:
            for row_group in range(parquet.metadata.num_row_groups):
                table = parquet.read_row_group(row_group, columns=columns).to_pylist()
                for local, row in enumerate(table):
                    for column in columns:
                        value = row.get(column)
                        if value is not None and str(value) not in index:
                            index[str(value)] = (row_group, local)
        self._name_index[path] = index
        return index

    def _tar_bytes(self, relative: str, member: str) -> bytes:
        """Serve a tar member from a one-pass decompressed cache.

        Random ``extractfile`` access on a gzip stream is O(archive size) per
        member and made a 200-row audio audit take tens of minutes.  The
        manifests only use two FLEURS archives here, so decompressing each
        archive once is both faster and bounded.  Originals are untouched.
        """
        path = str(self.root / relative)
        if path not in self._tar_members:
            members: dict[str, bytes] = {}
            with tarfile.open(path, "r:*") as handle:
                for entry in handle:
                    if entry.isfile():
                        fileobj = handle.extractfile(entry)
                        if fileobj is not None:
                            members[entry.name] = fileobj.read()
            self._tar_members[path] = members
            self._tar_names[path] = set(members)
        members = self._tar_members[path]
        target = member
        if member not in members:
            matches = [name for name in members if name == member or name.endswith("/" + member)]
            if len(matches) == 1:
                target = matches[0]
        if target not in members:
            raise KeyError(f"tar member {member!r} missing in {relative}")
        return members[target]
