"""Atomic JSONL result recording and resumable run state."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator


class RecorderError(RuntimeError):
    pass


def case_key(
    sample_id: str,
    model_id: str,
    config_hash: str,
    seed: int,
    repetition: int = 0,
) -> str:
    """Stable key for one (sample, model, config, seed, repetition) unit."""
    if not sample_id or not model_id or not config_hash:
        raise RecorderError("sample_id, model_id and config_hash are required")
    if not isinstance(seed, int) or not isinstance(repetition, int):
        raise RecorderError("seed and repetition must be integers")
    raw = f"{sample_id}|{model_id}|{config_hash}|{seed}|{repetition}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class JsonlRecorder:
    """Append-only JSONL writer with a flush/fsync boundary per record.

    A partially-written trailing line is expected after a hard crash.  Readers
    ignore malformed trailing lines rather than silently accepting them as a
    completed case.
    """

    def __init__(self, path: str | Path, fsync: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            if self.fsync:
                os.fsync(handle.fileno())

    def records(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A truncated final line is a crash artefact, not a result.
                    continue

    def completed(self) -> dict[str, dict[str, Any]]:
        """Map ``case_key`` -> last successfully committed record."""
        done: dict[str, dict[str, Any]] = {}
        for record in self.records():
            key = record.get("case_key")
            if key and record.get("status") not in {"FAILED", "ABORTED", "CRASHED"}:
                done[key] = record
        return done

    def is_completed(self, key: str, config_hash: str) -> bool:
        record = self.completed().get(key)
        return bool(record and record.get("config_hash") == config_hash)

    def pending(
        self,
        cases: Iterable[dict[str, Any]],
        key_fn,
        config_hash: str,
    ) -> Iterator[dict[str, Any]]:
        """Yield cases not already committed under the same config hash.

        A row from an older config hash is intentionally re-run; old results are
        retained in the file and the new record supersedes them by timestamp.
        """
        done = self.completed()
        for case in cases:
            key = key_fn(case)
            record = done.get(key)
            if record is not None and record.get("config_hash") == config_hash:
                continue
            yield case


class RunState:
    """Atomic ``run_state.json`` writer (temp file + ``os.replace``)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def write(self, state: dict[str, Any]) -> None:
        payload = json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=self.path.name + ".", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise


def file_sha256(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def free_disk_gib(path: str | Path) -> float:
    usage = os.statvfs(str(path))
    return usage.f_bavail * usage.f_frsize / (1024 ** 3)
