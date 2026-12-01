"""Read-only verification of a FINAL_INVENTORY archive.

No extraction and no execution. The verifier rejects absolute paths, `..`,
duplicate names, non-regular members, and mismatched inventory entries.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath


def verify_archive(path: str | Path) -> dict:
    path = Path(path)
    with tarfile.open(path, "r:*") as archive:
        members = archive.getmembers()
        by_name: dict[str, tarfile.TarInfo] = {}
        for member in members:
            pure = PurePosixPath(member.name)
            if (
                pure.is_absolute()
                or ".." in pure.parts
                or member.name in by_name
                or not member.isfile()
            ):
                raise ValueError(f"unsafe/duplicate/non-file member: {member.name}")
            by_name[member.name] = member

        inventory_member = by_name.get("FINAL_INVENTORY.json")
        if inventory_member is None or inventory_member.size > 16 * 2**20:
            raise ValueError("missing or oversized FINAL_INVENTORY.json")
        inventory = json.load(archive.extractfile(inventory_member))
        files = inventory.get("files")
        if not isinstance(files, dict):
            raise ValueError("inventory files must be an object")
        if set(by_name) - {"FINAL_INVENTORY.json"} != set(files):
            raise ValueError("inventory coverage mismatch")

        for name, meta in files.items():
            member = by_name[name]
            if member.size != meta.get("size"):
                raise ValueError(f"size mismatch: {name}")
            digest = hashlib.sha256()
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(f"unreadable member: {name}")
            with handle:
                for block in iter(lambda: handle.read(2**20), b""):
                    digest.update(block)
            if digest.hexdigest() != meta.get("sha256"):
                raise ValueError(f"hash mismatch: {name}")

    return {
        "scope": "ARCHIVE_BYTES_ONLY_NOT_MODEL_WEIGHT_VERIFICATION",
        "status": "PASS",
        "files_verified": len(files),
        "members": len(members),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "missing_expected_files": inventory.get("missing_expected_files"),
        "recorded_classification": inventory.get("classification"),
    }
