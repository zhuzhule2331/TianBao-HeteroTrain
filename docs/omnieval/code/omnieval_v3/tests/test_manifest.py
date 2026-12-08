from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omnieval_v3.core.manifest import (  # noqa: E402
    ManifestError,
    MediaResolver,
    read_jsonl,
    summary,
    validate_manifest,
)


def png_bytes(color: str = "red") -> bytes:
    image = Image.new("RGB", (8, 8), color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class ManifestValidationTests(unittest.TestCase):
    def test_valid_row(self):
        rows = [
            {
                "sample_id": "s1",
                "dataset": "D",
                "split": "test",
                "task_type": "t",
                "modality": ["text"],
                "messages": [{"role": "user", "content": "hi"}],
            }
        ]
        self.assertEqual(validate_manifest(rows), [])
        self.assertEqual(summary(rows)["rows"], 1)

    def test_missing_and_duplicate(self):
        rows = [
            {"sample_id": "s1", "dataset": "D", "split": "test", "task_type": "t", "messages": []},
            {
                "sample_id": "s1",
                "dataset": "D",
                "split": "test",
                "task_type": "t",
                "modality": ["text"],
                "messages": [],
            },
        ]
        errors = validate_manifest(rows)
        self.assertTrue(any("missing modality" in error for error in errors))
        self.assertTrue(any("duplicate sample_id" in error for error in errors))

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text("{not json}\n", encoding="utf-8")
            with self.assertRaises(ManifestError):
                read_jsonl(path)


class MediaResolverTests(unittest.TestCase):
    def test_file_locator_and_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("hello", encoding="utf-8")
            sample = {"modality": ["text"], "media_paths": ["a.txt"], "media_locator": "file:a.txt"}
            with MediaResolver(root) as resolver:
                items = resolver.resolve(sample)
                self.assertEqual(items[0], root / "a.txt")
                self.assertEqual(items[1], root / "a.txt")
            missing = {"modality": ["text"], "media_paths": ["missing.txt"]}
            with MediaResolver(root) as resolver:
                self.assertTrue(resolver.check_reference(missing))

    def test_parquet_row_and_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = pa.table(
                {
                    "name": ["alpha", "beta"],
                    "image": [png_bytes("red"), png_bytes("blue")],
                }
            )
            pq.write_table(table, root / "images.parquet")
            row_sample = {
                "modality": ["image"],
                "media_locator": "parquet:images.parquet#row=0",
            }
            name_sample = {
                "modality": ["image"],
                "media_locator": "parquet:images.parquet#name=beta",
            }
            with MediaResolver(root) as resolver:
                image = resolver.resolve(row_sample)[0]
                self.assertEqual(image.size, (8, 8))
                named = resolver.resolve(name_sample)[0]
                self.assertEqual(named.size, (8, 8))
                self.assertEqual(resolver.check_reference(row_sample), [])


if __name__ == "__main__":
    unittest.main()
