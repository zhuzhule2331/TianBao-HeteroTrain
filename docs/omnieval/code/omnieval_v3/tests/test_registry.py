from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omnieval_v3.core.registry import RegistryError, load_yaml, validate_model  # noqa: E402


class RegistryTests(unittest.TestCase):
    def test_merged_model_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )
            (root / "model-00001-of-00001.safetensors").write_bytes(b"weights")
            result = validate_model({"id": "M", "path": str(root), "kind": "merged_full_weights"})
            self.assertTrue(result["ok"], result["errors"])
            self.assertTrue(result["checks"]["complete"])

    def test_merged_model_missing_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )
            result = validate_model({"id": "M", "path": str(root), "kind": "merged_full_weights"})
            self.assertFalse(result["ok"])
            self.assertIn("model-00001-of-00001.safetensors", result["checks"]["missing_shards"])

    def test_incomplete_export_is_expected_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )
            result = validate_model(
                {"id": "M", "path": str(root), "kind": "incomplete_export_no_weights"}
            )
            self.assertTrue(result["ok"], result["errors"])
            self.assertFalse(result["checks"]["complete"])

    def test_missing_yaml(self):
        with self.assertRaises(RegistryError):
            load_yaml("/definitely/missing.yaml")


if __name__ == "__main__":
    unittest.main()
