import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tianbao_heterotrain import (  # noqa: E402
    budget,
    coverage,
    load_claims,
    load_metrics,
    summarize_claims,
    validate_manifest,
    verify_archive,
)
from tianbao_heterotrain.events import parse_records  # noqa: E402


class TestCapacity(unittest.TestCase):
    def test_expected_static_values(self):
        x = budget()
        self.assertAlmostEqual(x["kv_cache_global_gib"], 5.625)
        self.assertAlmostEqual(x["checkpoint_without_grad_gib"], 76.26782357692719, places=5)
        self.assertAlmostEqual(x["cpu_with_grad_gib"], 68.520, places=3)
        self.assertAlmostEqual(x["gpu_per_rank_with_grad_gib"], 11.501, places=3)
        self.assertEqual(x["scope"], "THEORETICAL_STATIC_ONLY_NOT_PHYSICAL_RESIDENCY")

    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            budget(parameters=100, world_size=2, resident_params_per_rank=60)


class TestClaims(unittest.TestCase):
    def test_claims_are_unique_and_graded(self):
        data = load_claims()
        summary = summarize_claims(data)
        self.assertEqual(summary["total"], 20)
        self.assertEqual(summary["archive_sha256"], "0e69ab20d92ba1e69f1526fe13ce3b7f04bc23ae521db369421e878773fd0e84")
        self.assertIn("A", summary["by_grade"])
        self.assertIn("N", summary["by_grade"])

    def test_metrics_keep_scope(self):
        m = load_metrics()
        self.assertEqual(m["training_32k"]["scope"], "synthetic single update")
        self.assertEqual(m["inference_40k"]["scope"], "synthetic split-layer capacity")
        self.assertFalse(m["production_promoted"])


class TestEvents(unittest.TestCase):
    def test_interleaved_json(self):
        events, rejected = parse_records(
            '{"event":"x","rank":0}{"event":"x","rank":1}\nnoise\n{broken'
        )
        self.assertEqual((len(events), rejected), (2, 1))

    def test_coverage_is_not_pass(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "events.log"
            p.write_text('{"event":"step","rank":0,"step":1}\n', encoding="utf-8")
            result = coverage(p)
            self.assertEqual(result["events"], 1)
            self.assertEqual(result["scope"], "EVENT_COVERAGE_ONLY_NOT_TRAINING_PASS")


class TestArchive(unittest.TestCase):
    def _make(self, path: Path, payload: bytes) -> None:
        inventory = {
            "classification": "TERMINAL_RECORDED",
            "missing_expected_files": [],
            "files": {"data.json": {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}},
        }
        with tarfile.open(path, "w:gz") as tar:
            for name, data in (
                ("data.json", payload),
                ("FINAL_INVENTORY.json", json.dumps(inventory).encode()),
            ):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

    def test_verify_archive(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "evidence.tar.gz"
            self._make(p, b"abc")
            result = verify_archive(p)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["files_verified"], 1)
            self.assertEqual(result["recorded_classification"], "TERMINAL_RECORDED")

    def test_bad_hash_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.tar.gz"
            inventory = {"files": {"data.json": {"size": 3, "sha256": "0" * 64}}}
            with tarfile.open(p, "w:gz") as tar:
                for name, data in (("data.json", b"abc"), ("FINAL_INVENTORY.json", json.dumps(inventory).encode())):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            with self.assertRaises(ValueError):
                verify_archive(p)


class TestManifest(unittest.TestCase):
    def test_manifest_shape(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "manifest.json"
            p.write_text(json.dumps({
                "format": "TT_RAW_V1",
                "complete": True,
                "step": 2516,
                "world": 2,
                "files": [
                    {"rank": 0, "size": 40945976320, "sha256": "a" * 64, "metadata_sha256": "b" * 64},
                    {"rank": 1, "size": 40945976320, "sha256": "c" * 64, "metadata_sha256": "d" * 64},
                ],
            }), encoding="utf-8")
            result = validate_manifest(p)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["step"], 2516)


if __name__ == "__main__":
    unittest.main()
