from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omnieval_v3.core.recorder import (  # noqa: E402
    JsonlRecorder,
    RecorderError,
    RunState,
    case_key,
    free_disk_gib,
)


class RecorderTests(unittest.TestCase):
    def test_case_key_stable_and_sensitive(self):
        a = case_key("s1", "BASE", "cfg", 42, 0)
        b = case_key("s1", "BASE", "cfg", 42, 0)
        c = case_key("s1", "FFT2516", "cfg", 42, 0)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        with self.assertRaises(RecorderError):
            case_key("", "BASE", "cfg", 42)

    def test_resume_skips_committed_and_ignores_partial_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            recorder = JsonlRecorder(path, fsync=False)
            key = case_key("s1", "BASE", "cfg", 42, 0)
            recorder.append({"case_key": key, "config_hash": "cfg", "status": "OK", "result": 1})
            recorder.append({"case_key": "k2", "config_hash": "cfg", "status": "FAILED"})
            with path.open("a", encoding="utf-8") as handle:
                handle.write('{"case_key": "truncated"')  # crash artefact
            completed = recorder.completed()
            self.assertIn(key, completed)
            self.assertNotIn("k2", completed)
            cases = [
                {"sample_id": "s1"},
                {"sample_id": "s2"},
            ]
            pending = list(
                recorder.pending(
                    cases,
                    lambda case: case_key(case["sample_id"], "BASE", "cfg", 42, 0),
                    "cfg",
                )
            )
            self.assertEqual([case["sample_id"] for case in pending], ["s2"])

    def test_config_hash_mismatch_reruns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            recorder = JsonlRecorder(path, fsync=False)
            key = case_key("s1", "BASE", "old", 42, 0)
            recorder.append({"case_key": key, "config_hash": "old", "status": "OK"})
            pending = list(
                recorder.pending(
                    [{"sample_id": "s1"}],
                    lambda case: case_key(case["sample_id"], "BASE", "new", 42, 0),
                    "new",
                )
            )
            self.assertEqual(len(pending), 1)

    def test_run_state_atomic_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = RunState(Path(tmp) / "run_state.json")
            self.assertEqual(state.read(), {})
            state.write({"status": "RUNNING", "completed": 3})
            self.assertEqual(state.read(), {"completed": 3, "status": "RUNNING"})
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_free_disk_positive(self):
        self.assertGreater(free_disk_gib("/"), 0)


if __name__ == "__main__":
    unittest.main()
