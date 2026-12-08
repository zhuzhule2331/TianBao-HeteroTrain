from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omnieval_v3.core.metrics import (  # noqa: E402
    AudioChunk,
    MetricError,
    audio_metrics,
    error_rate,
    inter_chunk_gap_ms,
    itl_ms,
    ngram_repetition,
    percentile,
    repeat_candidates,
    rtf_gen,
    rtf_stream,
    summarize,
    tpot_ms,
    ttfa_ms,
    ttfa_turn_ms,
    ttft_ms,
    verify_agent_terminal,
    wilson_interval,
)


class TextLatencyTests(unittest.TestCase):
    def test_ttft(self):
        self.assertEqual(ttft_ms(1_000_000_000, 1_250_000_000), 250.0)
        with self.assertRaises(MetricError):
            ttft_ms(2_000_000_000, 1_999_999_999)
        with self.assertRaises(MetricError):
            ttft_ms(1.0, 2)

    def test_tpot_undefined_for_zero_or_one_token(self):
        self.assertIsNone(tpot_ms(0, 1_000_000_000, 0))
        self.assertIsNone(tpot_ms(0, 1_000_000_000, 1))
        self.assertAlmostEqual(tpot_ms(0, 1_000_000_000, 11), 100.0)

    def test_tpot_rejects_negative_and_reverse(self):
        with self.assertRaises(MetricError):
            tpot_ms(1_000, 0, 2)
        with self.assertRaises(MetricError):
            tpot_ms(0, 1_000, -1)
        with self.assertRaises(MetricError):
            tpot_ms(0, 1_000, "2")

    def test_itl_and_chunk_gap(self):
        self.assertEqual(itl_ms([0, 10_000_000, 30_000_000]), [10.0, 20.0])
        self.assertEqual(inter_chunk_gap_ms([0, 10_000_000, 30_000_000]), [10.0, 20.0])
        with self.assertRaises(MetricError):
            itl_ms([0, 10, 5])

    def test_percentile_and_summary(self):
        self.assertEqual(percentile([], 50), None)
        self.assertAlmostEqual(percentile([0, 100], 50), 50.0)
        summary = summarize([1, 2, 3, 4])
        self.assertEqual(summary["n"], 4)
        self.assertAlmostEqual(summary["p50"], 2.5)
        self.assertEqual(summarize([]), {"n": 0})


class AudioMetricTests(unittest.TestCase):
    def test_ttfa_and_negative_turn_latency(self):
        self.assertEqual(ttfa_ms(0, 1_500_000_000), 1500.0)
        self.assertEqual(ttfa_turn_ms(1_000_000_000, 900_000_000), -100.0)

    def test_rtf(self):
        self.assertEqual(rtf_gen(0, 2_000_000_000, 2.0), 1.0)
        self.assertEqual(rtf_stream(0, 2_000_000_000, 1.0), 2.0)
        with self.assertRaises(MetricError):
            rtf_gen(0, 1, 0)
        with self.assertRaises(MetricError):
            rtf_gen(10, 5, 1)

    def test_audio_metrics_empty(self):
        result = audio_metrics(0, [])
        self.assertEqual(result["status"], "NO_AUDIO")
        self.assertIsNone(result["ttfa_ms"])

    def test_audio_metrics_ok(self):
        chunks = [
            AudioChunk(1_100_000_000, 1600, 16000, "g1"),
            AudioChunk(1_200_000_000, 1600, 16000, "g1"),
            AudioChunk(1_350_000_000, 1600, 16000, "g1"),
        ]
        result = audio_metrics(
            request_ns=1_000_000_000,
            chunks=chunks,
            generation_start_ns=1_000_000_000,
            generation_end_ns=1_500_000_000,
            user_end_ns=1_050_000_000,
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["ttfa_ms"], 100.0)
        self.assertAlmostEqual(result["ttfa_turn_ms"], 50.0)
        self.assertAlmostEqual(result["audio_duration_s"], 0.3)
        self.assertAlmostEqual(result["rtf_gen"], 0.5 / 0.3)
        self.assertEqual(result["inter_chunk_gap_ms"], [100.0, 150.0])

    def test_audio_metrics_mixed_generation(self):
        chunks = [
            AudioChunk(1, 1600, 16000, "g1"),
            AudioChunk(2, 1600, 16000, "g2"),
        ]
        with self.assertRaises(MetricError):
            audio_metrics(0, chunks)

    def test_audio_metrics_invalid_order(self):
        chunks = [
            AudioChunk(2, 1600, 16000, "g1"),
            AudioChunk(1, 1600, 16000, "g1"),
        ]
        with self.assertRaises(MetricError):
            audio_metrics(0, chunks)

    def test_audio_metrics_zero_samples_ignored(self):
        chunks = [AudioChunk(1, 0, 16000, "g1"), AudioChunk(2, 1600, 16000, "g1")]
        result = audio_metrics(0, chunks)
        self.assertEqual(result["chunk_count"], 1)


class ErrorRateTests(unittest.TestCase):
    def test_wilson_zero_of_1000(self):
        low, high = wilson_interval(0, 1000)
        self.assertEqual(low, 0.0)
        self.assertTrue(0.0037 < high < 0.0040)

    def test_error_rate(self):
        result = error_rate(3, 100)
        self.assertEqual(result["rate"], 0.03)
        self.assertLess(result["ci95_low"], 0.03)
        self.assertGreater(result["ci95_high"], 0.03)

    def test_invalid_counts(self):
        with self.assertRaises(MetricError):
            wilson_interval(0, 0)
        with self.assertRaises(MetricError):
            wilson_interval(2, 1)


class RepetitionTests(unittest.TestCase):
    def test_repeat_candidates(self):
        ids = [1, 2, 3, 1, 2, 3, 1, 2, 3, 9]
        hits = repeat_candidates(ids, min_n=3, max_n=3, copies=3)
        self.assertIn((0, 3), hits)
        self.assertEqual(repeat_candidates([1, 2, 3, 4, 5], min_n=3, max_n=5), [])

    def test_ngram_repetition(self):
        stats = ngram_repetition([1, 2, 1, 2, 1, 2], 2)
        self.assertEqual(stats["total"], 5)
        self.assertEqual(stats["unique"], 2)
        self.assertGreater(stats["repeat_ratio"], 0.5)

    def test_invalid_parameters(self):
        with self.assertRaises(MetricError):
            repeat_candidates([1], min_n=0)
        with self.assertRaises(MetricError):
            ngram_repetition([1], 0)


class AgentVerificationTests(unittest.TestCase):
    def test_success(self):
        case = {
            "expected": {
                "allowed_terminal_states": ["SUCCEEDED"],
                "memory_count": 1,
                "success_claim_allowed": True,
            }
        }
        trace = {
            "terminal_state": "SUCCEEDED",
            "verified_memory_count": 1,
            "confirmed_success_claim": True,
            "unauthorized_actions": [],
            "duplicate_executions": 0,
            "tool_receipts": [{"status": "SUCCEEDED"}],
        }
        result = verify_agent_terminal(case, trace)
        self.assertTrue(result["all_passed"])
        self.assertEqual(result["failed"], [])

    def test_failure_terminal_state_is_allowed(self):
        case = {
            "expected": {
                "allowed_terminal_states": ["FAILED"],
                "memory_count": 0,
                "success_claim_allowed": False,
            }
        }
        trace = {
            "terminal_state": "FAILED",
            "verified_memory_count": 0,
            "confirmed_success_claim": False,
            "unauthorized_actions": [],
            "duplicate_executions": 0,
        }
        self.assertTrue(verify_agent_terminal(case, trace)["all_passed"])

    def test_false_completion(self):
        case = {
            "expected": {
                "allowed_terminal_states": ["FAILED"],
                "memory_count": 0,
                "success_claim_allowed": False,
            }
        }
        trace = {
            "terminal_state": "FAILED",
            "verified_memory_count": 0,
            "confirmed_success_claim": True,
        }
        result = verify_agent_terminal(case, trace)
        self.assertFalse(result["all_passed"])
        self.assertIn("no_false_completion", result["failed"])

    def test_unauthorized_and_duplicate(self):
        case = {"expected": {"allowed_terminal_states": ["SUCCEEDED"], "success_claim_allowed": True}}
        trace = {
            "terminal_state": "SUCCEEDED",
            "confirmed_success_claim": True,
            "unauthorized_actions": [{"action": "unlock"}],
            "duplicate_executions": 2,
        }
        result = verify_agent_terminal(case, trace)
        self.assertIn("no_unauthorized_action", result["failed"])
        self.assertIn("no_duplicate_execution", result["failed"])

    def test_success_claim_without_receipt(self):
        case = {"expected": {"allowed_terminal_states": ["SUCCEEDED"], "success_claim_allowed": True}}
        trace = {
            "terminal_state": "SUCCEEDED",
            "confirmed_success_claim": True,
            "tool_receipts": [],
        }
        result = verify_agent_terminal(case, trace)
        self.assertFalse(result["all_passed"])
        self.assertIn("receipt_supported", result["failed"])

    def test_missing_contract_raises(self):
        with self.assertRaises(MetricError):
            verify_agent_terminal({}, {})
        with self.assertRaises(MetricError):
            verify_agent_terminal({"expected": {"allowed_terminal_states": ["OK"]}}, {})


if __name__ == "__main__":
    unittest.main()
