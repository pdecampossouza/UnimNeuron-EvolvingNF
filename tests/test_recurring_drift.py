"""Checks for the point 6 recurrence protocol and its reset comparison."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from recurring_drift import phase_details, recovery_delay, run_case
from src.streams import recurring_stream


class RecurringDriftTests(unittest.TestCase):
    def test_common_prefix_is_exactly_paired(self):
        short = recurring_stream("ABA", 400, seed=7)
        long = recurring_stream("ABABA", 400, seed=7)
        np.testing.assert_array_equal(short[0], long[0][:1200])
        np.testing.assert_array_equal(short[1], long[1][:1200])
        details = phase_details("ABABA", 400)
        self.assertEqual([p["name"] for p in details], ["A1", "B1", "A2", "B2", "A3"])
        self.assertEqual([p["returning"] for p in details], [False, False, True, True, True])

    def test_recovery_needs_two_consecutive_windows(self):
        actual = np.array([0, 1] * 6)
        predicted = actual.copy()
        self.assertEqual(recovery_delay(actual, predicted, 1.0, window=2), 4)
        predicted[2:4] = 1 - predicted[2:4]
        self.assertEqual(recovery_delay(actual, predicted, 1.0, window=2), 8)
        self.assertIsNone(recovery_delay(actual[:2], actual[:2], 1.0, window=2))

    def test_instrumented_run_matches_original_and_reports_return(self):
        report, windows = run_case("ABA", seed=2, limit=5, phase_size=500,
                                   check_instrumentation=True)
        self.assertTrue(report["instrumentation_checked"])
        self.assertEqual(report["samples"], 1500)
        self.assertEqual(len(windows), 6)
        self.assertTrue(report["phases"][2]["returning"])
        analysis = report["phases"][2]["return_analysis"]
        self.assertEqual(analysis["reference_phase"], "A1")
        self.assertEqual(analysis["first_occurrence_cohort"]["surviving_at_start"], 5)
        self.assertTrue(0 <= analysis["continuing_early_f1"] <= 1)
        self.assertTrue(0 <= analysis["fresh_early_f1"] <= 1)


if __name__ == "__main__":
    unittest.main()
