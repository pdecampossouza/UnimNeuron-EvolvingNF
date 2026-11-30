"""Checks for the point-7 experimental comparison and its saved evidence."""

import csv
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from rule_budget import LIMITS, macro_f1, rolling_f1, run_budget


class RuleBudgetTests(unittest.TestCase):
    def test_window_metric_matches_direct_confusion_counts(self):
        actual = np.array([0, 1, 1, 0, 0, 1, 0])
        predicted = np.array([0, 0, 1, 1, 0, 1, 1])
        curve = rolling_f1(actual, predicted, window=3)
        for i, value in enumerate(curve):
            a = max(0, i - 2)
            self.assertAlmostEqual(value, macro_f1(actual[a:i + 1], predicted[a:i + 1]))
        self.assertEqual(macro_f1(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])), 0.5)

    def test_all_budgets_are_paired_faithful_and_replayable(self):
        with tempfile.TemporaryDirectory() as directory:
            reports = []
            for limit in LIMITS:
                out = Path(directory) / str(limit)
                report, _ = run_budget("ABA", 0, limit, 35, out, check_reference=True)
                compact, _ = run_budget("ABA", 0, limit, 35, None, check_reference=True)
                for key in ("global_macro_f1", "final_rules", "data_sha256", "events"):
                    self.assertEqual(compact[key], report[key])
                reports.append(report)
                with gzip.open(out / "samples.csv.gz", "rt", encoding="utf-8") as file:
                    samples = list(csv.DictReader(file))
                with (out / "events.csv").open(encoding="utf-8") as file:
                    events = list(csv.DictReader(file))
                active = set()
                by_sample = {}
                for event in events:
                    by_sample.setdefault(int(event["sample"]), []).append(event)
                for sample in samples:
                    for event in by_sample.get(int(sample["sample"]), []):
                        rid = int(event["rule_id"])
                        if event["event"] == "create":
                            active.add(rid)
                        elif event["event"] in ("evict", "absorbed"):
                            active.remove(rid)
                    count = int(sample["rules_after_update"])
                    self.assertEqual(len(active), count)
                    if limit is not None:
                        self.assertLessEqual(count, limit)
                y = np.array([int(r["actual"]) for r in samples])
                p = np.array([int(r["prediction"]) for r in samples])
                self.assertEqual(report["global_macro_f1"], macro_f1(y, p))
            self.assertEqual(len({r["data_sha256"] for r in reports}), 1)
            self.assertEqual(len(reports), 4)
            self.assertEqual(len(list(Path(directory).iterdir())), 4)


if __name__ == "__main__":
    unittest.main()
