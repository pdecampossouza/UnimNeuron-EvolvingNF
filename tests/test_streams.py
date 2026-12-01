"""Checks for the synthetic streams: complexity levels, recurring concepts and drift types."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.streams import (CONCEPTS, COMPLEXITY_LEVELS, DRIFT_TYPES, bayes_accuracy,
                         drift_stream, gaussian_clouds, recurring_stream)


class StreamTests(unittest.TestCase):
    def test_same_seed_same_stream(self):
        x1, y1 = gaussian_clouds(1000, 2.0, seed=7)
        x2, y2 = gaussian_clouds(1000, 2.0, seed=7)
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)

    def test_shape_and_labels(self):
        x, y = gaussian_clouds(500, 2.0, seed=0)
        self.assertEqual(x.shape, (500, 2))
        self.assertTrue(set(np.unique(y)) <= {0, 1})

    def test_balanced_classes(self):
        _, y = gaussian_clouds(20000, 2.0, seed=0)
        self.assertLess(abs(y.mean() - 0.5), 0.02)

    def test_distance_between_centres(self):
        for d in COMPLEXITY_LEVELS.values():
            x, y = gaussian_clouds(50000, d, seed=1)
            gap = np.linalg.norm(x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0))
            self.assertLess(abs(gap - d), 0.05)

    def test_levels_get_harder(self):
        acc = [bayes_accuracy(d) for d in COMPLEXITY_LEVELS.values()]
        self.assertEqual(acc, sorted(acc, reverse=True))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            gaussian_clouds(0, 2.0, seed=0)
        with self.assertRaises(ValueError):
            gaussian_clouds(10, -1.0, seed=0)


class RecurringStreamTests(unittest.TestCase):
    def test_phases_follow_the_scenario(self):
        x, y, phases = recurring_stream("ABABA", 1000, seed=0)
        self.assertEqual(len(x), 5000)
        self.assertEqual([p[0] for p in phases], list("ABABA"))
        self.assertEqual(phases[2], ("A", 2000, 3000))

    def test_each_phase_uses_its_concept(self):
        x, y, phases = recurring_stream("ABA", 2000, seed=1)
        for concept, start, end in phases:
            low, high = CONCEPTS[concept]["x1_range"]
            part = x[start:end]
            self.assertTrue(np.all((part[:, 0] >= low) & (part[:, 0] <= high)))
            labels = (part[:, 0] + part[:, 1] > CONCEPTS[concept]["threshold"]).astype(int)
            np.testing.assert_array_equal(labels, y[start:end])

    def test_features_in_unit_range(self):
        x, _, _ = recurring_stream("ABABA", 1000, seed=2)
        self.assertTrue(np.all((x >= 0) & (x <= 1)))

    def test_classes_roughly_balanced(self):
        _, y, phases = recurring_stream("AB", 20000, seed=3)
        for _, start, end in phases:
            self.assertLess(abs(y[start:end].mean() - 0.5), 0.03)

    def test_same_seed_same_stream(self):
        a = recurring_stream("ABA", 500, seed=9)
        b = recurring_stream("ABA", 500, seed=9)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            recurring_stream("ACA", 100, seed=0)
        with self.assertRaises(ValueError):
            recurring_stream("ABA", 0, seed=0)


class DriftStreamTests(unittest.TestCase):
    def labels_follow(self, concept, x, y):
        c = CONCEPTS[concept]
        low, high = c["x1_range"]
        inside = np.all((x[:, 0] >= low) & (x[:, 0] <= high))
        same = np.array_equal(y, (x[:, 0] + x[:, 1] > c["threshold"]).astype(int))
        return inside and same

    def test_before_and_after_the_transition(self):
        for kind in DRIFT_TYPES:
            with self.subTest(kind=kind):
                x, y = drift_stream(kind, 6000, 2000, 2000, seed=0)
                self.assertTrue(self.labels_follow("A", x[:2000], y[:2000]))
                self.assertTrue(self.labels_follow("B", x[4000:], y[4000:]))

    def test_abrupt_switches_at_position(self):
        x, y = drift_stream("abrupt", 4000, 1000, 0, seed=1)
        self.assertTrue(self.labels_follow("A", x[:1000], y[:1000]))
        self.assertTrue(self.labels_follow("B", x[1000:], y[1000:]))

    def test_gradual_mixes_whole_concepts(self):
        x, y = drift_stream("gradual", 6000, 2000, 2000, seed=2)
        mid = slice(2000, 4000)
        from_b = x[mid][:, 0] > 0.6           # only B can produce x1 > 0.6
        self.assertGreater(from_b.mean(), 0.1)
        self.assertLess(from_b.mean(), 0.6)

    def test_incremental_moves_the_boundary(self):
        x, y = drift_stream("incremental", 6000, 2000, 2000, seed=3)
        early, late = x[2000:2200, 0], x[3800:4000, 0]
        self.assertLess(early.mean(), late.mean())
        self.assertTrue(np.all((x >= 0) & (x <= 1)))


    def test_same_seed_same_stream_before_the_change(self):
        streams = [drift_stream(kind, 5000, 2000, 1000, seed=4) for kind in DRIFT_TYPES]
        for x, y in streams[1:]:
            np.testing.assert_array_equal(x[:2000], streams[0][0][:2000])
            np.testing.assert_array_equal(y[:2000], streams[0][1][:2000])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            drift_stream("sudden", 1000, 500, 100, seed=0)
        with self.assertRaises(ValueError):
            drift_stream("gradual", 1000, 900, 200, seed=0)


if __name__ == "__main__":
    unittest.main()