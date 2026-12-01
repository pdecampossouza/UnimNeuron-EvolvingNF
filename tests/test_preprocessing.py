import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing import causal_minmax


class CausalMinMaxTests(unittest.TestCase):
    def test_values_stay_in_unit_interval(self):
        x = np.random.default_rng(0).normal(size=(500, 3)) * 50
        scaled = causal_minmax(x)
        self.assertTrue(np.all((scaled >= 0) & (scaled <= 1)))

    def test_future_rows_do_not_change_the_past(self):
        x = np.random.default_rng(1).uniform(size=(200, 2))
        changed = x.copy()
        changed[100:] *= 1000
        np.testing.assert_array_equal(causal_minmax(x)[:100], causal_minmax(changed)[:100])

    def test_known_values(self):
        x = np.array([[2.0, 5.0], [4.0, 5.0], [0.0, 5.0], [3.0, 5.0]])
        expected = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.75, 0.0]])
        np.testing.assert_allclose(causal_minmax(x), expected)


if __name__ == "__main__":
    unittest.main()
