"""Regression checks for the three budget policies."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.eviction import POLICIES, RetentionSafe


class EvictionTests(unittest.TestCase):
    def test_budget_selects_expected_victim(self):
        for policy, expected_ids in (("support", [1, 2]), ("fifo", [2, 3]), ("lru", [1, 3])):
            with self.subTest(policy=policy):
                rows = []
                model = RetentionSafe(1, 2, max_rules=2, policy=policy, on_event=rows.append)
                model._create_rule(np.array([0.0]), 0, 0.1)
                model._create_rule(np.array([1.0]), 1, 0.1)
                for rule in model.rules:
                    rule.support = 3
                model.predict(np.array([[0.0]]))
                model._create_rule(np.array([0.5]), 1, 0.1)
                self.assertEqual([model._ids[id(rule)] for rule in model.rules], expected_ids)
                evicted = [row["rule_id"] for row in rows if row["event"] == "evict"]
                self.assertEqual(evicted, [({1, 2, 3} - set(expected_ids)).pop()])

    def test_lru_without_use_evicts_oldest_resident(self):
        model = RetentionSafe(1, 2, max_rules=2, policy="lru")
        for value in (0.0, 0.5, 1.0):
            model._create_rule(np.array([value]), 0, 0.1)
        self.assertEqual([model._ids[id(rule)] for rule in model.rules], [2, 3])

    def test_uncapped_matches_original(self):
        for policy in POLICIES:
            with self.subTest(policy=policy):
                rng = np.random.default_rng(42)
                models = (RetentionSafe(2, 2, policy=policy), EvolvingNeuroFuzzyUnimSafe(2, 2))
                for row in rng.random((100, 2)):
                    sample = row[None, :]
                    label = np.array([int(row[0] > row[1])])
                    np.testing.assert_array_equal(*(model.predict(sample) for model in models))
                    for model in models:
                        model.partial_fit(sample, label)
                    self.assertEqual(models[0].n_rules_, models[1].n_rules_)

    def test_support_policy_matches_original_with_budget(self):
        rng = np.random.default_rng(7)
        models = (RetentionSafe(2, 2, max_rules=5, policy="support"),
                  EvolvingNeuroFuzzyUnimSafe(2, 2, max_rules=5))
        for row in rng.random((500, 2)):
            sample = row[None, :]
            label = np.array([int(row[0] > row[1])])
            np.testing.assert_array_equal(*(model.predict(sample) for model in models))
            for model in models:
                model.partial_fit(sample, label)
            self.assertEqual(models[0].n_rules_, models[1].n_rules_)

    def test_zero_budget_retains_no_rule(self):
        for policy in POLICIES:
            with self.subTest(policy=policy):
                model = RetentionSafe(1, 2, max_rules=0, policy=policy)
                model.partial_fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
                self.assertEqual(model.n_rules_, 0)


if __name__ == "__main__":
    unittest.main()