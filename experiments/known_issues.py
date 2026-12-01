"""Reproduce three issues found in the original UnimNeuron code (supplementary material).

1. Rule merging never happens with the default settings: the merge check always
   looks at a rule that was just created (support 1), but it needs support >= 10.
2. ConceptDrift_Agrawal in exp_sota_comparison.py has no drift: both sides use
   Agrawal classification function 0, so the labels follow the same rule.
3. Some parameters passed by exp_sota_comparison.py are not used by the models:
   they are absorbed by **kwargs without any warning.

Nothing in the original files is changed. Run from the repository root:
    python experiments/known_issues.py
Results: results/9_known_issues/summary.json
"""

import inspect
import json
import sys
from pathlib import Path

import numpy as np
from river.datasets import synth

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.preprocessing import causal_minmax

OUT = ROOT / "results" / "9_known_issues"
SAMPLES = 5000


class MergeProbe(EvolvingNeuroFuzzyUnimSafe):
    """The original model, plus a record of what the merge check sees each time."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checks, self.merges, self.last_rule_support = 0, 0, []

    def _maybe_merge_last_rule(self):
        if self.n_rules_ > self.min_rules_for_merge:
            self.checks += 1
            self.last_rule_support.append(self.rules[-1].support)
        before = self.n_rules_
        super()._maybe_merge_last_rule()
        self.merges += before - self.n_rules_


def sine_stream(size):
    rows, labels = zip(*synth.Sine(seed=42).take(size))
    x = np.array([[row[key] for key in row] for row in rows], dtype=float)
    codes = {label: i for i, label in enumerate(dict.fromkeys(labels))}
    return causal_minmax(x), np.array([codes[label] for label in labels])


def merge_issue():
    x, y = sine_stream(SAMPLES)
    report = {}
    # With the limit of 5 the check is never reached (it needs more than 5 rules).
    # Without a limit it is reached, but only merges once the support guard is removed.
    runs = (("limit 5, defaults", 5, {}), ("no limit, defaults", None, {}),
            ("no limit, min_support_for_merge=1", None, {"min_support_for_merge": 1}))
    for name, limit, extra in runs:
        model = MergeProbe(2, 2, max_rules=limit, tau_merge=0.62, **extra)
        for i in range(len(y)):
            model.partial_fit(x[i:i + 1], y[i:i + 1])
        report[name] = dict(merge_checks=model.checks, merges=model.merges,
                            final_rules=model.n_rules_,
                            support_of_checked_rule=sorted(set(model.last_rule_support)))
    report["min_support_for_merge_default"] = inspect.signature(
        EvolvingNeuroFuzzyUnimSafe).parameters["min_support_for_merge"].default
    return report


def agrawal_issue(size=20000):
    # Same definition as SYNTH_DATASETS["ConceptDrift_Agrawal"] in exp_sota_comparison.py.
    stream = synth.ConceptDriftStream(stream=synth.Agrawal(seed=1), drift_stream=synth.Agrawal(seed=2),
                                      seed=42, position=2500, width=1000)
    rows, labels = zip(*stream.take(size))
    function_0 = np.array([int(r["age"] < 40 or r["age"] >= 60) for r in rows])
    labels = np.array(labels)
    after = slice(3000, size)
    return dict(
        classification_function_before=stream.stream.classification_function,
        classification_function_after=stream.drift_stream.classification_function,
        labels_matching_function_0=float(np.mean(labels == function_0)),
        labels_matching_function_0_after_drift=float(np.mean(labels[after] == function_0[after])),
    )


def ignored_parameters():
    # Parameters passed in exp_sota_comparison.py (Safe: lines ~1215-1223, PA: ~1227-1236).
    passed = {
        "EvolvingNeuroFuzzyUnimSafe": (EvolvingNeuroFuzzyUnimSafe,
                                       ["max_rules", "safe_threshold", "min_firing_for_update",
                                        "tau_merge", "drift_sensitivity"]),
        "EvolvingNeuroFuzzyUnimPA": (EvolvingNeuroFuzzyUnimPA,
                                     ["max_rules", "C", "use_PA_I", "margin_threshold",
                                      "decay_rate", "tau_merge"]),
    }
    report = {}
    for name, (cls, names) in passed.items():
        accepted = set(inspect.signature(cls).parameters) - {"kwargs"}
        report[name] = sorted(n for n in names if n not in accepted)
    # Changing an ignored parameter does not change a single prediction.
    x, y = sine_stream(2000)
    predictions = []
    for value in (0.0, 0.07, 100.0):
        model = EvolvingNeuroFuzzyUnimSafe(2, 2, max_rules=5, tau_merge=0.62, safe_threshold=value)
        pred = []
        for i in range(len(y)):
            pred.append(int(model.predict(x[i:i + 1])[0]) if i else 0)
            model.partial_fit(x[i:i + 1], y[i:i + 1])
        predictions.append(pred)
    report["same_predictions_for_safe_threshold_0_0.07_100"] = all(p == predictions[0] for p in predictions)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(merge=merge_issue(), agrawal=agrawal_issue(), ignored_parameters=ignored_parameters())
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
