"""Point 6: does UnimNeuron-Safe reuse rules when a concept returns?

Abrupt A/B phases use the existing causal synthetic generator in src/streams.py.
AAA and ABB are controls; ABA and ABABA are the recurring scenarios. For each
return, a fresh Safe model receives the *same* phase as a reset reference.
All predictions are made before training on their observation.

Run ``python experiments/recurring_drift.py --quick`` for a smoke check or
``python experiments/recurring_drift.py`` for five paired seeds. Outputs go to
results/6_recurring_drift/ (quick outputs to its quick/ subdirectory).
"""

import argparse
import csv
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.instrumented import InstrumentedSafe
from src.memory_metrics import (PhaseActivationAccumulator, RuleMemory,
                                compare_snapshots, memory_summary)
from src.streams import CONCEPTS, recurring_stream

OUT = ROOT / "results" / "6_recurring_drift"
SCENARIOS = ("AAA", "ABB", "ABA", "ABABA")
LIMITS = {"five": 5, "none": None}
SEEDS = (0, 1, 2, 3, 4)
PHASE_SIZE = 3000
WINDOW = 250
EARLY = 500
TARGET_FRACTION = 0.90
PARAMETERS = dict(safe_threshold=0.07, min_firing_for_update=0.05,
                  tau_merge=0.62, drift_sensitivity=0.35)


def macro_f1(actual, predicted):
    """Binary macro-F1; a class with no true or predicted members scores zero."""
    scores = []
    for label in (0, 1):
        true = actual == label
        predicted_label = predicted == label
        denominator = int(true.sum() + predicted_label.sum())
        scores.append(2 * int((true & predicted_label).sum()) / denominator
                      if denominator else 0.0)
    return float(np.mean(scores))


def recovery_delay(actual, predicted, target, window=WINDOW):
    """First of two consecutive disjoint windows meeting a fixed F1 target.

    Returns the number of observations consumed through the second window.
    No recovery is reported when the phase ends before two windows pass.
    """
    consecutive = 0
    for end in range(window, len(actual) + 1, window):
        passing = macro_f1(actual[end - window:end], predicted[end - window:end]) >= target
        consecutive = consecutive + 1 if passing else 0
        if consecutive == 2:
            return end
    return None


def phase_details(scenario, phase_size):
    counts = Counter()
    details = []
    for index, concept in enumerate(scenario):
        counts[concept] += 1
        details.append(dict(name=f"{concept}{counts[concept]}", concept=concept,
                            start=index * phase_size, end=(index + 1) * phase_size,
                            returning=index > 0 and counts[concept] > 1
                            and scenario[index - 1] != concept))
    return details


def snapshot(model):
    return {model._ids[id(rule)]: RuleMemory(tuple(rule.center), float(rule.sigma),
                                             int(rule.support)) for rule in model.rules}


def fresh_predictions(x, y, limit, seed):
    """Prequential predictions from an empty model on exactly one return phase."""
    model = EvolvingNeuroFuzzyUnimSafe(x.shape[1], 2, max_rules=limit,
                                      random_state=seed, **PARAMETERS)
    predicted = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        xi = x[i:i + 1]
        predicted[i] = int(model.predict(xi)[0])
        model.partial_fit(xi, y[i:i + 1])
    return predicted


def run_case(scenario, seed, limit, phase_size, check_instrumentation=False):
    x, y, source_phases = recurring_stream(scenario, phase_size, seed)
    phases = phase_details(scenario, phase_size)
    assert [(p["concept"], p["start"], p["end"]) for p in phases] == source_phases
    activation_phases = {p["name"]: (p["start"] + 1, p["end"]) for p in phases}
    activations = PhaseActivationAccumulator(activation_phases)
    event_counts = [Counter() for _ in phases]

    def on_event(row):
        index = (int(row["sample"]) - 1) // phase_size
        event_counts[index][row["event"]] += 1

    model = InstrumentedSafe(2, 2, max_rules=limit, random_state=seed, on_event=on_event,
                             on_activation=activations.on_activation, **PARAMETERS)
    original = (EvolvingNeuroFuzzyUnimSafe(2, 2, max_rules=limit,
                                          random_state=seed, **PARAMETERS)
                if check_instrumentation else None)
    predicted = np.empty(len(y), dtype=int)
    rules = np.empty(len(y), dtype=int)
    snapshots = []
    for i in range(len(y)):
        xi, yi = x[i:i + 1], y[i:i + 1]
        predicted[i] = int(model.predict(xi)[0])
        model.partial_fit(xi, yi)
        rules[i] = model.n_rules_
        if original is not None:
            expected = int(original.predict(xi)[0])
            original.partial_fit(xi, yi)
            if predicted[i] != expected or model.n_rules_ != original.n_rules_:
                raise AssertionError(f"Instrumentation changed sample {i + 1}")
        if (i + 1) % phase_size == 0:
            snapshots.append(snapshot(model))

    assert len(snapshots) == len(phases)
    if sum(counts["create"] - counts["evict"] - counts["absorbed"]
           for counts in event_counts) != model.n_rules_:
        raise AssertionError("Rule lifecycle does not reconcile")
    all_activations = activations.rows()
    first_by_concept = {}
    for phase, state in zip(phases, snapshots):
        first_by_concept.setdefault(phase["concept"], state)

    phase_reports = []
    for index, phase in enumerate(phases):
        a, b, name = phase["start"], phase["end"], phase["name"]
        actual, pred = y[a:b], predicted[a:b]
        initial_a = snapshots[0]

        def cohort_use(cohort):
            matches = [row for row in all_activations
                       if row["phase"] == name and row["rule_id"] in cohort]
            return dict(surviving_at_start=len(cohort & (set(snapshots[index - 1]) if index else set())),
                        surviving_at_end=len(cohort & set(snapshots[index])),
                        relative_activation_share=float(sum(row["phase_mean_relative_activation"]
                                                            for row in matches)),
                        dominant_fraction=float(sum(row["dominant_count"]
                                                    for row in matches) / phase_size))

        info = dict(**phase, samples=len(actual), class_1_fraction=float(actual.mean()),
                    macro_f1=macro_f1(actual, pred),
                    early_f1=macro_f1(actual[:EARLY], pred[:EARLY]),
                    late_f1=macro_f1(actual[-EARLY:], pred[-EARLY:]),
                    rules_at_start=int(rules[a - 1]) if a else 0,
                    rules_at_end=int(rules[b - 1]),
                    events={kind: int(value) for kind, value in event_counts[index].items()},
                    a1_cohort=cohort_use(set(initial_a)) if index else None)
        if phase["returning"]:
            prior = next(p for p in reversed(phase_reports) if p["concept"] == phase["concept"])
            reference = prior["late_f1"]
            target = TARGET_FRACTION * reference
            reset_pred = fresh_predictions(x[a:b], actual, limit, seed)
            cohort = first_by_concept[phase["concept"]]
            info["return_analysis"] = dict(
                reference_phase=prior["name"], reference_late_f1=reference,
                target_f1=target, consecutive_windows=2, window=WINDOW,
                continuing_early_f1=info["early_f1"],
                fresh_early_f1=macro_f1(actual[:EARLY], reset_pred[:EARLY]),
                early_f1_difference=info["early_f1"] - macro_f1(actual[:EARLY], reset_pred[:EARLY]),
                continuing_recovery_delay=recovery_delay(actual, pred, target),
                fresh_recovery_delay=recovery_delay(actual, reset_pred, target),
                first_occurrence_cohort=cohort_use(set(cohort)),
                first_to_return_memory=memory_summary(compare_snapshots(cohort, snapshots[index])))
        phase_reports.append(info)

    window_rows = []
    for phase in phases:
        a, b = phase["start"], phase["end"]
        for end in range(a + WINDOW, b + 1, WINDOW):
            window_rows.append(dict(scenario=scenario, seed=seed,
                                    budget="five" if limit == 5 else "none",
                                    phase=phase["name"], sample=end,
                                    macro_f1=macro_f1(y[end - WINDOW:end],
                                                      predicted[end - WINDOW:end]),
                                    active_rules=int(rules[end - 1])))
    return dict(scenario=scenario, seed=seed, budget="five" if limit == 5 else "none",
                samples=len(y), final_rules=int(rules[-1]),
                instrumentation_checked=check_instrumentation,
                global_macro_f1=macro_f1(y, predicted), phases=phase_reports), window_rows


def plot_windows(rows, phase_size, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for row, scenario in enumerate(("ABA", "ABABA")):
        for column, budget in enumerate(LIMITS):
            ax = axes[row, column]
            selected = [r for r in rows if r["scenario"] == scenario and r["budget"] == budget]
            by_seed = {}
            for record in selected:
                by_seed.setdefault(record["seed"], []).append(record)
            times = [r["sample"] for r in by_seed[min(by_seed)]]
            matrix = np.array([[r["macro_f1"] for r in by_seed[seed]]
                               for seed in sorted(by_seed)])
            mean, sd = matrix.mean(axis=0), matrix.std(axis=0)
            ax.plot(times, mean, color="#21618c", lw=1.2, label="mean across seeds")
            ax.fill_between(times, np.maximum(mean - sd, 0), np.minimum(mean + sd, 1),
                            color="#21618c", alpha=0.15, label="one SD")
            for boundary in range(phase_size, len(scenario) * phase_size, phase_size):
                ax.axvline(boundary, color="0.5", ls="--", lw=0.8)
            for index, concept in enumerate(scenario):
                ax.text((index + 0.5) * phase_size, 0.96, concept, ha="center", va="top",
                        fontsize=9, transform=ax.get_xaxis_transform())
            ax.set(title=f"{scenario} · {'5 rules' if budget == 'five' else 'no rule limit'}",
                   xlabel="Observation", ylabel=f"Macro-F1 per {WINDOW} observations",
                   ylim=(0, 1), xlim=(0, len(scenario) * phase_size))
            ax.grid(alpha=0.2)
            if row == column == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Prequential performance under recurring abrupt drift")
    fig.savefig(out / "recurring_f1.png", dpi=160)
    plt.close(fig)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="one seed, shorter phases")
    args = parser.parse_args()
    phase_size = 1000 if args.quick else PHASE_SIZE
    seeds = (0,) if args.quick else SEEDS
    out = OUT / "quick" if args.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    report = dict(versions={"python": platform.python_version(), "numpy": np.__version__},
                  generator="src.streams.recurring_stream", concepts=CONCEPTS,
                  scenarios=SCENARIOS, seeds=seeds, phase_size=phase_size,
                  limits=LIMITS, parameters=PARAMETERS, scaling="none; features already in [0,1]",
                  protocol="predict before updating each observation",
                  recovery=dict(target=f"{TARGET_FRACTION} x late F1 of previous occurrence",
                                early=EARLY, window=WINDOW, consecutive_windows=2),
                  runs=[])
    windows = []
    for scenario in SCENARIOS:
        for seed in seeds:
            for budget, limit in LIMITS.items():
                case, rows = run_case(scenario, seed, limit, phase_size,
                                      check_instrumentation=(scenario == "ABA" and seed == seeds[0]))
                report["runs"].append(case)
                windows.extend(rows)
                returns = [(p["name"], round(p["return_analysis"]["early_f1_difference"], 3))
                           for p in case["phases"] if p["returning"]]
                print(scenario, seed, budget, "F1", round(case["global_macro_f1"], 3),
                      "returns", returns, flush=True)
    write_csv(out / "window_metrics.csv", windows)
    plot_windows(windows, phase_size, out)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
