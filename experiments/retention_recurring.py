"""Point 8: compare retention on the exact recurrent streams of points 6 and 7."""
import json
import platform
from collections import Counter

import numpy as np

from recurring_drift import (EARLY, PARAMETERS, PHASE_SIZE, ROOT, SEEDS, TARGET_FRACTION,
                             WINDOW, macro_f1, phase_details, plt, recovery_delay)
from rule_budget import stream_hash
from src.eviction import POLICIES, RetentionSafe
from src.memory_metrics import PhaseActivationAccumulator
from src.streams import CONCEPTS, recurring_stream

OUT = ROOT / "results" / "6_retention"
BUDGET = 5
SCENARIOS = ("ABA", "ABABA")
NAMES = {"support": "Support", "lru": "LRU", "fifo": "FIFO"}


def run(x, y, phases, seed, policy):
    accumulator = PhaseActivationAccumulator({
        phase["name"]: (phase["start"] + 1, phase["end"]) for phase in phases
    })
    events = {phase["name"]: Counter() for phase in phases}
    candidate = None

    def on_event(row):
        nonlocal candidate
        phase = phases[(row["sample"] - 1) // PHASE_SIZE]["name"]
        kind = row["event"]
        events[phase][kind] += 1
        if kind == "create":
            candidate = row["rule_id"]
        elif kind == "evict":
            key = "immediate_evictions" if row["rule_id"] == candidate else "resident_evictions"
            events[phase][key] += 1

    model = RetentionSafe(x.shape[1], 2, max_rules=BUDGET, policy=policy, random_state=seed,
                          on_event=on_event, on_activation=accumulator.on_activation, **PARAMETERS)
    predicted = np.empty_like(y)
    occupancy = np.empty_like(y)
    active_ids = set()
    cohorts = {}
    records = []
    for phase in phases:
        start, end = phase["start"], phase["end"]
        at_start = active_ids
        for i in range(start, end):
            xi = x[i:i + 1]
            predicted[i] = model.predict(xi)[0]
            model.partial_fit(xi, y[i:i + 1])
            occupancy[i] = model.n_rules_
        active_ids = set(model._ids.values())
        cohorts.setdefault(phase["concept"], active_ids)
        pred, actual = predicted[start:end], y[start:end]
        counts = events[phase["name"]]
        assert len(at_start) + counts["create"] - counts["evict"] - counts["absorbed"] == len(active_ids)
        assert counts["evict"] == counts["immediate_evictions"] + counts["resident_evictions"]
        record = dict(**phase, macro_f1=macro_f1(actual, pred),
                      early_f1=macro_f1(actual[:EARLY], pred[:EARLY]),
                      late_f1=macro_f1(actual[-EARLY:], pred[-EARLY:]),
                      rules_at_end=len(active_ids), events=dict(counts))
        if phase["returning"]:
            cohort = cohorts[phase["concept"]]
            record["cohort"] = dict(original_ids=sorted(cohort),
                                    survived_at_start_ids=sorted(at_start & cohort),
                                    survived_at_end_ids=sorted(active_ids & cohort))
        records.append(record)

    assert np.max(occupancy) <= BUDGET
    activations = accumulator.rows()
    for record in records:
        if record["returning"]:
            cohort = record["cohort"]
            matching = [row for row in activations if row["phase"] == record["name"]
                        and row["rule_id"] in cohort["original_ids"]]
            cohort["dominant_ids"] = sorted(row["rule_id"] for row in matching if row["dominant_count"])
            cohort["dominance_share"] = sum(row["dominant_fraction_of_phase"] for row in matching)
            cohort["activation_share"] = sum(row["phase_mean_relative_activation"] for row in matching)

    return dict(global_macro_f1=macro_f1(y, predicted), final_rules=model.n_rules_,
                phases=records), predicted, occupancy


def add_recovery(y, reports, predictions):
    for i, phase in enumerate(reports["support"]["phases"]):
        if not phase["returning"]:
            continue
        prior = next(j for j in range(i - 1, -1, -1)
                     if reports["support"]["phases"][j]["concept"] == phase["concept"])
        target = TARGET_FRACTION * max(run["phases"][prior]["late_f1"] for run in reports.values())
        sl = slice(phase["start"], phase["end"])
        for policy, result in reports.items():
            result["phases"][i]["recovery"] = dict(
                reference_phase=result["phases"][prior]["name"],
                target=target, delay=recovery_delay(y[sl], predictions[policy][sl], target)
            )


def verify_reference(case, point6, point7):
    scenario, seed = case["scenario"], case["seed"]
    p6 = next(r for r in point6["runs"] if r["scenario"] == scenario and r["seed"] == seed
              and r["budget"] == "five")
    p7 = next(r for r in point7["runs"] if r["scenario"] == scenario and r["seed"] == seed
              and r["max_rules"] == BUDGET)
    current = case["runs"]["support"]
    assert case["data_sha256"] == p7["data_sha256"]
    for ref in (p6, p7):
        assert case["samples"] == ref["samples"]
        assert current["final_rules"] == ref["final_rules"]
        assert abs(current["global_macro_f1"] - ref["global_macro_f1"]) < 1e-12
    for new, ref in zip(current["phases"], p6["phases"], strict=True):
        for key in ("name", "start", "end", "rules_at_end", "macro_f1", "early_f1", "late_f1"):
            assert new[key] == ref[key], (scenario, seed, key)
        for key, value in ref["events"].items():
            assert new["events"][key] == value, (scenario, seed, key)
    return True


def plot(cases):
    extended = [case for case in cases if case["scenario"] == "ABABA"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    phases = ("A2", "B2", "A3")
    for ax, metric, title, ylabel in (
        (axes[0], lambda r: r["early_f1"], "Performance right after the return", "Macro-F1 in the first 500 samples"),
        (axes[1], lambda r: len(r["cohort"]["survived_at_start_ids"]),
         "Rules kept from earlier phases", "Surviving rule IDs at the return"),
    ):
        for j, policy in enumerate(POLICIES):
            for i, phase in enumerate(phases):
                values = [metric(next(r for r in case["runs"][policy]["phases"] if r["name"] == phase))
                          for case in extended]
                center = i + (j - 1) * 0.23
                ax.scatter(center + np.linspace(-0.07, 0.07, len(values)), values,
                           color=f"C{j}", s=16, alpha=0.7)
                ax.scatter(center, np.mean(values), color=f"C{j}", marker="_", s=220,
                           label=NAMES[policy] if i == 0 else None)
        ax.set(xticks=range(len(phases)), xticklabels=phases, title=title, ylabel=ylabel)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(-0.25, 5.25)
    fig.savefig(OUT / "recurring_retention.png", dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    point6 = json.loads((ROOT / "results/6_recurring_drift/summary.json").read_text(encoding="utf-8"))
    point7 = json.loads((ROOT / "results/7_rule_budget/full/summary.json").read_text(encoding="utf-8"))
    cases = []
    prefixes = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            x, y, _ = recurring_stream(scenario, PHASE_SIZE, seed)
            phases = phase_details(scenario, PHASE_SIZE)
            runs, predictions = {}, {}
            for policy in POLICIES:
                runs[policy], predictions[policy], occupancy = run(x, y, phases, seed, policy)
                if scenario == "ABA":
                    prefixes[seed, policy] = (predictions[policy], occupancy)
                else:
                    for actual, expected in zip((predictions[policy], occupancy), prefixes[seed, policy]):
                        np.testing.assert_array_equal(actual[:len(expected)], expected)
                print(scenario, seed, policy, f'F1={runs[policy]["global_macro_f1"]:.4f}', flush=True)
            add_recovery(y, runs, predictions)
            case = dict(scenario=scenario, seed=seed, samples=len(y), data_sha256=stream_hash(x, y),
                        runs=runs)
            case["support_matches_points_6_7"] = verify_reference(case, point6, point7)
            cases.append(case)
    report = dict(protocol=dict(scenarios=SCENARIOS, seeds=SEEDS, max_rules=BUDGET,
                                phase_size=PHASE_SIZE, early=EARLY, window=WINDOW, concepts=CONCEPTS,
                                recovery_fraction=TARGET_FRACTION, consecutive_windows=2,
                                parameters=PARAMETERS, normalization="none"),
                  versions=dict(python=platform.python_version(), numpy=np.__version__),
                  prefix_checked=True, cases=cases)
    plot(cases)
    (OUT / "recurring_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
