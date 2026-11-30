"""Point 7: paired comparisons of max_rules=5, 10, 20 and None.

Reuse the point-6 generator, concepts, phases, seeds and Safe parameters. Only
the rule budget changes; the original support-based eviction policy is kept.
Run from the repository root: python experiments/rule_budget.py --workers 4
Default outputs are compact JSON and figures. --details additionally writes
local per-run logs for independent auditing; these are excluded from Git.
Use --quick for a separate smoke run. Existing outputs are never overwritten.
"""

import argparse
import csv
import gzip
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from recurring_drift import PARAMETERS, PHASE_SIZE, SCENARIOS, SEEDS, WINDOW, macro_f1
from src.instrumented import InstrumentedSafe
from src.streams import CONCEPTS, recurring_stream

LIMITS = (5, 10, 20, None)
COLOURS = {5: "#c0392b", 10: "#b9770e", 20: "#148f77", None: "#21618c"}
STRUCTURAL_EVENTS = {"create", "evict", "merge", "absorbed", "class_change"}


def budget_name(limit):
    return "none" if limit is None else str(limit)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stream_hash(x, y):
    digest = hashlib.sha256()
    digest.update(np.asarray(x, dtype="<f8").tobytes())
    digest.update(np.asarray(y, dtype="<i8").tobytes())
    return digest.hexdigest()


def rolling_f1(actual, predicted, window=WINDOW):
    """Macro-F1 on the trailing window, using the available prefix at first."""
    ends = np.arange(1, len(actual) + 1)
    starts = np.maximum(0, ends - window)

    def total(flags):
        cumulative = np.r_[0, np.cumsum(flags)]
        return cumulative[ends] - cumulative[starts]

    scores = []
    for label in (0, 1):
        tp = total((actual == label) & (predicted == label))
        denominator = total(actual == label) + total(predicted == label)
        scores.append(np.divide(2 * tp, denominator, out=np.zeros(len(actual)),
                                where=denominator > 0))
    return np.mean(scores, axis=0)


def run_budget(scenario, seed, limit, phase_size, out, check_reference=False):
    x, y, phases = recurring_stream(scenario, phase_size, seed)
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    phase_counts = [Counter() for _ in phases]
    lifetimes = {}
    structural_rows = []

    def on_event(row):
        kind, sample, rid = row["event"], int(row["sample"]), row["rule_id"]
        counts[kind] += 1
        phase_counts[(sample - 1) // phase_size][kind] += 1
        if kind in STRUCTURAL_EVENTS:
            structural_rows.append(dict(sample=sample, event=kind, rule_id=rid,
                                        related_rule_id=row["related_rule_id"]))
        if kind == "create":
            lifetimes[rid] = dict(rule_id=rid, created_at=sample, ended_at=None,
                                  end_event=None)
        elif kind in ("evict", "absorbed"):
            lifetimes[rid].update(ended_at=sample, end_event=kind)
            if kind == "evict" and lifetimes[rid]["created_at"] == sample:
                counts["immediate_eviction"] += 1
                phase_counts[(sample - 1) // phase_size]["immediate_eviction"] += 1

    model = InstrumentedSafe(2, 2, max_rules=limit, random_state=seed,
                             on_event=on_event, **PARAMETERS)
    original = (EvolvingNeuroFuzzyUnimSafe(2, 2, max_rules=limit,
                                          random_state=seed, **PARAMETERS)
                if check_reference else None)
    predicted = np.empty(len(y), dtype=int)
    rules = np.empty(len(y), dtype=int)
    phase_ids = []
    start_time = perf_counter()
    for i in range(len(y)):
        xi, yi = x[i:i + 1], y[i:i + 1]
        predicted[i] = int(model.predict(xi)[0])
        if original is not None:
            expected = int(original.predict(xi)[0])
            original.partial_fit(xi, yi)
        model.partial_fit(xi, yi)
        rules[i] = model.n_rules_
        if original is not None and (predicted[i] != expected
                                     or rules[i] != original.n_rules_):
            raise AssertionError(f"Reference mismatch: {scenario}, {seed}, {limit}, {i + 1}")
        if limit is not None and rules[i] > limit:
            raise AssertionError("Rule budget exceeded after update")
        if counts["create"] - counts["evict"] - counts["absorbed"] != rules[i]:
            raise AssertionError("Rule lifecycle does not reconcile")
        if (i + 1) % phase_size == 0:
            phase_ids.append(set(model._ids.values()))
    elapsed = perf_counter() - start_time

    if original is not None:
        for observed, reference in zip(model.rules, original.rules):
            for name in ("center", "w", "class_counts"):
                np.testing.assert_array_equal(getattr(observed, name), getattr(reference, name))
            assert observed.sigma == reference.sigma and observed.support == reference.support

    completed = [r["ended_at"] - r["created_at"] for r in lifetimes.values()
                 if r["ended_at"] is not None]
    active_ages = [len(y) - r["created_at"] for r in lifetimes.values()
                   if r["ended_at"] is None]
    phase_reports = []
    for index, (concept, a, b) in enumerate(phases):
        before = phase_ids[index - 1] if index else set()
        phase_reports.append(dict(
            phase=index + 1, concept=concept, first_sample=a + 1, last_sample=b,
            macro_f1=macro_f1(y[a:b], predicted[a:b]),
            early_macro_f1=macro_f1(y[a:min(a + 500, b)], predicted[a:min(a + 500, b)]),
            late_macro_f1=macro_f1(y[max(a, b - 500):b], predicted[max(a, b - 500):b]),
            rules_at_start=int(rules[a - 1]) if a else 0,
            rules_at_end=int(rules[b - 1]),
            previous_phase_rules_surviving=len(before & phase_ids[index]),
            events=dict(phase_counts[index])))

    report = dict(scenario=scenario, seed=seed, max_rules=limit, samples=len(y),
                  data_sha256=stream_hash(x, y), reference_checked=check_reference,
                  global_macro_f1=macro_f1(y, predicted),
                  accuracy=float(np.mean(y == predicted)), final_rules=int(rules[-1]),
                  peak_rules=int(rules.max()), mean_active_rules=float(rules.mean()),
                  events=dict(counts), resident_evictions=counts["evict"] - counts["immediate_eviction"],
                  completed_lifetimes_count=len(completed),
                  median_completed_lifetime=float(np.median(completed)) if completed else None,
                  active_at_end_count=len(active_ages),
                  median_active_age_at_end=float(np.median(active_ages)) if active_ages else None,
                  seconds_including_checks_and_logging=elapsed, phases=phase_reports)
    curve = rolling_f1(y, predicted)
    if out is not None:
        with gzip.open(out / "samples.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("sample", "actual", "prediction", "rules_after_update", "rolling_macro_f1"))
            writer.writerows(zip(range(1, len(y) + 1), y, predicted, rules, curve))
        write_csv(out / "events.csv", structural_rows)
        write_csv(out / "lifetimes.csv", list(lifetimes.values()))
    windows = []
    for concept, a, b in phases:
        for end in range(a + WINDOW, b + 1, WINDOW):
            windows.append(dict(scenario=scenario, seed=seed, budget=budget_name(limit),
                                sample=end, concept=concept,
                                macro_f1=macro_f1(y[end - WINDOW:end], predicted[end - WINDOW:end]),
                                active_rules=int(rules[end - 1])))
    if out is not None:
        (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report, windows


def run_job(job):
    scenario, seed, phase_size, out, details = job
    runs, windows = [], []
    for limit in LIMITS:
        case_out = out / f"{scenario}_seed{seed}_limit{budget_name(limit)}" if details else None
        case, rows = run_budget(scenario, seed, limit, phase_size, case_out,
                                check_reference=(seed == SEEDS[0]))
        runs.append(case)
        windows.extend(rows)
    if len({r["data_sha256"] for r in runs}) != 1:
        raise AssertionError("Budgets did not receive identical data")
    return runs, windows


def aggregate(runs, scenarios, seeds):
    aggregates, differences = [], []
    fields = ("global_macro_f1", "final_rules", "mean_active_rules", "resident_evictions")
    for scenario in scenarios:
        for limit in LIMITS:
            selected = [r for r in runs if r["scenario"] == scenario and r["max_rules"] == limit]
            row = dict(scenario=scenario, budget=budget_name(limit), seeds=len(selected))
            for field in fields:
                values = np.array([r[field] for r in selected], dtype=float)
                row[field + "_mean"] = float(values.mean())
                row[field + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row["created_mean"] = float(np.mean([r["events"].get("create", 0) for r in selected]))
            row["immediate_evictions_mean"] = float(np.mean([
                r["events"].get("immediate_eviction", 0) for r in selected]))
            aggregates.append(row)
        for seed in seeds:
            pair = {r["max_rules"]: r for r in runs
                    if r["scenario"] == scenario and r["seed"] == seed}
            for limit in LIMITS[:-1]:
                differences.append(dict(
                    scenario=scenario, seed=seed, budget=limit,
                    f1_difference_vs_none=pair[limit]["global_macro_f1"] - pair[None]["global_macro_f1"],
                    mean_rules_difference_vs_none=pair[limit]["mean_active_rules"] - pair[None]["mean_active_rules"]))
    return aggregates, differences


def plot_results(runs, windows, phase_size, out):
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), constrained_layout=True)
    for row, scenario in enumerate(SCENARIOS):
        for limit in LIMITS:
            selected = [r for r in windows if r["scenario"] == scenario
                        and r["budget"] == budget_name(limit)]
            times = sorted({r["sample"] for r in selected})
            seeds = sorted({r["seed"] for r in selected})
            for ax, field in zip(axes[row], ("macro_f1", "active_rules")):
                matrix = np.array([[r[field] for r in selected if r["seed"] == seed]
                                   for seed in seeds])
                mean = matrix.mean(axis=0)
                sd = matrix.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(len(times))
                label = "Sem limite" if limit is None else f"Limite {limit}"
                ax.plot(times, mean, color=COLOURS[limit], label=label, lw=1.2)
                ax.fill_between(times, mean - sd, mean + sd, color=COLOURS[limit], alpha=0.10)
        for ax in axes[row]:
            for boundary in range(phase_size, len(scenario) * phase_size, phase_size):
                ax.axvline(boundary, color="0.6", ls="--", lw=0.7)
            ax.set(xlabel="Observação", title=scenario, xlim=(0, len(scenario) * phase_size))
            ax.grid(alpha=0.2)
        axes[row, 0].set(ylabel=f"Macro-F1 por {WINDOW} exemplos", ylim=(0, 1))
        axes[row, 1].set(ylabel="Regras ativas no fim da janela")
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle("Ponto 7: efeito do limite de regras (média ± desvio padrão entre seeds)")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"budget_evolution.{ext}", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    selected = [r for r in runs if r["scenario"] == "ABABA"]
    for i, limit in enumerate(LIMITS):
        cases = [r for r in selected if r["max_rules"] == limit]
        for j, case in enumerate(cases):
            axes[0].scatter(i, case["events"].get("create", 0), color=COLOURS[limit], alpha=0.7,
                            label="Criações (cada seed)" if i == j == 0 else None)
            axes[0].scatter(i + 0.17, case["events"].get("immediate_eviction", 0), marker="x",
                            color="0.25", alpha=0.7,
                            label="Remoções imediatas" if i == j == 0 else None)
            axes[1].scatter(case["mean_active_rules"], case["global_macro_f1"],
                            color=COLOURS[limit], label=budget_name(limit) if j == 0 else None)
    axes[0].set(xticks=range(4), xticklabels=["5", "10", "20", "Sem limite"],
                xlabel="Limite de regras", ylabel="Número de eventos", title="ABABA: criações e rejeições")
    axes[1].set(xlabel="Média de regras ativas", ylabel="Macro-F1 global",
                title="ABABA: desempenho e tamanho da base de regras")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(out / "budget_tradeoff.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="one seed, 500 observations per phase")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--details", action="store_true", help="save local per-run audit logs (ignored by Git)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.output or ROOT / "results" / "7_rule_budget" / ("quick" if args.quick else "full")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    seeds = SEEDS[:1] if args.quick else SEEDS
    phase_size = 500 if args.quick else PHASE_SIZE
    revision = None
    if (ROOT / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass  # The source hashes also identify runs outside a Git checkout.
    sources = ("ENF_UnimNeuron_Safe.py", "src/instrumented.py", "src/streams.py",
               "experiments/recurring_drift.py", "experiments/rule_budget.py")
    manifest = dict(base_revision=revision, quick=args.quick, scenarios=SCENARIOS, seeds=seeds,
                    phase_size=phase_size, window=WINDOW, limits=LIMITS, parameters=PARAMETERS,
                    concepts=CONCEPTS, scaling="none; generator is already in [0,1]",
                    eviction_policy="original: minimum accumulated support; first on ties",
                    protocol="predict before training; macro-F1 uses labels 0 and 1; zero division = 0",
                    reference_checks="predictions/counts at every step and final parameters, seed 0, all scenarios/budgets",
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  matplotlib=matplotlib.__version__),
                    source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
                    runs=[])
    jobs = [(scenario, seed, phase_size, out, args.details) for scenario in SCENARIOS for seed in seeds]
    windows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, (cases, rows) in zip(jobs, pool.map(run_job, jobs)):
            manifest["runs"].extend(cases)
            windows.extend(rows)
            print(job[0], "seed", job[1], [(r["max_rules"], round(r["global_macro_f1"], 4),
                                           r["final_rules"]) for r in cases], flush=True)
    aggregates, differences = aggregate(manifest["runs"], SCENARIOS, seeds)
    manifest["aggregates"] = aggregates
    manifest["paired_differences"] = differences
    manifest["detailed_logs_saved"] = args.details
    plot_results(manifest["runs"], windows, phase_size, out)
    manifest["total_observations"] = sum(r["samples"] for r in manifest["runs"])
    (out / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Saved", len(manifest["runs"]), "runs to", out, flush=True)


if __name__ == "__main__":
    main()
