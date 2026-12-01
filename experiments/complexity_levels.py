"""Point 4: rule evolution under three levels of data complexity.

Three stationary streams (simple, medium, overlap) of 30,000 samples, each with
max_rules=5 and without a limit, for five seeds. For the first seed the original
UnimNeuron-Safe runs next to the instrumented copy and the script stops if their
predictions differ; the event logs are also only saved for that seed.

Features are scaled with an online min-max that only uses samples already seen.

Run:          python experiments/complexity_levels.py
Quick check:  python experiments/complexity_levels.py --quick
Results:      results/5_complexity/
The seeds run in parallel, one per processor core.
"""

import csv
import gzip
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from baseline_sine import PARAMETERS, ROOT, plt
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.instrumented import InstrumentedSafe
from src.preprocessing import causal_minmax
from src.streams import COMPLEXITY_LEVELS, bayes_accuracy, gaussian_clouds

OUT = ROOT / "results" / "5_complexity"
SIZE = 30000
SEEDS = (0, 1, 2, 3, 4)
WINDOW = 500
BLOCK = 5000
LIMITS = {"capped": 5, "uncapped": None}
SAVED_EVENTS = {"create", "evict", "adapt", "merge", "absorbed", "class_change"}
EVENT_FIELDS = ("sample", "event", "rule_id", "related_rule_id", "previous_class",
                "rule_class", "support", "center", "sigma", "class_counts")
COLOURS = {"simple": "#1e8449", "medium": "#d68910", "overlap": "#c0392b"}


def load(level, size, seed):
    x, y = gaussian_clouds(size, COMPLEXITY_LEVELS[level], seed)
    return causal_minmax(x), y


def run(tag, x, y, limit, out=None):
    # With an output folder (first seed), the original model runs alongside and the logs are saved.
    events = Counter()
    rules_info = {}

    with (gzip.open(out / f"{tag}_events.csv.gz", "wt", encoding="utf-8", newline="")
          if out else open(os.devnull, "w")) as f:
        writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
        writer.writeheader()

        def on_event(row):
            kind, sample, rule_id = row["event"], row["sample"], row["rule_id"]
            events[kind] += 1
            if kind in SAVED_EVENTS:
                writer.writerow(row)
            if kind == "create":
                rules_info[rule_id] = dict(rule_id=rule_id, created_at=sample, ended_at=None,
                                           end_event=None, times_dominant=0, class_changes=0)
            elif kind in ("evict", "absorbed"):
                rules_info[rule_id].update(ended_at=sample, end_event=kind)
                if kind == "evict" and rules_info[rule_id]["created_at"] == sample:
                    events["immediate_eviction"] += 1
            elif kind == "class_change":
                rules_info[rule_id]["class_changes"] += 1

        def on_activation(row):
            if row["dominant"]:
                rules_info[row["rule_id"]]["times_dominant"] += 1

        original = EvolvingNeuroFuzzyUnimSafe(2, 2, max_rules=limit, **PARAMETERS) if out else None
        traced = InstrumentedSafe(2, 2, max_rules=limit, on_event=on_event,
                                  on_activation=on_activation, **PARAMETERS)

        pred = np.zeros(len(y), dtype=int)
        rules = np.zeros(len(y), dtype=int)
        start = perf_counter()
        for i in range(len(y)):
            xi, yi = x[i:i + 1], y[i:i + 1]
            p_traced = int(traced.predict(xi)[0]) if i else 0
            traced.partial_fit(xi, yi)
            if original is not None:
                p_original = int(original.predict(xi)[0]) if i else 0
                original.partial_fit(xi, yi)
                if p_original != p_traced or original.n_rules_ != traced.n_rules_:
                    raise AssertionError(f"{tag}: models differ at sample {i + 1}")
            pred[i] = p_traced
            rules[i] = traced.n_rules_
        seconds = perf_counter() - start

    if events["create"] - events["evict"] - events["absorbed"] != traced.n_rules_:
        raise AssertionError(f"{tag}: rule counts do not add up")

    if out:
        with (out / f"{tag}_samples.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample", "prediction", "actual", "correct", "rules_after_update"])
            writer.writerows(zip(range(1, len(y) + 1), pred, y, (pred == y).astype(int), rules))
        with (out / f"{tag}_rules.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rules_info[1]))
            writer.writeheader()
            writer.writerows(rules_info.values())
    return pred, rules, rules_info, events, seconds


def f1_per_class(actual, pred, c):
    tp = np.sum((pred == c) & (actual == c))
    fp = np.sum((pred == c) & (actual != c))
    fn = np.sum((pred != c) & (actual == c))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def macro_f1(actual, pred):
    return float(np.mean([f1_per_class(actual, pred, c) for c in (0, 1)]))


def rolling_macro_f1(actual, pred):
    def rolling_sum(flags):
        total = np.concatenate(([0], np.cumsum(flags)))
        ends = np.arange(1, len(flags) + 1)
        return total[ends] - total[np.maximum(0, ends - WINDOW)]

    scores = []
    for c in (0, 1):
        tp = rolling_sum((pred == c) & (actual == c))
        fp = rolling_sum((pred == c) & (actual != c))
        fn = rolling_sum((pred != c) & (actual == c))
        den = 2 * tp + fp + fn
        scores.append(np.divide(2 * tp, den, out=np.zeros(len(tp)), where=den > 0))
    return np.mean(scores, axis=0)


def growth(rules, rules_info, size):
    final = int(rules[-1])
    created = [r["created_at"] for r in rules_info.values()]
    return {
        "samples_to_50pct_of_final": int(np.argmax(rules >= np.ceil(0.5 * final)) + 1),
        "samples_to_90pct_of_final": int(np.argmax(rules >= np.ceil(0.9 * final)) + 1),
        "rules_created_per_block": np.histogram(created, bins=np.arange(0, size + BLOCK, BLOCK))[0].tolist(),
        "block_size": BLOCK,
    }


def plot_data(size, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, level in zip(axes, COMPLEXITY_LEVELS):
        x, y = load(level, size, SEEDS[0])
        x, y = x[:2000], y[:2000]
        ax.scatter(*x[y == 0].T, s=3, alpha=0.5, label="class 0")
        ax.scatter(*x[y == 1].T, s=3, alpha=0.5, label="class 1")
        d = COMPLEXITY_LEVELS[level]
        ax.set(title=f"{level} (d = {d}, best accuracy {bayes_accuracy(d):.3f})",
               xlabel="$x_1$ (scaled)")
        ax.grid(alpha=0.3)
    axes[0].set(ylabel="$x_2$ (scaled)")
    axes[0].legend(markerscale=4, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"complexity_data.{ext}", dpi=200)
    plt.close(fig)


def plot_results(curves, size, out):
    # curves[level][limit][field] has one row per seed; lines are the mean, bands one SD.
    t = np.arange(1, size + 1)
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    for level, colour in COLOURS.items():
        for ax, limit, field in ((axes[0], "uncapped", "rules"), (axes[1], "uncapped", "f1"),
                                 (axes[2], "capped", "f1")):
            values = np.array(curves[level][limit][field], dtype=float)
            mean, sd = values.mean(axis=0), values.std(axis=0)
            ax.plot(t, mean, color=colour, lw=1.0, label=level)
            ax.fill_between(t, mean - sd, mean + sd, color=colour, alpha=0.12, lw=0)
        for ax in axes[1:]:
            # Balanced, symmetric classes: the Bayes classifier has the same macro-F1 as accuracy.
            ax.axhline(bayes_accuracy(COMPLEXITY_LEVELS[level]), color=colour, ls=":", lw=1.0)
    axes[0].set(ylabel="Active rules", title="Without a rule limit")
    axes[1].set(ylabel=f"Macro-F1 (last {WINDOW})", ylim=(0, 1.02), title="Without a rule limit")
    axes[2].set(ylabel=f"Macro-F1 (last {WINDOW})", ylim=(0, 1.02),
                title="With the original limit (5 rules)", xlabel="Sample", xlim=(0, size))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Three levels of class overlap, mean ± SD over {len(curves['simple']['capped']['f1'])} seeds "
                 "(dotted: Bayes classifier)", fontsize=10)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"complexity_rule_evolution.{ext}", dpi=200)
    plt.close(fig)


def latex_table(report, out):
    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & & \multicolumn{2}{c}{Macro-F1} & \multicolumn{2}{c}{Rules created} & Final rules \\",
            r"Level & Best acc. & limit 5 & no limit & limit 5 & no limit & no limit \\",
            r"\midrule"]
    for level, info in report["levels"].items():
        c, u = info["runs"]["capped"], info["runs"]["uncapped"]
        rows.append(f"{level} & {info['bayes_accuracy']:.3f} & "
                    f"{c['macro_f1']:.3f} $\\pm$ {c['macro_f1_sd']:.3f} & "
                    f"{u['macro_f1']:.3f} $\\pm$ {u['macro_f1_sd']:.3f} & "
                    f"{c['rules_created']:,.0f} & {u['rules_created']:,.0f} & {u['final_rules']:.0f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (out / "complexity_table.tex").write_text("\n".join(rows) + "\n")


def run_seed(job):
    # All levels and limits for one seed. Returns the per-run summaries and the curves.
    seed, size, out = job
    runs, curves = {}, {}
    for level in COMPLEXITY_LEVELS:
        x, y = load(level, size, seed)
        for name, limit in LIMITS.items():
            tag = f"{level}_{name}"
            pred, rules, rules_info, events, seconds = run(tag, x, y, limit,
                                                           out if seed == SEEDS[0] else None)
            curves[level, name] = dict(rules=rules, f1=rolling_macro_f1(y, pred))
            runs[level, name] = dict(
                seed=seed, seconds=round(seconds, 1),
                accuracy=round(float(np.mean(pred == y)), 4),
                macro_f1=round(macro_f1(y, pred), 4),
                final_rules=int(rules[-1]),
                rules_created=len(rules_info),
                rules_ever_dominant=sum(r["times_dominant"] > 0 for r in rules_info.values()),
                immediate_eviction_share=round(events["immediate_eviction"] / events["create"], 4),
                events=dict(events),
                growth=growth(rules, rules_info, size))
            print(f"seed {seed}", tag, "macro-F1", runs[level, name]["macro_f1"],
                  "| final rules", int(rules[-1]), flush=True)
    return runs, curves


def main():
    out, size, seeds = OUT, SIZE, SEEDS
    if "--quick" in sys.argv:
        out, size, seeds = OUT / "quick", 3000, SEEDS[:2]
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(seed, size, out) for seed in seeds]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as pool:
        results = list(pool.map(run_seed, jobs))

    report = dict(samples=size, seeds=list(seeds), scaling="online min-max (only past samples)",
                  f1_window=WINDOW, parameters=PARAMETERS, levels={})
    curves = {level: {name: {"rules": [], "f1": []} for name in LIMITS} for level in COMPLEXITY_LEVELS}
    for level, d in COMPLEXITY_LEVELS.items():
        info = dict(separation=d, bayes_accuracy=round(bayes_accuracy(d), 4), runs={})
        for name, limit in LIMITS.items():
            per_seed = [runs[level, name] for runs, _ in results]
            for _, seed_curves in results:
                curves[level][name]["rules"].append(seed_curves[level, name]["rules"])
                curves[level][name]["f1"].append(seed_curves[level, name]["f1"])
            mean = lambda key: round(float(np.mean([r[key] for r in per_seed])), 4)
            info["runs"][name] = dict(
                max_rules=limit,
                macro_f1=mean("macro_f1"),
                macro_f1_sd=round(float(np.std([r["macro_f1"] for r in per_seed])), 4),
                accuracy=mean("accuracy"), final_rules=mean("final_rules"),
                rules_created=mean("rules_created"),
                immediate_eviction_share=mean("immediate_eviction_share"),
                seeds=per_seed)
        report["levels"][level] = info

    plot_data(size, out)
    plot_results(curves, size, out)
    latex_table(report, out)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
