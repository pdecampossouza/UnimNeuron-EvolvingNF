"""Point 5: how the rules react to different types of concept drift.

One change from concept A to concept B (src/streams.py), of three types: abrupt,
gradual and incremental. The change starts early (2,000) or late (10,000) in a
stream of 20,000 samples; gradual and incremental changes last 2,000 samples.
For the same seed, the three streams use the same random numbers, so they differ
only in how the change happens. Each case runs with max_rules=5 and without a
limit, for five seeds.

Features already lie in [0, 1], so no scaling is used (no future information).
For the first seed the original model runs next to the instrumented one and the
script stops if their predictions differ.

Reaction to the change (no rule limit is the interesting case):
  drop        level before the change minus the lowest windowed macro-F1 in the
              transition and the 2,000 samples after it. The level before is the
              mean windowed macro-F1 over the 1,000 samples before the change.
  time below  samples, within the 5,000 after the start of the change, where the
              windowed macro-F1 is below 90% of the level before.
The summary also keeps a first recovery measure (samples until the windowed
macro-F1 reaches 90% of the best final level among the three drift types). It
was almost always 500, the window size, so the notebook reports drop and time
below instead. None means the level was never reached.

Run:          python experiments/drift_types.py
Quick check:  python experiments/drift_types.py --quick
The seeds run in parallel, one per processor core.
Results:      results/5_drift_types/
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
from src.streams import CONCEPTS, DRIFT_TYPES, drift_stream

OUT = ROOT / "results" / "5_drift_types"
SIZE = 20000
POSITIONS = {"early": 2000, "late": 10000}
WIDTH = 2000
LIMITS = {"capped": 5, "uncapped": None}
SEEDS = (0, 1, 2, 3, 4)
WINDOW = 500
STEADY = 2000
RECOVERY_SHARE = 0.9
BEFORE = 1000          # samples before the change used as the reference level
HORIZON = 5000         # samples after the start of the change used for time below
COUNTED = ("create", "evict", "adapt", "class_change")
SAVED_EVENTS = {"create", "evict", "adapt", "merge", "absorbed", "class_change"}
EVENT_FIELDS = ("sample", "event", "rule_id", "related_rule_id", "previous_class",
                "rule_class", "support", "center", "sigma", "class_counts")
COLOURS = {"abrupt": "#c0392b", "gradual": "#d68910", "incremental": "#2471a3"}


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


def macro_f1(actual, pred):
    scores = []
    for c in (0, 1):
        tp = np.sum((pred == c) & (actual == c))
        den = np.sum(pred == c) + np.sum(actual == c)
        scores.append(2 * tp / den if den else 0.0)
    return float(np.mean(scores))


def snapshot(model):
    return {model._ids[id(r)]: (r.center.copy(), r.sigma) for r in model.rules}


def run(x, y, limit, position, check, events_file=None):
    events = Counter()
    times = {kind: [] for kind in COUNTED}
    created_at = {}
    handle = writer = None
    if events_file is not None:
        handle = gzip.open(events_file, "wt", encoding="utf-8", newline="")
        writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
        writer.writeheader()

    def on_event(row):
        kind = row["event"]
        events[kind] += 1
        if kind in times:
            times[kind].append(row["sample"])
        if writer is not None and kind in SAVED_EVENTS:
            writer.writerow(row)
        if kind == "create":
            created_at[row["rule_id"]] = row["sample"]
        if kind == "evict" and created_at.get(row["rule_id"]) == row["sample"]:
            events["immediate_eviction"] += 1

    traced = InstrumentedSafe(2, 2, max_rules=limit, on_event=on_event, **PARAMETERS)
    original = EvolvingNeuroFuzzyUnimSafe(2, 2, max_rules=limit, **PARAMETERS) if check else None

    pred = np.zeros(len(y), dtype=int)
    rules = np.zeros(len(y), dtype=int)
    snaps = {}
    start = perf_counter()
    for i in range(len(y)):
        if i in (position, position + WIDTH):
            snaps[i] = snapshot(traced)
        xi, yi = x[i:i + 1], y[i:i + 1]
        pred[i] = int(traced.predict(xi)[0]) if i else 0
        traced.partial_fit(xi, yi)
        if check:
            expected = int(original.predict(xi)[0]) if i else 0
            original.partial_fit(xi, yi)
            if expected != pred[i] or original.n_rules_ != traced.n_rules_:
                raise AssertionError(f"models differ at sample {i + 1}")
        rules[i] = traced.n_rules_
    seconds = perf_counter() - start
    if handle is not None:
        handle.close()
    times = {k: np.array(v) for k, v in times.items()}
    return dict(pred=pred, rules=rules, events=events, times=times, seconds=seconds,
                before=snaps[position], after=snaps[position + WIDTH])


def memory_change(before, after):
    kept = sorted(set(before) & set(after))
    shifts = [float(np.linalg.norm(after[r][0] - before[r][0])) for r in kept]
    ratios = [after[r][1] / before[r][1] for r in kept]
    return dict(rules_before=len(before), rules_after=len(after), survivors=len(kept),
                new_rules=len(set(after) - set(before)),
                median_centre_shift=round(float(np.median(shifts)), 4) if kept else None,
                median_sigma_ratio=round(float(np.median(ratios)), 4) if kept else None)


def summarise(y, r, kind, position, target):
    end = position if kind == "abrupt" else position + WIDTH
    f1 = rolling_macro_f1(y, r["pred"])
    # the window only counts once it holds samples from after the change
    reached = np.nonzero(f1[position + WINDOW:] >= target)[0]

    def rate(kind_, first, last):
        t = r["times"][kind_]
        return round(1000 * np.sum((t > first) & (t <= last)) / (last - first), 2)

    phases = {"before": (0, position), "transition": (position, end), "after": (end, len(y))}
    events = r["events"]
    return dict(
        seconds=round(r["seconds"], 1),
        macro_f1=round(macro_f1(y, r["pred"]), 4),
        macro_f1_phase={name: round(macro_f1(y[a:b], r["pred"][a:b]), 4) if b > a else None
                        for name, (a, b) in phases.items()},
        level_before=round(float(f1[position - BEFORE:position].mean()), 4),
        lowest_windowed_f1_after_change=round(float(f1[position:end + 2000].min()), 4),
        drop=round(float(f1[position - BEFORE:position].mean() - f1[position:end + 2000].min()), 4),
        time_below=int(np.sum(f1[position:position + HORIZON]
                              < RECOVERY_SHARE * f1[position - BEFORE:position].mean())),
        level_last_samples=round(macro_f1(y[-STEADY:], r["pred"][-STEADY:]), 4),
        common_target=round(target, 4),
        samples_to_recover=int(reached[0]) + WINDOW if reached.size else None,
        rules_at_change=int(r["rules"][position - 1]),
        final_rules=int(r["rules"][-1]),
        rules_created_after_change=int(np.sum(r["times"]["create"] > position)),
        immediate_eviction_share=round(events["immediate_eviction"] / max(events["create"], 1), 4),
        events_per_1000={k: {name: rate(k, a, b) for name, (a, b) in phases.items() if b > a}
                         for k in COUNTED},
        memory=memory_change(r["before"], r["after"]),
    )


def plot_generation(position):
    """How each drift type moves from A to B: share of B and the class boundary."""
    size = position * 3
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, constrained_layout=True)
    for ax, kind in zip(axes, DRIFT_TYPES):
        x, y = drift_stream(kind, size, position, WIDTH, seed=0)
        ax.scatter(np.arange(size)[y == 0], x[y == 0, 0], s=1, alpha=0.3, label="class 0")
        ax.scatter(np.arange(size)[y == 1], x[y == 1, 0], s=1, alpha=0.3, label="class 1")
        ax.axvspan(position, position + WIDTH, color="grey", alpha=0.12, lw=0)
        ax.axvline(position, color="black", ls="--", lw=0.8)
        ax.set(title=kind, xlabel="Sample")
        ax.grid(alpha=0.3)
    axes[0].set(ylabel="$x_1$")
    axes[0].legend(markerscale=8, fontsize=8, loc="upper left")
    fig.suptitle(f"How each drift is generated (A: $x_1$ in {CONCEPTS['A']['x1_range']}, "
                 f"B: $x_1$ in {CONCEPTS['B']['x1_range']})", fontsize=10)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"drift_generation.{ext}", dpi=200)
    plt.close(fig)


def plot_results(curves, size):
    t = np.arange(1, size + 1)
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, constrained_layout=True)
    for col, (pos_name, position) in enumerate(POSITIONS.items()):
        for kind, colour in COLOURS.items():
            for row, limit in enumerate(("uncapped", "capped")):
                runs = np.array(curves[pos_name][limit][kind]["f1"])
                mean, sd = runs.mean(axis=0), runs.std(axis=0)
                axes[row, col].plot(t, mean, color=colour, lw=1.0, label=kind)
                axes[row, col].fill_between(t, mean - sd, mean + sd, color=colour,
                                            alpha=0.15, lw=0)
            counts = np.array(curves[pos_name]["uncapped"][kind]["rules"]).mean(axis=0)
            axes[2, col].plot(t, counts, color=colour, lw=1.2, label=kind)
        for ax in axes[:, col]:
            ax.axvline(position, color="black", ls="--", lw=0.8)
            ax.axvspan(position, position + WIDTH, color="grey", alpha=0.12, lw=0)
            ax.grid(alpha=0.3)
        axes[0, col].set(title=f"Drift starts {pos_name} (sample {position})", ylim=(0, 1))
        axes[1, col].set(ylim=(0, 1))
        axes[2, col].set(xlabel="Sample", xlim=(0, size))
    axes[0, 0].set(ylabel=f"Macro-F1 (last {WINDOW})\nno rule limit")
    axes[1, 0].set(ylabel=f"Macro-F1 (last {WINDOW})\nlimit of 5 rules")
    axes[2, 0].set(ylabel="Active rules\nno rule limit")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("UnimNeuron-Safe under three drift types (mean of the seeds, band: one SD; "
                 "shaded: transition)", fontsize=10)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"drift_types.{ext}", dpi=200)
    plt.close(fig)


def mean_sd(values, digits):
    values = [v for v in values if v is not None]
    if not values:
        return "--"
    return f"{np.mean(values):.{digits}f} $\\pm$ {np.std(values):.{digits}f}"


def latex_table(report):
    rows = [r"\begin{tabular}{llcccccc}", r"\toprule",
            r"Drift & Start & F1 after (5) & F1 after (none) & Drop (none) & "
            r"Time below (none) & New rules (none) & Centre shift (none) \\",
            r"\midrule"]
    for kind in DRIFT_TYPES:
        for pos_name in POSITIONS:
            c = report["cases"][pos_name]["capped"][kind]
            u = report["cases"][pos_name]["uncapped"][kind]
            rows.append(" & ".join([
                kind, pos_name,
                mean_sd([r["macro_f1_phase"]["after"] for r in c], 3),
                mean_sd([r["macro_f1_phase"]["after"] for r in u], 3),
                mean_sd([r["drop"] for r in u], 3),
                mean_sd([r["time_below"] for r in u], 0),
                mean_sd([r["rules_created_after_change"] for r in u], 0),
                mean_sd([r["memory"]["median_centre_shift"] for r in u], 3),
            ]) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "drift_types_table.tex").write_text("\n".join(rows) + "\n")


def setup(quick):
    global OUT, SIZE, POSITIONS, WIDTH, SEEDS
    if quick:
        OUT, SIZE, SEEDS = ROOT / "results" / "5_drift_types" / "quick", 4000, (0,)
        POSITIONS, WIDTH = {"early": 1000, "late": 2000}, 500


def run_seed(job):
    pos_name, position, name, limit, seed = job
    setup("--quick" in sys.argv)
    runs, streams = {}, {}
    for kind in DRIFT_TYPES:
        x, y = drift_stream(kind, SIZE, position, WIDTH, seed)
        first = seed == SEEDS[0]
        events_file = OUT / f"{pos_name}_{name}_{kind}_events.csv.gz" if first else None
        runs[kind] = run(x, y, limit, position, first, events_file)
        streams[kind] = y
    return runs, streams


def main():
    setup("--quick" in sys.argv)
    OUT.mkdir(parents=True, exist_ok=True)

    report = dict(samples=SIZE, positions=POSITIONS, transition=WIDTH, seeds=list(SEEDS),
                  f1_window=WINDOW, drop=f"mean windowed macro-F1 over {BEFORE} samples before the "
                  f"change minus the lowest windowed macro-F1 after it",
                  time_below=f"samples within {HORIZON} after the change with windowed macro-F1 "
                  f"below {RECOVERY_SHARE} x the level before",
                  scaling="none (features in [0, 1])", parameters=PARAMETERS, cases={})
    curves = {}
    for pos_name, position in POSITIONS.items():
        report["cases"][pos_name], curves[pos_name] = {}, {}
        for name, limit in LIMITS.items():
            report["cases"][pos_name][name] = {k: [] for k in DRIFT_TYPES}
            curves[pos_name][name] = {k: dict(f1=[], rules=[]) for k in DRIFT_TYPES}
            jobs = [(pos_name, position, name, limit, seed) for seed in SEEDS]
            with ProcessPoolExecutor(max_workers=min(len(SEEDS), os.cpu_count() or 1)) as pool:
                per_seed = list(pool.map(run_seed, jobs))
            for seed, (runs, streams) in zip(SEEDS, per_seed):
                levels = [macro_f1(streams[k][-STEADY:], runs[k]["pred"][-STEADY:])
                          for k in DRIFT_TYPES]
                target = RECOVERY_SHARE * max(levels)
                for kind in DRIFT_TYPES:
                    y, r = streams[kind], runs[kind]
                    report["cases"][pos_name][name][kind].append(
                        dict(seed=seed, **summarise(y, r, kind, position, target)))
                    curves[pos_name][name][kind]["f1"].append(rolling_macro_f1(y, r["pred"]))
                    curves[pos_name][name][kind]["rules"].append(r["rules"])
            for kind in DRIFT_TYPES:
                results = report["cases"][pos_name][name][kind]
                after = np.mean([r["macro_f1_phase"]["after"] for r in results])
                print(pos_name, name, kind, "F1 after drift", round(float(after), 3),
                      "| final rules", int(np.mean([r["final_rules"] for r in results])),
                      flush=True)

    plot_generation(POSITIONS["early"])
    plot_results(curves, SIZE)
    latex_table(report)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
