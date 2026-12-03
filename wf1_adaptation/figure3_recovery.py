"""Validate saved S1/open recovery evidence and export Figure 3; no experiments.

Run from the repository root: .venv/Scripts/python.exe -m wf1_adaptation.figure3_recovery
Only the reference check uses the supplied table; plots and summaries use parsed inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
STREAM = "s1_gauss_abrupt"
VARIANT = "open"
SEEDS = set(range(10))
MEASURES = ("R1", "R3", "R4", "Accuracy")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc


def read_csv(path):
    try:
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("missing or duplicate CSV header")
            return list(reader)
    except (OSError, csv.Error) as exc:
        raise ValueError(f"Cannot read CSV {path}: {exc}") from exc


def number(value, context, missing=False):
    try:
        if isinstance(value, bool):
            raise ValueError("boolean is not a measurement")
        result = float(value)
        if missing and math.isnan(result):
            return None
        if not math.isfinite(result):
            raise ValueError("must be finite")
        return result
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{context}: invalid numeric value {value!r}") from exc


def flag(value, context):
    if str(value) in ("True", "1", "1.0"):
        return True
    if str(value) in ("False", "0", "0.0"):
        return False
    raise ValueError(f"{context}: invalid recovered flag {value!r}")


def observation(seed, measure, recovery, recovered, limit, horizon, every):
    context = f"seed {seed}/{measure}"
    recovered = flag(recovered, context)
    recovery = number(recovery, context, missing=True)
    limit = number(limit, context)
    if recovered != (recovery is not None):
        raise ValueError(f"{context}: recovery and recovered flag disagree")
    if not 0 < limit <= horizon or limit % every:
        raise ValueError(f"{context}: invalid follow-up/checkpoint time {limit}")
    if recovered and (recovery != limit or recovery <= 0):
        raise ValueError(f"{context}: observed recovery must equal source limit")
    if not recovered and limit != horizon:
        raise ValueError(f"{context}: censoring boundary disagrees with observation horizon")
    return dict(seed=seed, measure=measure, recovery_time=recovery, recovered=recovered,
                censoring_time=None if recovered else limit, stream=STREAM, variant=VARIANT)


def validate_metadata(meta, config, seed):
    stream = config["stream"]
    expected = dict(config_name=STREAM, variant=VARIANT, seed=seed,
                    drift_points=[stream["drift_at"]], drift_widths=[0],
                    n=stream["n"], d=stream["d"], model_params=config["variants"][VARIANT])
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"seed {seed}: inconsistent metadata/drift anchor {key}: {meta.get(key)!r}")
    for key, value in stream.items():
        key = "family" if key == "type" else key
        if meta.get("stream", {}).get(key) != value:
            raise ValueError(f"seed {seed}: inconsistent stream metadata {key}")
    if meta["stream"].get("seed") != seed:
        raise ValueError(f"seed {seed}: inconsistent stream seed")


def load_data(root=ROOT):
    config = read_json(root / "configs/protocol/s1_gauss_abrupt.json")
    if (config.get("name") != STREAM or config.get("seeds") != list(range(10))
            or config["stream"]["drift_at"] != 10000 or config["stream"]["drift_width"] != 0
            or config["stream"]["n"] != 20000 or config["checkpoint_every"] != 50):
        raise ValueError("Protocol stream, seeds, drift anchor or checkpoint cadence changed")
    required = dict(topk=3, recovery_precision=1.0, recovery_consecutive=3,
                    acc_tol=0.02, acc_pre_samples=1000, acc_consecutive=3, acc_trough_samples=1000)
    if any(config["analysis"].get(k) != v for k, v in required.items()) or config["acc_window"] != 500:
        raise ValueError("Protocol recovery definitions changed")
    horizon = config["stream"]["n"] - config["stream"]["drift_at"]
    rows, drops, inputs = [], {}, [root / "configs/protocol/s1_gauss_abrupt.json"]
    folder = root / "results_wf2" / STREAM / VARIANT
    if {p.name for p in folder.glob("seed_*") if p.is_dir()} != {f"seed_{s}" for s in SEEDS}:
        raise ValueError("WF2 requires exactly seeds 0-9")
    for seed in sorted(SEEDS):
        run = folder / f"seed_{seed}"
        meta_path, metric_path = run / "meta.json", run / "metrics.json"
        validate_metadata(read_json(meta_path), config, seed)
        metrics = read_json(metric_path)
        inputs.extend([meta_path, metric_path])
        try:
            for measure, keys in (("R1", ("recovery/G/drift1", "recovered/G/drift1", "recovery_censored/G/drift1")),
                                  ("Accuracy", ("acc/recovery/drift1", "acc/recovered/drift1", "acc/recovery_censored/drift1"))):
                rows.append(observation(seed, measure, *(metrics[k] for k in keys), horizon, 50))
            drops[seed] = number(metrics["acc/drop/drift1"], f"seed {seed}/accuracy drop")
        except KeyError as exc:
            raise ValueError(f"{metric_path}: missing metric {exc}") from exc
    path = root / "wf3_relevance/evidence/ranking_recovery.csv"
    inputs.append(path)
    seen = set()
    by_key = {(r["seed"], r["measure"]): r for r in rows}
    for raw in read_csv(path):
        if not {"stream", "variant", "seed", "method", "recovery", "recovered", "censored_time"} <= raw.keys():
            raise ValueError(f"{path}: missing required columns")
        if raw["stream"] != STREAM or raw["variant"] != VARIANT or raw["method"] not in ("R1", "R3_mean", "R4"):
            continue
        try:
            seed = int(raw["seed"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid seed {raw['seed']!r}") from exc
        measure = "R3" if raw["method"] == "R3_mean" else raw["method"]
        key = seed, measure
        if seed not in SEEDS or key in seen:
            raise ValueError(f"{path}: unexpected seed or duplicate row {key}")
        seen.add(key)
        record = observation(seed, measure, raw["recovery"], raw["recovered"], raw["censored_time"], horizon, 50)
        if measure == "R1":
            if record != by_key[key]:
                raise ValueError(f"seed {seed}: WF2/WF3 R1 mismatch; check temporal alignment")
        else:
            rows.append(record)
    expected = {(s, m) for s in SEEDS for m in ("R1", "R3", "R4")}
    if seen != expected:
        raise ValueError(f"WF3 missing seed/method rows: {sorted(expected - seen)}")
    rows.sort(key=lambda r: (r["seed"], MEASURES.index(r["measure"])))
    return rows, drops, inputs


def check_reference(rows):
    """Independent supplied expectations, used only as assertions, never as plot data."""
    expected_r3 = (3000, 2650, 2650, 2800, 2000, 2600, 2500, 2800, 2650, 2700)
    expected_acc = {3: 9600, 6: 9450, 9: 8850}
    for r in rows:
        seed, measure = r["seed"], r["measure"]
        expected = {"R1": 100 if seed == 9 else 150, "R3": expected_r3[seed],
                    "R4": None, "Accuracy": expected_acc.get(seed)}[measure]
        if r["recovery_time"] != expected or r["recovered"] != (expected is not None):
            raise ValueError(f"Reference discrepancy: seed {seed}/{measure}: {r['recovery_time']} vs {expected}")
        if expected is None and r["censoring_time"] != 10000:
            raise ValueError(f"Reference censoring discrepancy: seed {seed}/{measure}")


def stats(values):
    return dict(mean=mean(values) if values else None, sd=stdev(values) if len(values) > 1 else None)


def summarize(rows, drops):
    result = {}
    paired = {(r["seed"], r["measure"]): r for r in rows}
    for measure in MEASURES:
        subset = [r for r in rows if r["measure"] == measure]
        times = [r["recovery_time"] for r in subset if r["recovered"]]
        result[measure] = dict(recovered=len(times), censored=len(subset)-len(times),
                               observed_recovery=stats(times))
    result["accuracy_drop"] = stats(list(drops.values()))
    result["accuracy_recovered_seeds"] = [s for s in sorted(SEEDS) if paired[s, "Accuracy"]["recovered"]]
    for measure in ("R1", "R3"):
        result[f"{measure}_before_observed_accuracy"] = all(
            paired[s, measure]["recovery_time"] < paired[s, "Accuracy"]["recovery_time"]
            for s in SEEDS if paired[s, "Accuracy"]["recovered"])
        result[f"{measure}_before_accuracy_censoring"] = all(
            paired[s, measure]["recovery_time"] < paired[s, "Accuracy"]["censoring_time"]
            for s in SEEDS if not paired[s, "Accuracy"]["recovered"])
    return result


def plot(rows, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(3.5, 2.65))
        colors = ("#246b85", "#246b85", "#555555", "#91522b")
        for r in rows:
            i = MEASURES.index(r["measure"])
            y = 3-i + (r["seed"]-4.5)*0.064
            if r["recovered"]:
                ax.plot(r["recovery_time"], y, "o", ms=2.2, color=colors[i], markeredgewidth=0)
            else:
                x = r["censoring_time"]
                ax.annotate("", xy=(x+530, y), xytext=(x, y),
                            arrowprops=dict(arrowstyle="->", color=colors[i], lw=0.75,
                                            shrinkA=0, shrinkB=0, mutation_scale=5))
        ax.axvline(10000, color="0.65", linestyle=":", lw=0.7, zorder=0)
        ax.text(9800, 2.63, "Follow-up ends", ha="right", fontsize=6)
        ax.text(9700, 1.05, "10 censored", ha="right", fontsize=6.5)
        ax.text(9700, 0.43, "7 censored", ha="right", fontsize=6.5)
        ax.set(yticks=[3, 2, 1, 0], yticklabels=MEASURES, ylim=(-0.5, 3.5),
               xlim=(-220, 10900), xlabel="Samples after drift",
               xticks=[0, 2500, 5000, 7500, 10000])
        ax.tick_params(axis="both", length=2, labelsize=7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        legend = [Line2D([], [], color="0.25", marker="o", linestyle="None", ms=3,
                         label="Observed recovery"),
                  Line2D([], [], color="0.25", marker=r"$\rightarrow$", linestyle="None", ms=9,
                         label="Right-censored")]
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.54, 0.99),
                   ncol=2, frameon=False, fontsize=6.5, columnspacing=1)
        fig.subplots_adjust(left=0.19, right=0.97, bottom=0.19, top=0.85)
        fig.savefig(outdir / "figure3_recovery.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(outdir / "figure3_recovery.png", dpi=600, metadata={"Software": "WF1 Figure 3"})
        plt.close(fig)


def run(root=ROOT, outdir=None):
    outdir = outdir or root / "wf1_adaptation"
    try:
        rows, drops, inputs = load_data(root)
        check_reference(rows)
        summary = summarize(rows, drops)
        summary["accuracy_drop_by_seed"] = drops
        # Sources hashed for traceability; all inputs are read-only.
        summary["input_sha256"] = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in inputs}
        outdir.mkdir(parents=True, exist_ok=True)
        with (outdir / "recovery_by_seed.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        plot(rows, outdir)
        return summary
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Malformed recovery input: {exc}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()
    try:
        result = run(args.root.resolve(), args.outdir)
    except ValueError as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    print(json.dumps({k: v for k, v in result.items() if k != "input_sha256"}, indent=2))
