"""Independently audit the saved point-7 predictions and rule lifecycle logs."""

import argparse
import csv
import gzip
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def confusion_f1(rows):
    matrix = np.zeros((2, 2), dtype=int)
    for row in rows:
        matrix[int(row["actual"]), int(row["prediction"])] += 1
    scores = []
    for c in range(2):
        denominator = int(matrix[c].sum() + matrix[:, c].sum())
        scores.append(2 * int(matrix[c, c]) / denominator if denominator else 0.0)
    return sum(scores) / 2


def verify(out, published_path):
    report = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    published = json.loads(published_path.read_text(encoding="utf-8"))
    verified = []
    archive_path = out / "local_details.zip"

    def read_rows(folder, name):
        path = folder / name
        if path.exists():
            data = path.read_bytes()
        elif archive_path.exists():
            with zipfile.ZipFile(archive_path) as archive:
                data = archive.read(f"{folder.name}/{name}")
        else:
            raise FileNotFoundError("Independent audit requires local_details.zip or logs from --details")
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    for case in report["runs"]:
        limit = case["max_rules"]
        name = f'{case["scenario"]}_seed{case["seed"]}_limit{limit if limit is not None else "none"}'
        folder = out / name
        samples = read_rows(folder, "samples.csv.gz")
        events = read_rows(folder, "events.csv")
        assert len(samples) == case["samples"]
        assert abs(confusion_f1(samples) - case["global_macro_f1"]) < 1e-12
        counts = Counter(row["event"] for row in events)
        for kind, count in counts.items():
            assert case["events"][kind] == count
        by_sample = defaultdict(list)
        for event in events:
            by_sample[int(event["sample"])].append(event)
        active, births, immediate = set(), {}, 0
        for index, row in enumerate(samples, 1):
            assert int(row["sample"]) == index
            for event in by_sample[index]:
                rid = int(event["rule_id"])
                if event["event"] == "create":
                    assert rid not in births
                    births[rid] = index
                    active.add(rid)
                elif event["event"] in ("evict", "absorbed"):
                    active.remove(rid)
                    immediate += int(event["event"] == "evict" and births[rid] == index)
            assert len(active) == int(row["rules_after_update"])
            assert limit is None or len(active) <= limit
        assert len(active) == case["final_rules"]
        assert immediate == case["events"].get("immediate_eviction", 0)
        assert counts["evict"] - immediate == case["resident_evictions"]
        for phase in case["phases"]:
            selected = samples[phase["first_sample"] - 1:phase["last_sample"]]
            assert abs(confusion_f1(selected) - phase["macro_f1"]) < 1e-12
        # The original point-6 report supplies a separate published reference.
        match = None
        if limit in (5, None):
            budget = "five" if limit == 5 else "none"
            reference = next(r for r in published["runs"] if r["scenario"] == case["scenario"]
                             and r["seed"] == case["seed"] and r["budget"] == budget)
            match = (reference["samples"] == case["samples"]
                     and reference["final_rules"] == case["final_rules"]
                     and abs(reference["global_macro_f1"] - case["global_macro_f1"]) < 1e-12)
            if not report["quick"]:
                assert match, f"Published point-6 reference differs: {name}"
        verified.append(dict(case=name, samples=len(samples), published_point6_match=match))
    for scenario in report["scenarios"]:
        for seed in report["seeds"]:
            paired = [r for r in report["runs"] if r["scenario"] == scenario and r["seed"] == seed]
            assert len(paired) == 4 and len({r["data_sha256"] for r in paired}) == 1
    result = dict(passed=True, runs_verified=len(verified),
                  observations_verified=sum(r["samples"] for r in verified),
                  published_point6_matches=sum(r["published_point6_match"] is True for r in verified),
                  checks=["F1 from independent 2x2 confusion matrix", "phase F1", "event ID replay per sample",
                          "budget after every update", "immediate/resident eviction accounting",
                          "paired stream hashes", "published point-6 F1 and final rule counts"],
                  runs=verified)
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output", type=Path, default=root / "results/7_rule_budget/full")
    args = parser.parse_args()
    result = verify(args.output, root / "results/6_recurring_drift/summary.json")
    print({k: v for k, v in result.items() if k != "runs"})
