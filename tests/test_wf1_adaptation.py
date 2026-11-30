"""Small synthetic input checks plus reconciliation with the saved experiment evidence."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from wf1_adaptation.figure3_recovery import (
    ROOT, MEASURES, check_reference, load_data, observation, read_csv, run, summarize,
)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def source(tmp_path):
    """Only tiny JSON/CSV files, no models, checkpoints or expensive experiments."""
    config = json.loads((ROOT / "configs/protocol/s1_gauss_abrupt.json").read_text())
    target = tmp_path / "configs/protocol/s1_gauss_abrupt.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(config))
    rows = []
    for seed in range(10):
        folder = tmp_path / f"results_wf2/s1_gauss_abrupt/open/seed_{seed}"
        folder.mkdir(parents=True)
        stream = dict(config["stream"], seed=seed)
        stream["family"] = stream.pop("type")
        meta = dict(config_name=config["name"], variant="open", seed=seed, stream=stream,
                    n=20000, d=10, drift_points=[10000], drift_widths=[0],
                    model_params=config["variants"]["open"])
        (folder / "meta.json").write_text(json.dumps(meta))
        metrics = {"recovery/G/drift1": 150, "recovered/G/drift1": 1,
                   "recovery_censored/G/drift1": 150, "acc/drop/drift1": 0.1,
                   "acc/recovery/drift1": float("nan"), "acc/recovered/drift1": 0,
                   "acc/recovery_censored/drift1": 10000}
        (folder / "metrics.json").write_text(json.dumps(metrics))
        for method, recovery in (("R1", 150), ("R3_mean", 200+50*seed), ("R4", None)):
            rows.append(dict(stream=config["name"], variant="open", seed=seed, method=method,
                             recovery="nan" if recovery is None else recovery,
                             recovered=recovery is not None,
                             censored_time=10000 if recovery is None else recovery))
    write_csv(tmp_path / "wf3_relevance/evidence/ranking_recovery.csv", rows)
    return tmp_path


def test_saved_evidence_counts_and_reference():
    rows, drops, _ = load_data()
    check_reference(rows)
    assert len(rows) == 40
    assert len({(r["seed"], r["measure"]) for r in rows}) == 40
    for seed in range(10):
        assert {r["measure"] for r in rows if r["seed"] == seed} == set(MEASURES)
    summary = summarize(rows, drops)
    assert summary["R1"]["observed_recovery"]["mean"] == 145
    assert summary["R3"]["observed_recovery"]["mean"] == 2635
    assert (summary["Accuracy"]["recovered"], summary["Accuracy"]["censored"]) == (3, 7)
    assert (summary["R4"]["recovered"], summary["R4"]["censored"]) == (0, 10)
    assert summary["accuracy_recovered_seeds"] == [3, 6, 9]
    assert summary["Accuracy"]["observed_recovery"]["mean"] == 9300
    assert summary["R4"]["observed_recovery"] == dict(mean=None, sd=None)
    for measure in ("R1", "R3"):
        assert summary[f"{measure}_before_observed_accuracy"]
        assert summary[f"{measure}_before_accuracy_censoring"]


def test_independent_wf2_checkpoint_recomputation():
    """Recompute from saved checkpoints without the production recovery/precision helpers."""
    rows, drops, _ = load_data()
    paired = {(r["seed"], r["measure"]): r for r in rows}

    def first_three(times, valid):
        for i in range(len(valid)-2):
            if all(valid[i:i+3]):
                return float(times[i]-10000)
        return None

    for seed in range(10):
        with np.load(ROOT / f"results_wf2/s1_gauss_abrupt/open/seed_{seed}/checkpoints.npz") as arr:
            t, weights, acc = arr["t"], arr["G"], arr["acc_win"]
            assert np.array_equal(t, np.arange(50, 20001, 50))
            post = t > 10000
            # Full precision requires all true features to outrank every irrelevant feature.
            valid = weights[:, [5, 6, 7]].min(axis=1) > weights[:, [0, 1, 2, 3, 4, 8, 9]].max(axis=1)
            assert first_three(t[post], valid[post]) == paired[seed, "R1"]["recovery_time"]
            pre = np.mean(acc[(t > 9000) & (t <= 10000)])
            times, values = t[post], acc[post]
            trough = int(np.argmin(values[times <= 11000]))
            assert drops[seed] == pytest.approx(pre-values[trough])
            assert first_three(times[trough:], values[trough:] >= pre-0.02) == paired[seed, "Accuracy"]["recovery_time"]


def test_seed_alignment_ignores_csv_order(source):
    before = load_data(source)
    path = source / "wf3_relevance/evidence/ranking_recovery.csv"
    write_csv(path, list(reversed(read_csv(path))))
    after = load_data(source)
    assert before == after
    assert [r["recovery_time"] for r in after[0] if r["measure"] == "R3"] == list(range(200, 700, 50))


@pytest.mark.parametrize("fault", ["missing_seed", "duplicate", "missing_method", "invalid_seed",
                                  "bad_flag", "bad_number", "missing_column", "r1_mismatch"])
def test_bad_csv_fails(source, fault):
    path = source / "wf3_relevance/evidence/ranking_recovery.csv"
    rows = read_csv(path)
    if fault == "missing_seed":
        rows = [r for r in rows if r["seed"] != "2"]
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "missing_method":
        rows.pop()
    elif fault == "invalid_seed":
        rows[0]["seed"] = "banana"
    elif fault == "bad_flag":
        rows[0]["recovered"] = "maybe"
    elif fault == "bad_number":
        rows[0]["recovery"] = "broken"
    elif fault == "missing_column":
        for row in rows:
            del row["recovery"]
    elif fault == "r1_mismatch":
        rows[0].update(recovery="200", censored_time="200")
    write_csv(path, rows)
    with pytest.raises(ValueError):
        load_data(source)


@pytest.mark.parametrize("fault", ["anchor", "width", "stream", "variant", "seed", "model", "missing_metric", "bad_json", "missing_file"])
def test_bad_wf2_fails(source, fault):
    folder = source / "results_wf2/s1_gauss_abrupt/open/seed_2"
    path = folder / "meta.json"
    meta = json.loads(path.read_text())
    if fault == "anchor":
        meta["drift_points"] = [9999]
    elif fault == "width":
        meta["drift_widths"] = [500]
    elif fault == "stream":
        meta["stream"]["rel_after"] = [1, 2, 3]
    elif fault == "variant":
        meta["variant"] = "ref"
    elif fault == "seed":
        meta["seed"] = 3
    elif fault == "model":
        meta["model_params"]["max_rules"] = 5
    elif fault == "missing_metric":
        (folder / "metrics.json").write_text("{}")
    elif fault == "bad_json":
        (folder / "metrics.json").write_text("{")
    elif fault == "missing_file":
        (folder / "metrics.json").unlink()
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_data(source)


def test_protocol_anchor_change_fails(source):
    path = source / "configs/protocol/s1_gauss_abrupt.json"
    config = json.loads(path.read_text())
    config["stream"]["drift_at"] = 9999
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="drift anchor"):
        load_data(source)


def test_missing_seed_directory_fails(source):
    folder = source / "results_wf2/s1_gauss_abrupt/open/seed_0"
    for path in folder.iterdir():
        path.unlink()
    folder.rmdir()
    with pytest.raises(ValueError, match="exactly seeds"):
        load_data(source)


@pytest.mark.parametrize("recovery,recovered,limit", [
    (float("nan"), True, 10000), (150, False, 10000),
    (float("inf"), True, 10000), (-50, True, -50),
    (float("nan"), False, 9950), (151, True, 151),
])
def test_invalid_observations(recovery, recovered, limit):
    with pytest.raises(ValueError):
        observation(0, "R4", recovery, recovered, limit, 10000, 50)


def test_deterministic_exports_and_missing_csv_times(tmp_path):
    run(outdir=tmp_path)
    first = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    run(outdir=tmp_path)
    assert first == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    rows = read_csv(tmp_path / "recovery_by_seed.csv")
    assert len(rows) == 40
    assert sum(r["recovery_time"] == "" for r in rows) == 17
    assert all(r["censoring_time"] == "" for r in rows if r["recovered"] == "True")
