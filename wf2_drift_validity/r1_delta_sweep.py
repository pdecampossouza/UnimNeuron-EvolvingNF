#!/usr/bin/env python
"""R1 ranking recovery on S1 for several drift strengths (class-mean gap delta), R1 only.

    python wf2_drift_validity/r1_delta_sweep.py

R1 depends only on the data (PROTOCOL §2): it is the model's FeatureSeparabilityBuffer over the last 200
labelled samples, refreshed when K % 50 == 0. So it is recomputed here from the stream with the model's own
class, without training the model. delta = 0.3 must reproduce the saved S1 recoveries exactly (checked below).
Added 2 Dec 2026, after the SQ2 results were known (descriptive, PROTOCOL §14). Writes
results_wf2/sq2_delta_sweep.csv (one row per delta and seed; seed = -1 is the mean, recovery in samples).
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ENF_UnimNeuron_Safe import FeatureSeparabilityBuffer
from relevance.streams import build_stream
from relevance.metrics import topk_precision
from relevance.recovery import ranking_recovery

CFG = json.loads((ROOT / "configs/protocol/s1_gauss_abrupt.json").read_text())
DELTAS = (0.1, 0.2, 0.3, 0.4, 0.5)
OUT = ROOT / "results_wf2/sq2_delta_sweep.csv"


def r1_recovery(delta, seed):
    scfg = dict(CFG["stream"], delta=delta)
    st = build_stream(scfg, seed)
    buf = FeatureSeparabilityBuffer(st.X.shape[1], 200)
    w = np.ones(st.X.shape[1]) / st.X.shape[1]
    t_list, prec = [], []
    for i, (x, y) in enumerate(zip(st.X, st.y)):
        buf.add(x, int(y))
        K = i + 1
        if K % 50 == 0:
            w = buf.compute_feature_weights()
            t_list.append(K)
            prec.append(topk_precision(w, st.truth[K - 1], 3))
    r = ranking_recovery(np.array(t_list), np.array(prec), drift_end=scfg["drift_at"], threshold=1.0, consecutive=3)
    return r["recovery"]


def main():
    rows = []
    for d in DELTAS:
        rec = [r1_recovery(d, s) for s in range(10)]
        rows += [dict(delta=d, seed=s, recovery=v) for s, v in enumerate(rec)]
        ok = [v for v in rec if v == v]
        rows.append(dict(delta=d, seed=-1, recovery=float(np.mean(ok)) if ok else float("nan"),
                         sd=float(np.std(ok, ddof=1)) if len(ok) > 1 else float("nan"), recovered=len(ok)))
        print(f"delta {d}: {np.mean(ok):.0f} ± {np.std(ok, ddof=1):.0f} samples, {len(ok)}/10 recovered")
    saved = [json.loads((ROOT / f"results_wf2/s1_gauss_abrupt/open/seed_{s}/metrics.json").read_text())["recovery/G/drift1"]
             for s in range(10)]
    mine = [r["recovery"] for r in rows if r["delta"] == 0.3 and r["seed"] >= 0]
    assert mine == saved, f"delta 0.3 does not reproduce the saved S1 recoveries: {mine} vs {saved}"
    print("delta 0.3 reproduces the saved S1 R1 recoveries in 10/10 seeds")
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["delta", "seed", "recovery", "sd", "recovered"])
        wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
