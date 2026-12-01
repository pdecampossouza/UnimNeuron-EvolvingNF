#!/usr/bin/env python
"""S6 noise sweep (added 1 Dec 2026): how close must the copy be for R1 to mark it as relevant?

    python -m wf2_drift_validity.s6_noise_sweep

S6 adds x10 = clip(x0 + N(0, sd), 0, 1) to S1. The protocol run uses sd = 0.02. This script repeats the
S6 check for sd in {0, 0.02, 0.06, 0.12, 0.24}, seeds 0-9. R1 does not depend on the model (it is the
model's FeatureSeparabilityBuffer over the last 200 samples, refreshed every 50), so it is recomputed
from the data alone. Only the first half matters (x0, and so its copy, is irrelevant after the drift).
Clean checkpoints as in relevance.analysis: t = 200, 250, ..., 10,000.

Check: at sd = 0.02 the share must equal the protocol run (results_wf2/sq3/s6_copy.csv, first half).
Writes results_wf2/sq3/s6_noise_sweep.csv (one row per sd and seed, plus seed = -1 for the mean).
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ENF_UnimNeuron_Safe import FeatureSeparabilityBuffer
from relevance.metrics import topk_idx, topk_precision
from relevance.streams import build_stream

NOISE_SDS = (0.0, 0.02, 0.06, 0.12, 0.24)
SEEDS = range(10)
OUT = ROOT / "results_wf2" / "sq3" / "s6_noise_sweep.csv"


def first_half_r1(X, y, dp, every=50, window=200):
    buf = FeatureSeparabilityBuffer(n_features=X.shape[1], buffer_size=window)
    out = []
    for t in range(dp):
        buf.add(X[t], int(y[t]))
        if (t + 1) % every == 0 and t + 1 >= window:
            out.append(buf.compute_feature_weights())
    return np.array(out)


def main():
    cfg = json.loads((ROOT / "configs" / "protocol" / "s6_gauss_copy.json").read_text())
    base = cfg["stream"]
    col, src, k = base["d"], base["copy"]["source"], int(cfg["analysis"]["topk"])
    truth = np.zeros(base["d"] + 1); truth[base["rel_before"]] = 1
    rows = []
    for sd in NOISE_SDS:
        for s in SEEDS:
            st = build_stream(dict(base, copy=dict(base["copy"], noise_sd=sd)), s)
            dp = st.drift_points[0]
            G = first_half_r1(st.X, st.y, dp)
            rows.append(dict(noise_sd=sd, seed=s, corr_x0_copy=float(np.corrcoef(st.X[:dp, src], st.X[:dp, col])[0, 1]),
                             copy_in_top3_share=float(np.mean([col in topk_idx(g, k) for g in G])),
                             r1_prec_at_3=float(np.mean([topk_precision(g, truth, k) for g in G])), checkpoints=len(G)))
        sub = [r for r in rows if r["noise_sd"] == sd]
        rows.append(dict(noise_sd=sd, seed=-1, **{key: float(np.mean([r[key] for r in sub]))
                                                    for key in ("corr_x0_copy", "copy_in_top3_share", "r1_prec_at_3", "checkpoints")}))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    saved = [float(r["copy_in_top3_share"]) for r in csv.DictReader(open(ROOT / "results_wf2" / "sq3" / "s6_copy.csv"))
             if r["segment"] == "first half"]
    mine = [r["copy_in_top3_share"] for r in rows if r["noise_sd"] == 0.02 and r["seed"] >= 0]
    assert np.allclose(saved, mine), "sd = 0.02 does not reproduce the protocol S6 run"
    for r in rows:
        if r["seed"] == -1:
            print(f"noise sd {r['noise_sd']:.2f}: corr(x0, copy) {r['corr_x0_copy']:.3f}  copy in R1 top 3 "
                  f"{r['copy_in_top3_share']:.3f}  R1 precision {r['r1_prec_at_3']:.3f}")
    print("sd = 0.02 reproduces results_wf2/sq3/s6_copy.csv exactly. Saved to", OUT)


if __name__ == "__main__":
    main()
