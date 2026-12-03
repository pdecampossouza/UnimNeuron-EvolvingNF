#!/usr/bin/env python
"""Export two fuzzy rules of S1 `open`, seed 0, before and after the drift (Interpretability paragraph).

    python wf2_drift_validity/export_rule_example.py        # about 1-2 minutes

Reruns the saved WF2 run (same stream, same `open` settings, same predict-then-learn loop as
run_relevance.run_one, rule IDs from relevance.extract.RuleTracker) and, right after partial_fit at
t = 10,000 and t = 20,000, writes each rule as it is stored: centre, width sigma, stored feature weights w,
support and class probabilities. The model is only read. Checks that the stored w and support of every exported
rule equal the saved per_rule.csv (so this is the same run), then writes
results_wf2/statistics/s1_rule_export.csv and prints the rules as IF-THEN text.
Added 2 Dec 2026 (descriptive, after the results were known; PROTOCOL §14).
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from relevance.streams import build_stream
from relevance.extract import RuleTracker

SEED, UIDS, TIMES = 0, (51, 75), (10000, 20000)
CFG = json.loads((ROOT / "configs/protocol/s1_gauss_abrupt.json").read_text())
SAVED = ROOT / f"results_wf2/s1_gauss_abrupt/open/seed_{SEED}/per_rule.csv"
OUT = ROOT / "results_wf2/statistics/s1_rule_export.csv"


def main():
    st = build_stream(CFG["stream"], SEED)
    d = st.X.shape[1]
    model = EvolvingNeuroFuzzyUnimSafe(n_features=d, n_classes=2, **CFG["variants"]["open"])
    tr = RuleTracker()
    out = []
    for t in range(st.X.shape[0]):
        if t > 0:
            model.predict(st.X[t:t + 1])          # predict first (does not change the model)
        model.partial_fit(st.X[t:t + 1], np.array([int(st.y[t])]))
        tr.observe(model, t)
        if t + 1 in TIMES:
            for r in model.rules:
                u = tr.uid(r)
                if u in UIDS:
                    out.append(dict(t=t + 1, uid=u, birth_t=tr.birth[u], support=int(r.support), sigma=float(r.sigma),
                                    p_class1=float(r.class_probs()[1]),
                                    **{f"c{j}": float(r.center[j]) for j in range(d)},
                                    **{f"w{j}": float(r.w[j]) for j in range(d)}))
    with open(SAVED, newline="") as f:
        saved = {(int(r["t"]), int(r["uid"])): r for r in csv.DictReader(f)}
    for o in out:
        s = saved[(o["t"], o["uid"])]
        assert int(float(s["support"])) == o["support"] and int(s["birth_t"]) == o["birth_t"], (o, s)
        assert np.allclose([float(s[f"w{j}"]) for j in range(d)], [o[f"w{j}"] for j in range(d)]), o["uid"]
    print(f"{len(out)} rule snapshots match the saved per_rule.csv (support, birth, w)")
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
    for o in out:
        terms = " AND ".join(f"x{j}~{o[f'c{j}']:.2f}[w={o[f'w{j}']:.2f}]" for j in range(d))
        print(f"t={o['t']} rule {o['uid']} (born {o['birth_t']}, support {o['support']}, sigma {o['sigma']:.3f}): "
              f"IF {terms} THEN P(y=1) = {o['p_class1']:.2f}")


if __name__ == "__main__":
    main()
