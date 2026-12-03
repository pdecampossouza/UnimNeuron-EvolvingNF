#!/usr/bin/env python
"""S1 `open`: why the stored rule weights (R4) stay outdated after the drift, and how much accuracy stays lost.

    python wf2_drift_validity/s1_rule_support.py

Reads the saved WF2 runs only (results_wf2/s1_gauss_abrupt/open/seed_*/{per_rule.csv, checkpoints.npz});
nothing is retrained. Added 2 Dec 2026 for the Interpretability and Discussion text, after the results were
known (descriptive, PROTOCOL §14). Writes
- results_wf2/statistics/s1_open_support.csv : per seed (seed = -1: mean, and SD in *_sd columns)
    rules_end, rules_born_after   rules alive at 20,000 and how many were born after the drift (10,000)
    support_share_after           share of the total support held by those rules at 20,000
    support_share_after_10500     same, 500 samples after the drift
    acc_ref                       mean 500-sample window accuracy over (9,000, 10,000] (PROTOCOL §10 reference)
    gap_last1000 / gap_last5000   acc_ref minus mean window accuracy over the last 1,000 / 5,000 samples
    acc_ok_checkpoints            post-drift checkpoints with window accuracy >= acc_ref - 0.02
- results_wf2/statistics/s1_rule_example.csv : seed 0, the stored weights w of two rules, R1 (G) and R4 (A) at
  10,000 and 20,000 (rule 51: born before the drift; rule 75: the best-supported rule born after it).
Support only grows (ENF_UnimNeuron_Safe.py, `r.support = new_support`), merges never fire, and w is copied
from R1 at birth, so old rules keep both their support and their pre-drift weights.
"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results_wf2/s1_gauss_abrupt/open"
OUT = ROOT / "results_wf2/statistics"
DRIFT, D = 10000, 10


def per_rule(seed):
    with open(RUN / f"seed_{seed}/per_rule.csv", newline="") as f:
        return list(csv.DictReader(f))


def share_after(R, t):
    L = [r for r in R if int(r["t"]) == t]
    tot = sum(float(r["support"]) for r in L)
    new = [r for r in L if int(r["birth_t"]) > DRIFT]
    return len(L), len(new), sum(float(r["support"]) for r in new) / tot


def main():
    rows = []
    for s in range(10):
        R = per_rule(s)
        n_end, n_new, sh = share_after(R, 20000)
        sh5 = share_after(R, 10500)[2]
        d = np.load(RUN / f"seed_{s}/checkpoints.npz")
        t, a = d["t"], d["acc_win"]
        ref = a[(t > 9000) & (t <= 10000)].mean()
        rows.append(dict(seed=s, rules_end=n_end, rules_born_after=n_new, support_share_after=sh,
                         support_share_after_10500=sh5, acc_ref=ref,
                         gap_last1000=ref - a[t > 19000].mean(), gap_last5000=ref - a[t > 15000].mean(),
                         acc_ok_checkpoints=int(((a >= ref - 0.02) & (t > DRIFT)).sum())))
    keys = [k for k in rows[0] if k != "seed"]
    mean = dict(seed=-1, **{k: float(np.mean([r[k] for r in rows])) for k in keys},
                **{k + "_sd": float(np.std([r[k] for r in rows], ddof=1)) for k in keys})
    fields = ["seed"] + keys + [k + "_sd" for k in keys]
    with open(OUT / "s1_open_support.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows + [mean])
    print({k: round(mean[k], 3) for k in keys})

    R = per_rule(0)
    d = np.load(RUN / "seed_0/checkpoints.npz")
    ex = []
    for t in (10000, 20000):
        G = d["G"][d["t"] == t][0]
        ex.append(dict(t=t, what="R1 (global window)", uid="", birth_t="", support="",
                       **{f"x{j}": round(float(G[j]), 3) for j in range(D)}))
        A = d["A"][d["t"] == t][0]
        ex.append(dict(t=t, what="R4 (support-weighted mean of w)", uid="", birth_t="", support="",
                       **{f"x{j}": round(float(A[j]), 3) for j in range(D)}))
        for uid in ("51", "75"):
            hit = [r for r in R if r["uid"] == uid and int(r["t"]) == t]
            if hit:
                r = hit[0]
                ex.append(dict(t=t, what="stored rule weights w", uid=uid, birth_t=r["birth_t"], support=r["support"],
                               **{f"x{j}": round(float(r[f"w{j}"]), 3) for j in range(D)}))
    with open(OUT / "s1_rule_example.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ex[0])); w.writeheader(); w.writerows(ex)
    for e in ex: print(e)


if __name__ == "__main__":
    main()
