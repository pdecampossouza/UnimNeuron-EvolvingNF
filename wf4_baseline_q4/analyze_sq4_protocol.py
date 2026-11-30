"""Análise do SQ4 nas streams do protocolo: gate de 5 pp, Wilcoxon emparelhado por seed, r_rb, Holm por família."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon

PATH = sys.argv[1] if len(sys.argv) > 1 else "results_wf0/sq4_protocol_runs.csv"
GATE_PP = 5.0                                   # PROTOCOL §7: open tem de bater a maioria por >= 5 pp
df = pd.read_csv(PATH)
piv = df.pivot_table(index=["stream", "seed"], columns="variant", values="acc").dropna()
meta = df.drop_duplicates(["stream", "seed"]).set_index(["stream", "seed"])[["majority_rate", "majority_prequential", "nochange"]]


def rrb(d):
    d = d[d != 0]
    if len(d) < 5: return np.nan
    r = pd.Series(np.abs(d)).rank().to_numpy()
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


rows = []
for comp in ("SHUFFLED_W", "NO_W"):
    fam = []
    for s in sorted(piv.index.get_level_values(0).unique()):
        sub = piv.loc[s]
        if len(sub) < 2: continue
        d = (sub["FULL"] - sub[comp]).to_numpy()
        nz = int((d != 0).sum())
        p = wilcoxon(d, zero_method="wilcox", method="auto").pvalue if nz > 0 else 1.0
        m = meta.loc[s]
        gate = 100 * (sub["FULL"].mean() - m["majority_rate"].mean())
        fam.append(dict(comparison=f"FULL vs {comp}", stream=s, n_seeds=len(sub),
                        full=100 * sub["FULL"].mean(), other=100 * sub[comp].mean(),
                        delta_pp=100 * d.mean(), sd_delta_pp=100 * d.std(ddof=1) if len(d) > 1 else np.nan,
                        n_nonzero=nz, p_raw=p, r_rb=rrb(d),
                        majority=100 * m["majority_rate"].mean(), nochange=100 * m["nochange"].mean(),
                        gate_margin_pp=gate, passes_gate=bool(gate >= GATE_PP)))
    if fam:
        adj = holm([f["p_raw"] for f in fam])
        for f, a in zip(fam, adj): f["p_holm"] = a
        rows += fam
out = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.round(3).to_string(index=False))
out.to_csv(PATH.replace("_runs.csv", "_stats.csv"), index=False)
