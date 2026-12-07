"""Gera os dois ficheiros que o make_numbers.py (paper) le para o SQ4:
  wf4_baseline_q4/results_protocol/sq4_summary.csv   (stream, mode, acc_mean_pct, majority_pct, full_margin_pp)
  wf4_baseline_q4/results_protocol/sq4_tests.csv     (stream, comparison, part, loss_*, ci_*, seeds_full_higher, p_holm, ...)
  wf4_baseline_q4/results_protocol/trivial.csv       (stream, seed, majority, majority_prequential, nochange)

Entrada: results_wf0/sq4_protocol_runs_v2.csv (10 sementes, com acc_pre/acc_post).  Correr da raiz do repositorio:
    python wf4_baseline_q4/make_sq4_protocol.py [runs.csv]
part = whole | before | after   (S1, S2: antes/depois do drift; S3: primeira/segunda metade)
loss = FULL - variante, em pontos percentuais; IC 95% t de Student sobre as 10 diferencas por semente;
p = Wilcoxon bilateral emparelhado por semente, com Holm sobre as 3 streams (por comparacao e parte)."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, t as tdist

PATH = sys.argv[1] if len(sys.argv) > 1 else "results_wf0/sq4_protocol_runs_v2.csv"
OUT = "wf4_baseline_q4/results_protocol"
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(PATH)
streams = sorted(df.stream.unique()); modes = ["FULL", "SHUFFLED_W", "NO_W"]
assert df.groupby(["stream", "variant"]).seed.nunique().eq(10).all(), "esperadas 10 sementes por stream e variante"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def rrb(d):
    d = d[d != 0]
    if len(d) < 5: return np.nan
    r = pd.Series(np.abs(d)).rank().to_numpy(); wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


# ---- sumario
rows = []
for s in streams:
    maj = 100 * df[(df.stream == s) & (df.variant == "FULL")].majority_rate.mean()
    for m in modes:
        a = 100 * df[(df.stream == s) & (df.variant == m)].acc.mean()
        rows.append(dict(stream=s, mode=m, acc_mean_pct=a, majority_pct=maj, full_margin_pp=a - maj))
pd.DataFrame(rows).to_csv(f"{OUT}/sq4_summary.csv", index=False)

# ---- baselines triviais por semente (majority = fracao em [0,1], como o make_numbers.py espera)
triv = df[df.variant == "FULL"][["stream", "seed", "majority_rate", "majority_prequential", "nochange"]].rename(
    columns={"majority_rate": "majority"}).sort_values(["stream", "seed"])
triv.to_csv(f"{OUT}/trivial.csv", index=False)

# ---- testes
col = {"whole": "acc", "before": "acc_pre", "after": "acc_post"}
rows = []
for mode in ("SHUFFLED_W", "NO_W"):
    for part, c in col.items():
        fam = []
        for s in streams:
            f = df[(df.stream == s) & (df.variant == "FULL")].set_index("seed")[c]
            o = df[(df.stream == s) & (df.variant == mode)].set_index("seed")[c]
            d = 100 * (f - o.loc[f.index]).to_numpy()
            n = len(d); sd = d.std(ddof=1); half = tdist.ppf(0.975, n - 1) * sd / np.sqrt(n)
            nz = int((d != 0).sum())
            p = wilcoxon(d, zero_method="wilcox", method="auto").pvalue if nz else 1.0
            fam.append(dict(stream=s, comparison=f"FULL - {mode}", part=part, n_seeds=n, loss_mean_pp=d.mean(),
                            loss_sd_pp=sd, ci_lo_pp=d.mean() - half, ci_hi_pp=d.mean() + half,
                            seeds_full_higher=int((d > 0).sum()), n_nonzero=nz, p_raw=p, r_rb=rrb(d)))
        for r, a in zip(fam, holm([r["p_raw"] for r in fam])): r["p_holm"] = a
        rows += fam
t = pd.DataFrame(rows); t.to_csv(f"{OUT}/sq4_tests.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.read_csv(f"{OUT}/sq4_summary.csv").round(3).to_string(index=False)); print()
print(t.round(3).to_string(index=False))
