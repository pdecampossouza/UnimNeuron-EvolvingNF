"""WF0 · Reproduzir o resultado publicado do Agrawal a N = 20 000 (exp_stream_summary.tex, ENF_Unim_Safe).
Correr da raiz do repositório:  python repro_agrawal_20k.py
Publicado: Agrawal_synth 0.673 / 0.669 / 5 regras;  ConceptDrift_Agrawal 0.672 / 0.673 / 5 regras."""
import os, sys, csv, numpy as np
sys.path.insert(0, os.getcwd()); os.environ.setdefault("TQDM_DISABLE", "1")
import exp_sota_comparison as E
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe as M

PUBLISHED = {"Agrawal_synth": (0.673, 0.669, 5), "ConceptDrift_Agrawal": (0.672, 0.673, 5)}
ok = True
rows = []
for name, (pf, pm, pr) in PUBLISHED.items():
    X_raw, y, _ = E.load_stream_to_numpy(E.DATASETS_ALL[name], n_max=20000)
    X, _, _ = E.min_max_scale(X_raw)            # mesma escala (offline) da execução publicada
    m = M(n_features=X.shape[1], n_classes=len(np.unique(y)), max_rules=5, safe_threshold=0.07,
          min_firing_for_update=0.05, tau_merge=0.62, drift_sensitivity=0.35)
    r = E.prequential_nf_generic(m, X, y, desc=name)
    acc = np.asarray(r["accuracy"], float)
    good = round(acc[-1], 3) == pf and round(acc.mean(), 3) == pm and r["n_rules_final"] == pr
    ok &= good
    rows.append(dict(dataset=name, n=len(y), published_final=pf, published_mean=pm, published_rules=pr,
                     ours_final=round(float(acc[-1]), 5), ours_mean=round(float(acc.mean()), 5), ours_rules=int(r['n_rules_final']),
                     majority_rate=round(float(np.bincount(y).max() / len(y)), 5), matches=good))
    print(f"{name:22s} N={len(y)} final={acc[-1]:.5f} mean={acc.mean():.5f} regras={r['n_rules_final']} | publicado {pf}/{pm}/{pr} | {'OK' if good else 'DIFERENTE'}")
os.makedirs("wf4_baseline_q4/results_protocol", exist_ok=True)
with open("wf4_baseline_q4/results_protocol/repro_agrawal.csv", "w", newline="") as f:      # lido pelo make_numbers.py
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
sys.exit(0 if ok else 1)