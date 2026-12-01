"""WF0 · Rerun SQ4 nas streams do PROTOCOLO (S1 abrupta, S2 gradual, S3 estacionária, todas Gaussianas).

FULL / SHUFFLED_W / NO_W, variante `open` (max_rules=None, resto igual a `ref`), seeds 0-9, N=20 000.
Correr a partir da raiz do repositório:  python rerun_sq4_protocol.py [--out results_wf0/sq4_protocol_runs_v2.csv]
Retoma sozinho: salta (stream, variante, seed) já gravados.
"""
import os, sys, json, time, csv, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.getcwd())
from relevance.streams import build_stream
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from wf4_baseline_q4.wrappers import AblationWeightWrapper, attach_rule_event_counter

STREAMS = {"S1": "s1_gauss_abrupt", "S2": "s2_gauss_gradual", "S3": "s3_gauss_stationary"}
VARIANTS = ["FULL", "SHUFFLED_W", "NO_W"]
FIELDS = ["stream", "variant", "seed", "n", "acc", "majority_rate", "majority_prequential", "nochange",
          "rules_final", "rules_created", "ms_per_sample", "split", "acc_pre", "acc_post"]


def run_one(cfg, ds, variant, seed):
    st = build_stream(cfg["stream"], seed=seed)
    X, y = st.X, st.y.astype(int)
    n, d = X.shape
    params = dict(cfg["variants"]["open"])            # max_rules=None, tau_merge=0.62, kwargs ignorados mantidos
    base = attach_rule_event_counter(EvolvingNeuroFuzzyUnimSafe(n_features=d, n_classes=2, **params))
    model = AblationWeightWrapper(base, mode=variant, seed=seed)
    yhat = np.zeros(n, int)
    t0 = time.perf_counter()
    for t in range(n):                                # prever primeiro, treinar depois; t=0 prevê a classe 0
        yhat[t] = 0 if t == 0 else int(model.predict(X[t:t + 1])[0])
        model.partial_fit(X[t:t + 1], y[t:t + 1])
    ms = 1000 * (time.perf_counter() - t0) / n
    cnt = np.zeros(2); maj = np.zeros(n, int)
    for t in range(n):
        maj[t] = int(np.argmax(cnt)) if t else 0; cnt[y[t]] += 1
    nc = np.concatenate([[0], y[:-1]])
    # antes/depois do drift (S1, S2: primeiro ponto de drift; S3 estacionária: metades)
    dps = list(getattr(st, "drift_points", []) or [])
    split = int(dps[0]) if dps else n // 2
    ok = (yhat == y)
    return dict(stream=ds, variant=variant, seed=seed, n=n, acc=float((yhat == y).mean()),
                split=split, acc_pre=float(ok[:split].mean()), acc_post=float(ok[split:].mean()),
                majority_rate=float(np.bincount(y).max() / n), majority_prequential=float((maj == y).mean()),
                nochange=float((nc == y).mean()), rules_final=int(model.n_rules_),
                rules_created=int(model.rules_created_exact), ms_per_sample=round(ms, 3))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_wf0/sq4_protocol_runs_v2.csv")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--workers", type=int, default=1, help="processos em paralelo (cada corrida ~1 min)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(r["stream"], r["variant"], int(r["seed"])) for r in csv.DictReader(f)}
    new = not os.path.exists(a.out)
    cfgs = {k: json.load(open(f"configs/protocol/{v}.json")) for k, v in STREAMS.items()}
    todo = [(ds, v, seed) for seed in a.seeds for ds in STREAMS for v in VARIANTS if (ds, v, seed) not in done]
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        def emit(r):
            w.writerow(r); f.flush()
            print(f"seed {r['seed']} {r['stream']} {r['variant']}: acc={r['acc']:.4f} maj={r['majority_rate']:.4f} rules={r['rules_final']} {r['ms_per_sample']}ms", flush=True)
        if a.workers <= 1:
            for ds, v, seed in todo: emit(run_one(cfgs[ds], ds, v, seed))
        else:
            with ProcessPoolExecutor(a.workers) as ex:
                futs = [ex.submit(run_one, cfgs[ds], ds, v, seed) for ds, v, seed in todo]
                for fu in as_completed(futs): emit(fu.result())

if __name__ == "__main__":
    main()