#!/usr/bin/env python
"""SQ4 rerun on the team's protocol streams (PROTOCOL.md §1, §7, §9, §11) -- SENSITIVITY ANALYSIS.

Since 2 Dec the paper's SQ4 numbers come from Diogo's rerun (one derangement per run;
wf4_baseline_q4/rerun_sq4_protocol.py + make_sq4_protocol.py -> results_protocol/). This script, with one
permutation per rule, writes to results_protocol_per_rule/ and is reported as a sensitivity check (PROTOCOL §14).

    python wf4_baseline_q4/sq4_protocol.py --jobs 10          # 90 runs + analysis
    python wf4_baseline_q4/sq4_protocol.py --analyze-only     # rebuild the tables from runs.csv

Why a rerun: WF4's first SQ4 run used Diogo's own S1-S4 (different streams under the same names), a 2 pp
gate and one permutation per run. This script uses:
- Streams: configs/protocol/ S1 (abrupt), S2 (gradual) and S3 (stationary), Gaussian, `open`, seeds 0-9.
- The same prequential loop as run_relevance.run_one: predict first (t == 0 -> class 0), then partial_fit.
  FULL therefore reproduces the saved `open` accuracies of WF2 (S1, S2) and WF3 (S3); see check.csv.
- SHUFFLED_W (§9): every rule gets its own permutation, drawn once when the rule is born, from a separate
  random generator (np.random.default_rng([seed, 4])). The rule keeps its weight values in that order for
  its whole life. The global weights (R1) are not touched. Merges are counted (none happen on these streams).
- NO_W (§9, as exp_ablation.enforce_no_w): every rule's weights are set to 1 after every partial_fit.
- Gate (§7): a stream counts for SQ4 if mean FULL accuracy beats the majority-class rate by >= 5 pp
  (majority rate as in experiments/pilot_learnability.py: max(mean y, 1 - mean y)).
- Statistics (§11): mean ± SD, 95 % bootstrap CI over seeds, paired Wilcoxon + matched-pairs rank-biserial,
  Holm within the primary family (FULL vs SHUFFLED_W on eligible streams) and, separately, within NO_W.
- Before/after split: accuracy before the drift (or transition start) and after it (or transition end).
  S3 has no drift, so its halves are split at 10,000.

The baseline file is never edited; ablations patch the model instance only.
"""
import argparse, csv, datetime, json, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from relevance.streams import build_stream
from relevance.stats import bootstrap_ci, wilcoxon_paired, holm

STREAMS = {"S1": "s1_gauss_abrupt", "S2": "s2_gauss_gradual", "S3": "s3_gauss_stationary"}
MODES = ("FULL", "SHUFFLED_W", "NO_W")
SEEDS = tuple(range(10))
GATE_PP = 5.0
PERM_STREAM = 4            # RNG stream id for SHUFFLED_W; R5 uses 5, data generation uses the bare seed
OUT = Path(__file__).resolve().parent / "results_protocol_per_rule"   # sensitivity run; the paper uses results_protocol/ (make_sq4_protocol.py)


class Ablation:
    """Patches one model instance. FULL leaves it untouched."""

    def __init__(self, model, mode, seed):
        assert mode in MODES, mode
        self.model, self.mode = model, mode
        self.rng = np.random.default_rng([seed, PERM_STREAM])
        self.n_permuted = self.n_merges = 0
        orig_merge = model._maybe_merge_last_rule

        def counted_merge():
            n0 = len(model.rules)
            orig_merge()
            self.n_merges += n0 - len(model.rules)
        model._maybe_merge_last_rule = counted_merge

        if mode == "SHUFFLED_W":
            orig_create = model._create_rule

            def create_shuffled(x, y, sigma):
                before = {id(r) for r in model.rules}
                orig_create(x, y, sigma)
                for r in model.rules:            # the newborn rule (it may have been evicted by a cap)
                    if id(r) not in before:
                        perm = self.rng.permutation(model.n_features)
                        r.w = np.asarray(r.w, dtype=float)[perm].copy()
                        r.sq4_perm = perm
                        self.n_permuted += 1
            model._create_rule = create_shuffled

    def after_fit(self):
        if self.mode == "NO_W":
            for r in self.model.rules:
                r.w = np.ones_like(r.w, dtype=float)


def segments(st, n):
    """(before_end, after_start): before = [0, before_end), after = [after_start, n)."""
    if not st.drift_points:
        return n // 2, n // 2
    dp, w = st.drift_points[0], (st.drift_widths or [0])[0]
    return dp - w // 2, dp + w // 2


def run_stream(stream_cfg, params, seed, mode):
    """One prequential run; returns (correct, model, ablation, stream)."""
    st = build_stream(stream_cfg, seed)
    X, y = st.X, st.y
    n, d = X.shape
    model = EvolvingNeuroFuzzyUnimSafe(n_features=d, n_classes=int(y.max()) + 1, **params)
    ab = Ablation(model, mode, seed)
    correct = np.zeros(n)
    for t in range(n):
        x_t, yt = X[t:t + 1], int(y[t])
        y_hat = 0 if t == 0 else int(np.asarray(model.predict(x_t)).ravel()[0])   # predict first
        correct[t] = float(y_hat == yt)
        model.partial_fit(x_t, np.array([yt]))                                     # then learn
        ab.after_fit()
    return correct, model, ab, st


def run_one(job):
    key, seed, mode = job
    cfg = json.loads((ROOT / "configs" / "protocol" / f"{STREAMS[key]}.json").read_text())
    t0 = time.perf_counter()
    correct, model, ab, st = run_stream(cfg["stream"], cfg["variants"]["open"], seed, mode)
    n = len(correct)
    b_end, a_start = segments(st, n)
    return dict(stream=key, mode=mode, seed=seed, acc=correct.mean(), acc_before=correct[:b_end].mean(),
                acc_after=correct[a_start:].mean(), rules_final=model.n_rules_, merges=ab.n_merges,
                rules_permuted=ab.n_permuted, seconds=round(time.perf_counter() - t0, 1))


def trivial_row(key, seed):
    cfg = json.loads((ROOT / "configs" / "protocol" / f"{STREAMS[key]}.json").read_text())
    st = build_stream(cfg["stream"], seed)
    y = st.y
    no_change = float(np.mean(y[1:] == y[:-1]) * (len(y) - 1) / len(y) + (y[0] == 0) / len(y))
    return dict(stream=key, seed=seed, majority=float(max(np.mean(y), 1 - np.mean(y))), no_change=no_change)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def read_csv(path):
    with open(path) as f:
        return [{k: (float(v) if k not in ("stream", "mode") else v) for k, v in r.items()} for r in csv.DictReader(f)]


def saved_full_acc(key, seed):
    """Saved `open` accuracy from earlier team runs, or None."""
    if key in ("S1", "S2"):
        p = ROOT / "results_wf2" / STREAMS[key] / "open" / f"seed_{seed}" / "metrics.json"
        return json.loads(p.read_text())["acc_final"] if p.exists() else None
    p = ROOT / "wf3_relevance" / "evidence" / "runs.csv"
    for r in csv.DictReader(open(p)):
        if r["stream"] == STREAMS[key] and r["variant"] == "open" and int(r["seed"]) == seed:
            return float(r["accuracy"])
    return None


def acc(rows, key, mode, field="acc"):
    return np.array([r[field] for r in sorted(rows, key=lambda r: r["seed"])
                     if r["stream"] == key and r["mode"] == mode], dtype=float)


def analyze(rows, triv):
    pp = lambda x: 100 * np.asarray(x)
    summary, tests, check = [], [], []
    for key in STREAMS:
        maj = np.array([t["majority"] for t in sorted(triv, key=lambda t: t["seed"]) if t["stream"] == key])
        nch = np.array([t["no_change"] for t in sorted(triv, key=lambda t: t["seed"]) if t["stream"] == key])
        full = acc(rows, key, "FULL")
        margin = pp(full.mean() - maj.mean())
        for mode in MODES:
            a = acc(rows, key, mode)
            lo, hi = bootstrap_ci(pp(a))
            summary.append(dict(stream=key, mode=mode, n=len(a), acc_mean_pct=pp(a.mean()), acc_sd_pct=pp(a.std(ddof=1)),
                                ci_lo_pct=lo, ci_hi_pct=hi,
                                before_pct=pp(acc(rows, key, mode, "acc_before").mean()),
                                after_pct=pp(acc(rows, key, mode, "acc_after").mean()),
                                rules_final_mean=acc(rows, key, mode, "rules_final").mean(),
                                merges_total=acc(rows, key, mode, "merges").sum(),
                                majority_pct=pp(maj.mean()), no_change_pct=pp(nch.mean()),
                                full_margin_pp=margin, eligible=bool(margin >= GATE_PP)))
        for mode, family in (("SHUFFLED_W", "primary"), ("NO_W", "secondary")):
            for part, field in (("whole", "acc"), ("before", "acc_before"), ("after", "acc_after")):
                f, a = acc(rows, key, "FULL", field), acc(rows, key, mode, field)
                loss = pp(f - a)
                lo, hi = bootstrap_ci(loss)
                w = wilcoxon_paired(f, a)
                tests.append(dict(stream=key, comparison=f"FULL - {mode}", part=part,
                                  family=family if part == "whole" else "descriptive",
                                  eligible=bool(margin >= GATE_PP), loss_mean_pp=loss.mean(), loss_sd_pp=loss.std(ddof=1),
                                  ci_lo_pp=lo, ci_hi_pp=hi, seeds_full_higher=int(np.sum(f > a)),
                                  W=w["W"], p=w["p"], r_rb=w["r_rb"], p_holm=np.nan))
        for r in sorted(rows, key=lambda r: r["seed"]):
            if r["stream"] == key and r["mode"] == "FULL":
                s = saved_full_acc(key, int(r["seed"]))
                check.append(dict(stream=key, seed=int(r["seed"]), acc_rerun=r["acc"], acc_saved=s,
                                  same=None if s is None else bool(abs(r["acc"] - s) < 1e-12)))
    for family in ("primary", "secondary"):
        idx = [i for i, t in enumerate(tests) if t["family"] == family and t["eligible"]]
        for i, p in zip(idx, holm([tests[i]["p"] for i in idx])):
            tests[i]["p_holm"] = float(p)
    return summary, tests, check


def sq4_row(summary, tests, check):
    S = {(s["stream"], s["mode"]): s for s in summary}
    T = {(t["stream"], t["comparison"], t["part"]): t for t in tests}
    elig = [k for k in STREAMS if S[(k, "FULL")]["eligible"]]
    L = ["# SQ4 row: rerun on the protocol streams", "",
         f"Generated by `wf4_baseline_q4/sq4_protocol.py` on {datetime.date.today()}. `open`, seeds 0-9, "
         "predict-then-learn. Values are means over 10 seeds; loss = FULL minus the ablation, in percentage points.", "",
         "## Gate (PROTOCOL §7: FULL must beat the majority-class rate by at least 5 pp)", "",
         "| Stream | FULL acc (%) | Majority (%) | No-change (%) | Margin (pp) | Counts for SQ4 |", "|---|---|---|---|---|---|"]
    for k in STREAMS:
        s = S[(k, "FULL")]
        L.append(f"| {k} | {s['acc_mean_pct']:.1f} ± {s['acc_sd_pct']:.1f} | {s['majority_pct']:.1f} | "
                 f"{s['no_change_pct']:.1f} | {s['full_margin_pp']:+.1f} | {'yes' if s['eligible'] else 'no'} |")
    L += ["", "## Accuracy by variant", "", "| Stream | FULL (%) | SHUFFLED_W (%) | NO_W (%) | Rules at end (FULL / SHUFFLED_W / NO_W) |",
          "|---|---|---|---|---|"]
    for k in STREAMS:
        c = [S[(k, m)] for m in MODES]
        L.append(f"| {k} | " + " | ".join(f"{x['acc_mean_pct']:.1f} [{x['ci_lo_pct']:.1f}, {x['ci_hi_pct']:.1f}]" for x in c)
                 + " | " + " / ".join(f"{x['rules_final_mean']:.0f}" for x in c) + " |")
    L += ["", "## Primary test: FULL vs SHUFFLED_W (Holm over the eligible streams)", "",
          "| Stream | Loss (pp) | 95 % CI | FULL higher | Wilcoxon p | Holm p | Rank-biserial |", "|---|---|---|---|---|---|---|"]
    for k in elig:
        t = T[(k, "FULL - SHUFFLED_W", "whole")]
        L.append(f"| {k} | {t['loss_mean_pp']:.2f} ± {t['loss_sd_pp']:.2f} | [{t['ci_lo_pp']:.2f}, {t['ci_hi_pp']:.2f}] | "
                 f"{t['seeds_full_higher']}/10 | {t['p']:.4f} | {t['p_holm']:.4f} | {t['r_rb']:+.2f} |")
    L += ["", "## Secondary: FULL vs NO_W (Holm over the eligible streams)", "",
          "| Stream | Loss (pp) | 95 % CI | FULL higher | Wilcoxon p | Holm p |", "|---|---|---|---|---|---|"]
    for k in elig:
        t = T[(k, "FULL - NO_W", "whole")]
        L.append(f"| {k} | {t['loss_mean_pp']:.2f} ± {t['loss_sd_pp']:.2f} | [{t['ci_lo_pp']:.2f}, {t['ci_hi_pp']:.2f}] | "
                 f"{t['seeds_full_higher']}/10 | {t['p']:.4f} | {t['p_holm']:.4f} |")
    L += ["", "## Before vs after the drift (descriptive)", "",
          "Before = samples before the drift (S2: before the transition starts at 9,500); after = samples after it "
          "(S2: after the transition ends at 10,500). S3 has no drift: first and second half.", "",
          "| Stream | SHUFFLED_W loss before (pp) | after (pp) | NO_W loss before (pp) | after (pp) |", "|---|---|---|---|---|"]
    for k in STREAMS:
        g = lambda m, p: T[(k, f"FULL - {m}", p)]
        L.append(f"| {k} | {g('SHUFFLED_W', 'before')['loss_mean_pp']:.2f} ({g('SHUFFLED_W', 'before')['seeds_full_higher']}/10) | "
                 f"{g('SHUFFLED_W', 'after')['loss_mean_pp']:.2f} ({g('SHUFFLED_W', 'after')['seeds_full_higher']}/10) | "
                 f"{g('NO_W', 'before')['loss_mean_pp']:.2f} | {g('NO_W', 'after')['loss_mean_pp']:.2f} |")
    same = [c["same"] for c in check if c["same"] is not None]
    merges = sum(s["merges_total"] for s in summary)
    L += ["", "## Checks", "",
          f"- FULL reproduces the saved `open` accuracies exactly in {sum(same)}/{len(same)} runs "
          "(S1, S2 from `results_wf2/`, S3 from `wf3_relevance/evidence/runs.csv`).",
          f"- Rule merges across all {len(STREAMS) * len(MODES) * len(SEEDS)} runs: {merges:.0f}.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not a.analyze_only:
        jobs = [(k, s, m) for k in STREAMS for m in MODES for s in SEEDS]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            rows = []
            for r in ex.map(run_one, jobs):
                rows.append(r)
                print(f"{r['stream']} {r['mode']:10s} seed {r['seed']}  acc {r['acc']:.5f}  rules {r['rules_final']}  "
                      f"({r['seconds']}s)", flush=True)
        write_csv(OUT / "runs.csv", rows)
        write_csv(OUT / "trivial.csv", [trivial_row(k, s) for k in STREAMS for s in SEEDS])
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        import river, scipy
        (OUT / "meta.json").write_text(json.dumps(dict(
            date=datetime.datetime.now().isoformat(timespec="seconds"), git_commit=git, git_dirty=dirty,
            python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, river=river.__version__,
            streams=STREAMS, modes=MODES, seeds=SEEDS, gate_pp=GATE_PP, perm_rng=f"default_rng([seed, {PERM_STREAM}])",
            wall_seconds=round(time.perf_counter() - t0, 1)), indent=2))
    rows, triv = read_csv(OUT / "runs.csv"), read_csv(OUT / "trivial.csv")
    summary, tests, check = analyze(rows, triv)
    write_csv(OUT / "sq4_summary.csv", summary)
    write_csv(OUT / "sq4_tests.csv", tests)
    write_csv(OUT / "check.csv", check)
    (OUT / "sq4_row.md").write_text(sq4_row(summary, tests, check), encoding="utf-8")
    print((OUT / "sq4_row.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
