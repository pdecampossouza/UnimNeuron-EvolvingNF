#!/usr/bin/env python
"""Every number quoted in the paper, read from the committed result files.

    python paper/make_numbers.py

Writes
- paper/paper_numbers.md : Table 1 plus every number with its key, value and source file (for checking);
- paper/numbers.tex      : one LaTeX value per key. In the paper write \\pn{key}, e.g. \\pn{sq4-s1-shuf-loss}.
  An unknown key prints a bold ??key?? instead of failing silently.

Rules: result numbers in the paper come only from here; design constants (n, delta, seeds) come from
configs/protocol/ and may be typed. To add a number, add one `add(...)` line in the right section and rerun.
Rerun after any experiment is rerun (e.g. Minês's SQ1 rows, Diogo's Agrawal reproduction).
"""
import csv, json, math, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
ENTRIES, SECTIONS = [], []


# ---------------------------------------------------------------- helpers
def rows(path):
    with open(ROOT / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def one(path, **match):
    hits = [r for r in rows(path) if all(r[k] == str(v) for k, v in match.items())]
    assert len(hits) == 1, f"{path} {match}: {len(hits)} rows"
    return hits[0]


def starts(path, col, prefix):
    hits = [r for r in rows(path) if r[col].startswith(prefix)]
    assert len(hits) == 1, f"{path} {col}={prefix!r}: {len(hits)} rows"
    return hits[0]


def js(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def md_row(path, label, after=None):
    """Cells of the markdown table row whose first cell is `label` (for generated .md tables),
    searching only below the heading line that starts with `after`, if given."""
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    if after:
        lines = lines[next(i for i, l in enumerate(lines) if l.startswith(after)):]
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == label:
            return cells
    raise KeyError(f"{path}: no row {label!r}")


def section(title):
    SECTIONS.append(title)


def add(key, value, fmt, source, desc):
    v = float(value)
    if fmt == "p":                      # p-values
        if v >= 0.001:
            md = tex = f"{v:.3f}"
        else:
            m, e = f"{v:.1e}".split("e")
            md, tex = f"{m}e{int(e)}", f"${m}\\times10^{{{int(e)}}}$"
    elif fmt == "int":
        md = f"{v:,.0f}"; tex = md
    elif fmt == "pct":                  # value is a share in [0, 1]
        md = f"{100 * v:.1f}"; tex = md
    elif fmt == "pct0":
        md = f"{100 * v:.0f}"; tex = md
    else:                               # e.g. "{:.2f}"
        md = fmt.format(v); tex = md
    if md.startswith("-") and float(md.replace(",", "")) == 0:   # "-0.0" -> "0.0"
        md = tex = md[1:]
    tex = tex.replace("-", "\\textminus{}", 1) if tex.startswith("-") else tex
    assert key not in {e["key"] for e in ENTRIES}, f"duplicate key {key}"
    ENTRIES.append(dict(section=SECTIONS[-1], key=key, md=md, tex=tex, raw=v, source=source, desc=desc))


F1, F2, F3 = "{:.1f}", "{:.2f}", "{:.3f}"


# ---------------------------------------------------------------- learnability pilot and the `ref` model
section("Learnability pilot (PROTOCOL §7) and the reference model")
P = "results_pilot/pilot.csv"
g = one(P, stream="gauss_delta0.3", variant="open")
add("pilot-gauss-open-acc", g["acc"], "pct", P, "Gaussian δ = 0.3 (stationary, seed 99): `open` accuracy, %")
add("pilot-gauss-majority", g["majority"], "pct", P, "same stream: majority-class rate, %")
add("pilot-gauss-margin", float(g["margin_vs_majority"]) * 100, F1, P, "same stream: `open` margin over majority, pp")
add("pilot-uniform-margin", float(one(P, stream="uniform_sum", variant="open")["margin_vs_majority"]) * 100, F1, P,
    "uniform-sum stream: `open` margin over majority, pp")
add("pilot-sea-margin", float(one(P, stream="sea_variant0", variant="open")["margin_vs_majority"]) * 100, F1, P,
    "SEA: `open` margin over majority, pp")
add("pilot-ref-max-margin", max(float(r["margin_vs_majority"]) for r in rows(P) if r["variant"] == "ref") * 100, F1, P,
    "largest `ref` margin over majority on any pilot stream, pp")
D2 = "results_wf2/statistics/descriptive.csv"
T4 = "wf4_baseline_q4/results_protocol/trivial.csv"
for s, name in (("s1", "s1_gauss_abrupt"), ("s2", "s2_gauss_gradual")):
    add(f"ref-{s}-acc", float(one(D2, stream=name, variant="ref", metric="acc_final")["mean"]), "pct", D2,
        f"{s.upper()} `ref` final accuracy (mean of 10 seeds), %")
    add(f"open-{s}-rules", one(D2, stream=name, variant="open", metric="rules_final")["mean"], F1, D2,
        f"{s.upper()} `open` rules at the end (mean)")
add("majority-s1", sum(float(r["majority"]) for r in rows(T4) if r["stream"] == "S1") / 10, "pct", T4,
    "S1 majority-class rate (mean of 10 seeds), %")

# ---------------------------------------------------------------- SQ1
section("SQ1 stability (WF1, Elec2 without `date`)")
Q1 = "wf1_stability/sq1_per_run_nodate.csv"
e = [float(r["jaccard@200"]) for r in rows(Q1) if r["condition"] == "Elec2"]
sh = [float(r["jaccard@200"]) for r in rows(Q1) if r["condition"] == "Elec2 shuffled"]
s3 = [float(r["jaccard@200"]) for r in rows(Q1) if r["condition"] == "S3"]
msh = sum(sh) / len(sh)
add("sq1-elec2-jac", e[0], F3, Q1, "Elec2 top-3 Jaccard at lag 200")
add("sq1-shuf-jac", msh, F3, Q1, "shuffled Elec2: mean Jaccard at lag 200")
add("sq1-shuf-jac-sd", math.sqrt(sum((x - msh) ** 2 for x in sh) / (len(sh) - 1)), F3, Q1, "shuffled Elec2: SD over shuffles")
add("sq1-n-shuffles", len(sh), "int", Q1, "number of shuffled copies")
add("sq1-p", (1 + sum(x <= e[0] for x in sh)) / (len(sh) + 1), "p", Q1, "one-sided exact p, Elec2 below shuffled")
add("sq1-s3-jac", sum(s3) / len(s3), F3, Q1, "S3 (Gaussian, stationary, k = 3, 10 seeds) Jaccard at lag 200")
tb = [float(r["tau_b@200"]) for r in rows(Q1) if r["condition"] == "S3"]
add("sq1-s3-taub", sum(tb) / len(tb), F2, Q1, "S3 τ-b over all features at lag 200 (order of irrelevant features)")
s1 = [float(r["jaccard@200"]) for r in rows(Q1) if r["condition"] == "S1"]
add("sq1-s1-jac", sum(s1) / len(s1), F3, Q1, "S1 (Gaussian, both clean segments, k = 3, 10 seeds) Jaccard at lag 200")
add("sq1-s1-n", len(s1), "int", Q1, "S1 seeds in the SQ1 row")
tb1 = [float(r["tau_b@200"]) for r in rows(Q1) if r["condition"] == "S1"]
add("sq1-s1-taub", sum(tb1) / len(tb1), F2, Q1, "S1 τ-b over all features at lag 200")
sw = [float(r["switch_rate_per_1000"]) for r in rows(Q1) if r["condition"] in ("S1", "S3")]
add("sq1-synth-switches", max(sw), "{:.2f}", Q1, "S1/S3: largest top-3 switch rate per 1,000 samples over all runs")
add("sq1-elec2-switches", [float(r["switch_rate_per_1000"]) for r in rows(Q1) if r["condition"] == "Elec2"][0], "{:.2f}", Q1,
    "Elec2: top-3 switches per 1,000 samples")
shs = [float(r["switch_rate_per_1000"]) for r in rows(Q1) if r["condition"] == "Elec2 shuffled"]
add("sq1-shuf-switches", sum(shs) / len(shs), "{:.2f}", Q1, "shuffled Elec2: mean top-3 switches per 1,000 samples")
Q1d = "wf1_stability/sq1_per_run.csv"
add("sq1-date-elec2-jac", [float(r["jaccard@200"]) for r in rows(Q1d) if r["condition"] == "Elec2"][0], F3, Q1d,
    "with `date`: Elec2 Jaccard at lag 200")
shd = [float(r["jaccard@200"]) for r in rows(Q1d) if r["condition"] == "Elec2 shuffled"]
add("sq1-date-shuf-jac", sum(shd) / len(shd), F3, Q1d, "with `date`: shuffled mean")

# ---------------------------------------------------------------- SQ2
section("SQ2 drift sensitivity (WF2)")
J2 = "results_wf2/statistics/sq2_primary.json"
q2 = js(J2)
add("sq2-s1-rec", q2["mean"], "int", J2, "S1 R1 ranking recovery, samples (mean)")
add("sq2-s1-rec-sd", q2["sd"], "int", J2, "S1 R1 ranking recovery, SD")
add("sq2-s1-rec-n", q2["recovered"], "int", J2, "S1 seeds recovered (of 10)")
s2 = one(D2, stream="s2_gauss_gradual", variant="open", metric="recovery_from_dp_censored/G/drift1")
add("sq2-s2-rec", s2["mean"], "int", D2, "S2 R1 recovery timed from the drift point, samples")
add("sq2-s2-rec-sd", s2["sd"], "int", D2, "S2 recovery SD")
C2 = "results_wf2/statistics/comparisons.csv"
add("sq2-s1s2-p", starts(C2, "comparison", "S1 vs S2: R1 recovery")["wilcoxon_p"], "p", C2, "S1 vs S2 recovery, Wilcoxon p")
for r in q2["window_study"]["rows"]:
    add(f"sq2-win{r['window']}-rec", r["mean"], "int", J2, f"S1 recovery with an R1 window of {r['window']} samples")
add("sq2-win-trend-p", q2["window_study"]["trend"]["p"], "p", J2, "Page trend test over window sizes, p")
for s, name in (("s1", "s1_gauss_abrupt"), ("s2", "s2_gauss_gradual")):
    a = one(D2, stream=name, variant="open", metric="acc/drop/drift1")
    add(f"sq2-{s}-acc-drop", a["mean"], F2, D2, f"{s.upper()} `open`: accuracy drop after the drift (to the trough)")
    add(f"sq2-{s}-acc-drop-pp", a["mean"], "pct", D2, f"{s.upper()} `open`: same drop in percentage points")
    r = one(D2, stream=name, variant="open", metric="acc/recovery_censored/drift1")
    add(f"sq2-{s}-acc-recovered", r["recovered"], "int", D2, f"{s.upper()} `open`: seeds whose accuracy recovered (of 10)")
    r4 = one(D2, stream=name, variant="open", metric="recovery_censored/A/drift1")
    add(f"sq2-{s}-r4-recovered", r4["recovered"], "int", D2, f"{s.upper()} `open`: seeds where R4 recovered (of 10)")
c = starts(C2, "comparison", "s1_gauss_abrupt/open: R1 vs accuracy recovery")
add("sq2-rank-before-acc-p", c["wilcoxon_p"], "p", C2, "S1 `open`: R1 recovers before accuracy, Wilcoxon p")
add("sq2-rank-before-acc-holm", c["holm_p"], "p", C2, "same, Holm p")

DS = "results_wf2/sq2_delta_sweep.csv"           # R1 only, recomputed from the data (wf2_drift_validity/r1_delta_sweep.py)
for d in ("0.1", "0.2", "0.3", "0.4", "0.5"):
    r = one(DS, delta=d, seed=-1)
    add(f"sq2-delta{d.replace('.', '')}-rec", r["recovery"], "int", DS, f"S1 R1 recovery with class-mean gap delta = {d}, samples (10 seeds)")
    add(f"sq2-delta{d.replace('.', '')}-rec-sd", r["sd"], "int", DS, f"same, SD")

# ---------------------------------------------------------------- S1 `open`: rule support, persisting gap, one rule
section("S1 `open`: rule support and the accuracy gap (interpretability, discussion)")
SU = "results_wf2/statistics/s1_open_support.csv"   # wf2_drift_validity/s1_rule_support.py
m = one(SU, seed=-1)
add("s1-rules-end", m["rules_end"], F1, SU, "S1 `open`: rules alive at 20,000 (mean)")
add("s1-rules-born-after", m["rules_born_after"], F1, SU, "S1 `open`: of those, rules born after the drift (mean)")
add("s1-support-after", m["support_share_after"], "pct0", SU, "S1 `open`: share of total support held by rules born after the drift, at 20,000, %")
add("s1-support-after-sd", m["support_share_after_sd"], "pct0", SU, "same, SD in percentage points")
add("s1-support-after-min", min(float(r["support_share_after"]) for r in rows(SU) if r["seed"] != "-1"), "pct0", SU, "same, lowest seed, %")
add("s1-support-after-max", max(float(r["support_share_after"]) for r in rows(SU) if r["seed"] != "-1"), "pct0", SU, "same, highest seed, %")
add("s1-acc-ref", m["acc_ref"], F2, SU, "S1 `open`: pre-drift reference accuracy (500-sample windows over (9,000, 10,000])")
add("s1-gap-last5000", m["gap_last5000"], F2, SU, "S1 `open`: reference minus mean window accuracy over the last 5,000 samples")
add("s1-gap-last5000-sd", m["gap_last5000_sd"], F2, SU, "same, SD")
add("s1-gap-last1000", m["gap_last1000"], F2, SU, "S1 `open`: reference minus mean window accuracy over the last 1,000 samples")
add("s1-gap-last5000-pp", m["gap_last5000"], "pct", SU, "S1 `open`: gap over the last 5,000 samples, percentage points")
add("s1-gap-last5000-sd-pp", m["gap_last5000_sd"], "pct", SU, "same, SD in percentage points")
add("s1-gap-last1000-pp", m["gap_last1000"], "pct", SU, "S1 `open`: gap over the last 1,000 samples, percentage points")
AR = "wf1_adaptation/recovery_by_seed.csv"
acc = [r for r in rows(AR) if r["measure"] == "Accuracy" and r["recovered"] == "True"]
add("s1-acc-rec-min", min(float(r["recovery_time"]) for r in acc), "int", AR, "S1 `open`: earliest observed accuracy recovery, samples after the drift")
add("s1-acc-rec-max", max(float(r["recovery_time"]) for r in acc), "int", AR, "S1 `open`: latest observed accuracy recovery, samples after the drift")
AS = "wf1_adaptation/summary.json"                  # Figure 3 (WF1, Bruno): recovery of R1, R3, R4 and accuracy
fs = js(AS)
# Figure 3 and the SQ2/WF3 keys come from different scripts; they must describe the same runs.
assert fs["R1"]["recovered"] == int(q2["recovered"]) and round(fs["R1"]["observed_recovery"]["mean"]) == round(float(q2["mean"])), "Figure 3 R1 != SQ2"
assert fs["Accuracy"]["recovered"] == int(one(D2, stream="s1_gauss_abrupt", variant="open", metric="acc/recovery_censored/drift1")["recovered"]), "Figure 3 accuracy != SQ2"
add("fig3-r3-recovered", fs["R3"]["recovered"], "int", AS, "S1 `open`: seeds whose R3 recovered (of 10)")
add("s1-acc-censored", fs["Accuracy"]["censored"], "int", AS, "S1 `open`: seeds whose accuracy was right-censored at 10,000 samples after the drift")
add("s1-acc-rec-mean", fs["Accuracy"]["observed_recovery"]["mean"], "int", AS, "S1 `open`: mean accuracy recovery time among the seeds that recovered, samples")
add("s1-acc-rec-sd", fs["Accuracy"]["observed_recovery"]["sd"], "int", AS, "same, sample SD")
RM = "wf1_adaptation/rule_mechanism_by_seed.csv"
mechanism = rows(RM)
# These CSV columns already contain percentages, not shares in [0, 1].
new_correct = [float(r["new_correct_pct"]) for r in mechanism]
new_support = [float(r["new_support_pct"]) for r in mechanism]
add("fig3-new-correct-min", min(new_correct), F2, RM, "S1 `open`: lowest seed's post-drift rules with correct individual top-3 at the final checkpoint, %")
add("fig3-new-correct-max", max(new_correct), "{:.0f}", RM, "S1 `open`: highest seed's post-drift rules with correct individual top-3 at the final checkpoint, %")
add("fig3-new-support-min", min(new_support), F2, RM, "S1 `open`: lowest seed's post-drift share of total rule support at the final checkpoint, %")
add("fig3-new-support-max", max(new_support), F2, RM, "S1 `open`: highest seed's post-drift share of total rule support at the final checkpoint, %")
add("fig3-new-support-mean", sum(new_support) / len(new_support), F2, RM, "S1 `open`: mean across seeds of post-drift share of total rule support at the final checkpoint, %")
EX = "results_wf2/statistics/s1_rule_example.csv"
for t in ("10000", "20000"):
    for what, uid, tag in (("R1 (global window)", "", "g"), ("R4 (support-weighted mean of w)", "", "a"), ("stored rule weights w", "51", "r51"), ("stored rule weights w", "75", "r75")):
        hit = [r for r in rows(EX) if r["t"] == t and r["what"] == what and r["uid"] == uid]
        if not hit:
            continue
        r = hit[0]
        for j in range(10):
            add(f"ex-{tag}-{t[:2]}k-x{j}", r[f"x{j}"], F2, EX, f"seed 0, t = {t}: {what} {uid}, feature x{j}")
        if uid:
            add(f"ex-{tag}-{t[:2]}k-support", r["support"], "int", EX, f"seed 0, t = {t}: support of rule {uid}")
            add(f"ex-{tag}-birth", r["birth_t"], "int", EX, f"birth time of rule {uid}") if t == "20000" else None

RX = "results_wf2/statistics/s1_rule_export.csv"   # wf2_drift_validity/export_rule_example.py (rerun of seed 0)
for r in rows(RX):
    tag = f"rx-r{r['uid']}-{r['t'][:2]}k"
    add(f"{tag}-support", r["support"], "int", RX, f"rule {r['uid']} at t = {r['t']}: support")
    add(f"{tag}-sigma", r["sigma"], F2, RX, f"rule {r['uid']} at t = {r['t']}: width sigma")
    add(f"{tag}-p1", r["p_class1"], F2, RX, f"rule {r['uid']} at t = {r['t']}: P(y = 1) in the consequent")
    for j in range(10):
        add(f"{tag}-c{j}", r[f"c{j}"], F2, RX, f"rule {r['uid']} at t = {r['t']}: centre on x{j}")

R51 = "wf3_relevance/evidence/rule_51.csv"         # WF3 (João): rule 51's own local window (R3), seed 0
r = one(R51, uid=51)
for half, col in (("first", "first_weights"), ("last", "last_weights")):
    for j, v in enumerate(r[col].split()):
        add(f"ex-r51-r3-{half}-x{j}", v, F2, R51, f"rule 51, R3 on its {half} valid local window, feature x{j}")
add("ex-r51-r3-last-start", r["last_start_sample"], "int", R51, "rule 51: first sample of its last local window")
add("ex-r51-r3-last-end", r["last_end_sample"], "int", R51, "rule 51: last sample of its last local window")

# ---------------------------------------------------------------- SQ3
section("SQ3 validity (WF2)")
D3 = "results_wf2/sq3/descriptive.csv"
J3 = "results_wf2/sq3/sq3_primary.json"
q3 = js(J3)
add("sq3-s1-r1-prec", q3["mean"], F2, J3, "S1 R1 top-3 precision, clean segments, mean of both halves")
add("sq3-s1-r1-prec-seeds", q3["seeds_eq_1_both_halves"], "int", J3, "seeds at precision 1 in both halves (of 10)")
add("sq3-s1-r1-auc", q3["auc_both_halves"]["mean"], F2, J3, "S1 R1 ROC-AUC, mean of both halves")


def d3(key, stream, variant, rel, metric, seg, desc, fmt=F2, sd=True):
    r = one(D3, stream=stream, variant=variant, relevance=rel, metric=metric, segment=seg)
    add(key, r["mean"], fmt, D3, desc)
    if sd:
        add(key + "-sd", r["sd"], fmt, D3, desc + " (SD)")


d3("sq3-s2-r1-prec-after", "S2", "open", "R1", "prec_at_k", "after {x5,x6,x7}", "S2 R1 top-3 precision after the transition", sd=False)
d3("sq3-s4-r1-prec", "S4 SEA", "ref", "R1", "prec_at_k", "theta 7 {x0,x1}", "S4 R1 top-2 precision after the drift", sd=False)
d3("sq3-s1-r4-open-before", "S1", "open", "R4", "prec_at_k", "first half {x0,x1,x2}", "S1 `open` R4 top-3 precision, first half", sd=False)
d3("sq3-s1-r4-open-after", "S1", "open", "R4", "prec_at_k", "second half {x5,x6,x7}", "S1 `open` R4 top-3 precision, second half", sd=False)
d3("sq3-s1-r4-ref-before", "S1", "ref", "R4", "prec_at_k", "first half {x0,x1,x2}", "S1 `ref` R4 top-3 precision, first half")
d3("sq3-s5-f0-prec", "S5 F0->F6", "ref", "R1", "prec_at_k", "F0 {age}", "S5 R1 precision on F0 {age}, k = 1")
d3("sq3-s5-f6-prec", "S5 F0->F6", "ref", "R1", "prec_at_k", "F6 {salary,commission,loan}", "S5 R1 precision on F6, k = 3")
d3("sq3-s5-f0-auc", "S5 F0->F6", "ref", "R1", "auc", "F0 {age}", "S5 R1 ROC-AUC on F0", sd=False)
d3("sq3-s5-f6-auc", "S5 F0->F6", "ref", "R1", "auc", "F6 {salary,commission,loan}", "S5 R1 ROC-AUC on F6", sd=False)
d3("sq3-s5b-f2-prec", "S5b F2->F6 (sensitivity)", "ref", "R1", "prec_at_k", "F2 {age,elevel}", "S5b R1 precision on F2, k = 2")
d3("sq3-f0-stat-prec", "F0 stationary", "ref", "R1", "prec_at_k", "F0 {age}", "F0 alone (stationary) R1 precision, k = 1")
OR = "results_wf2/oracle/oracle.csv"
f0 = one(OR, concept="Agrawal F0")
add("sq3-oracle-f0-prec", f0["oracle_prec"], F2, OR, "oracle: F0 precision on 100,000 samples")
add("sq3-oracle-f0-win", f0["window_prec_mean"], "pct0", OR, "oracle: share of 200-sample windows with age ranked first, %")
for fn in (1, 3, 5):
    add(f"sq3-oracle-f{fn}-prec", one(OR, concept=f"Agrawal F{fn}")["oracle_prec"], F2, OR,
        f"oracle: F{fn} top-k precision on 100,000 samples (interaction function)")
d3("sq3-s6-r1-prec", "S6 copy", "ref", "R1", "prec_at_k", "first half {x0,x1,x2}; x10 = noisy x0", "S6 R1 top-3 precision, first half")
S6 = "results_wf2/sq3/s6_copy.csv"
v = [float(r["copy_in_top3_share"]) for r in rows(S6) if r["segment"] == "first half"]
add("sq3-s6-copy-share", sum(v) / len(v), "pct0", S6, "S6: share of clean first-half checkpoints with the copy in R1's top 3, %")
C3 = "results_wf2/sq3/comparisons.csv"
c = starts(C3, "comparison", "S6 vs S1")
add("sq3-s6-p", c["wilcoxon_p"], "p", C3, "S6 vs S1 R1 precision, Wilcoxon p")
add("sq3-s6-holm", c["holm_p"], "p", C3, "same, Holm p")
SW = "results_wf2/sq3/s6_noise_sweep.csv"
for sd, tag in (("0.02", "002"), ("0.06", "006"), ("0.12", "012")):
    r = one(SW, noise_sd=sd, seed=-1)
    add(f"sq3-sweep-{tag}-share", r["copy_in_top3_share"], "pct0" if tag != "012" else "pct", SW,
        f"S6 sweep, noise sd {sd}: copy in R1's top 3, %")
    add(f"sq3-sweep-{tag}-corr", r["corr_x0_copy"], F2, SW, f"S6 sweep, noise sd {sd}: correlation of x0 and the copy")
d3("sq3-r5-before", "S1", "open", "R5", "prec_at_k", "first half {x0,x1,x2}", "S1 `open` R5 top-3 precision over all clean checkpoints, first half")
d3("sq3-r5-after", "S1", "open", "R5", "prec_at_k", "second half {x5,x6,x7}", "same, second half")
R5 = "results_wf2/sq3/r5_split.csv"
for half, tag in (("first", "before"), ("second", "after")):
    r = one(R5, variant="open", seed=-1, half=half)
    add(f"sq3-r5-onelabel-{tag}", r["all_zero_share"], "pct", R5, f"S1 `open`: clean checkpoints with R5 = 0 everywhere (one label), {half} half, %")
    add(f"sq3-r5-inf-prec-{tag}", r["prec_informative"], F2, R5, f"S1 `open`: R5 top-3 precision at the other checkpoints, {half} half")
    add(f"sq3-r5-inf-n-{tag}", r["informative_checkpoints"], "int", R5, f"number of those checkpoints, {half} half (10 seeds pooled)")

# ---------------------------------------------------------------- SQ4
section("SQ4 information content (Diogo's rerun on protocol streams, `make_sq4_protocol.py`; S1/S2 split at 10,000; t-based 95% CI)")
S4S = "wf4_baseline_q4/results_protocol/sq4_summary.csv"
S4T = "wf4_baseline_q4/results_protocol/sq4_tests.csv"
for k in ("S1", "S2", "S3"):
    s = k.lower()
    full = one(S4S, stream=k, mode="FULL")
    add(f"sq4-{s}-full-acc", full["acc_mean_pct"], F1, S4S, f"{k} FULL accuracy, %")
    add(f"sq4-{s}-majority", full["majority_pct"], F1, S4S, f"{k} majority-class rate, %")
    add(f"sq4-{s}-margin", full["full_margin_pp"], F1, S4S, f"{k} FULL margin over majority, pp (gate: 5)")
    add(f"sq4-{s}-shuf-acc", one(S4S, stream=k, mode="SHUFFLED_W")["acc_mean_pct"], F1, S4S, f"{k} SHUFFLED_W accuracy, %")
    add(f"sq4-{s}-now-acc", one(S4S, stream=k, mode="NO_W")["acc_mean_pct"], F1, S4S, f"{k} NO_W accuracy, %")
    for mode, tag in (("SHUFFLED_W", "shuf"), ("NO_W", "now")):
        t = one(S4T, stream=k, comparison=f"FULL - {mode}", part="whole")
        add(f"sq4-{s}-{tag}-loss", t["loss_mean_pp"], F2, S4T, f"{k} FULL − {mode}, pp")
        add(f"sq4-{s}-{tag}-loss-sd", t["loss_sd_pp"], F2, S4T, f"{k} FULL − {mode}, SD over seeds")
        add(f"sq4-{s}-{tag}-lo", t["ci_lo_pp"], F2, S4T, f"{k} FULL − {mode}, 95% CI low")
        add(f"sq4-{s}-{tag}-hi", t["ci_hi_pp"], F2, S4T, f"{k} FULL − {mode}, 95% CI high")
        add(f"sq4-{s}-{tag}-seeds", t["seeds_full_higher"], "int", S4T, f"{k} seeds with FULL > {mode} (of 10)")
        add(f"sq4-{s}-{tag}-holm", t["p_holm"], "p", S4T, f"{k} FULL vs {mode}, Holm p")
        for part in ("before", "after"):
            t = one(S4T, stream=k, comparison=f"FULL - {mode}", part=part)
            add(f"sq4-{s}-{tag}-loss-{part}", t["loss_mean_pp"], F2, S4T, f"{k} FULL − {mode}, {part} the drift (S3: halves), pp")

PR = "wf4_baseline_q4/results_protocol_per_rule/sq4_tests.csv"   # sensitivity: one permutation per rule (sq4_protocol.py)
for k in ("S1", "S2", "S3"):
    add(f"sq4-{k.lower()}-shuf-loss-perrule", one(PR, stream=k, comparison="FULL - SHUFFLED_W", part="whole")["loss_mean_pp"], F2, PR,
        f"{k} FULL − SHUFFLED_W with one permutation per rule (sensitivity), pp")

# ---------------------------------------------------------------- WF4 (Diogo): SQ4 extras, structure, reproduction, INC
# Keys used by Diogo's sections (SQ4, baselines, reproducibility, structure). Reads only committed files:
# ref meta.json in results_wf2/ (S1, S2) and results_wf5/ (S3); results_wf0/sq4_protocol_runs_v2.csv (open);
# wf4_baseline_q4/results_protocol/*.csv (SQ4, reproduction); wf4_baseline_q4/results/wf4_runs.csv (exploratory INC).
section("WF4 patch: SQ4 extras, structure, reproduction, exploratory INC")
_mean = lambda xs: sum(xs) / len(xs)

# ---- SQ4 extras
T4 = "wf4_baseline_q4/results_protocol/trivial.csv"
_tr = rows(T4)
add("sq4-majority-prequential", 100 * _mean([float(r["majority_prequential"]) for r in _tr]), F2, T4,
    "causal MajorityClass accuracy, mean of the 30 S1-S3 x seed runs, %")
add("sq4-nochange", 100 * _mean([float(r["nochange"]) for r in _tr]), F2, T4,
    "NoChange accuracy, mean of the 30 S1-S3 x seed runs, %")
_w = one(S4T, stream="S1", comparison="FULL - SHUFFLED_W", part="whole")
add("sq4-s1-shuf-rb", _w["r_rb"], F2, S4T, "S1 FULL vs SHUFFLED_W, matched-pairs rank-biserial")
add("sq4-s1-shuf-holm-exact", _w["p_holm"], "{:.5f}", S4T, "S1 FULL vs SHUFFLED_W, Holm p, five decimals")
for _s in ("s1", "s2"):
    _a = one(S4T, stream=_s.upper(), comparison="FULL - SHUFFLED_W", part="after")
    add(f"sq4-{_s}-shuf-seeds-after", _a["seeds_full_higher"], "int", S4T, f"{_s.upper()} seeds with FULL > SHUFFLED_W, second half (of 10)")
for _part in ("before", "after"):
    add(f"sq4-drift-shuf-loss-{_part}-rounded",
        round(_mean([float(one(S4T, stream=k, comparison="FULL - SHUFFLED_W", part=_part)["loss_mean_pp"]) for k in ("S1", "S2")])),
        "int", S4T, f"FULL - SHUFFLED_W, mean of S1 and S2, {_part} half, pp, rounded")

# ---- structure: ref (WF2 S1-S2, WF5 S3) and open (SQ4 runner)
_metas = sorted(list((ROOT / "results_wf2").glob("s[12]_*/ref/seed_*/meta.json")) + list((ROOT / "results_wf5").glob("s3_*/ref/seed_*/meta.json")))
assert len(_metas) == 30, f"esperados 30 meta.json do ref, encontrados {len(_metas)}"
_m = [json.loads(p.read_text(encoding="utf-8")) for p in _metas]
_ev = [x["rule_events_final"] for x in _m]
MS = "results_wf2/*/ref and results_wf5/*/ref, meta.json (30 runs)"
add("struct-ref-created", _mean([e["ev_created"] for e in _ev]), "{:,.1f}", MS, "ref: rules created per run (exact events)")
add("struct-ref-removed", _mean([e["ev_pruned"] for e in _ev]), "{:,.1f}", MS, "ref: rules pruned per run")
add("struct-ref-merged", _mean([e["ev_merged"] for e in _ev]), "int", MS, "ref: merges per run")
add("struct-ref-created-pct", 100 * _mean([e["ev_created"] for e in _ev]) / 20000, F2, MS, "ref: % of observations that create a rule")
add("struct-ref-newborn-pruned-pct", 100 * sum(e["ev_newborn_pruned"] for e in _ev) / sum(e["ev_pruned"] for e in _ev), F2, MS,
    "ref: % of prunings that remove a newly created rule")
add("struct-ref-ms-logged", _mean([x["proc_time_s"] / x["n"] * 1000 for x in _m]), F2, MS, "ref: ms per observation, INCLUDING relevance logging")
add("struct-ref-log-share", 100 * _mean([x["log_time_s"] / x["proc_time_s"] for x in _m]), F1, MS, "ref: logging share of processing time, %")
V2 = "results_wf0/sq4_protocol_runs_v2.csv"
_full = [r for r in rows(V2) if r["variant"] == "FULL"]
assert len(_full) == 30
add("struct-open-rules", _mean([float(r["rules_final"]) for r in _full]), F1, V2, "open: final rules, S1-S3 pooled (mean)")
add("struct-open-rules-min", min(float(r["rules_final"]) for r in _full), "int", V2, "open: fewest final rules")
add("struct-open-rules-max", max(float(r["rules_final"]) for r in _full), "int", V2, "open: most final rules")
add("struct-open-ms-sq4", _mean([float(r["ms_per_sample"]) for r in _full]), F2, V2, "open: ms per observation in the SQ4 runner (no logging)")

# ---- reproduction at N = 20,000
R4 = "wf4_baseline_q4/results_protocol/repro_agrawal.csv"
for _tag, _name in (("agrawal", "Agrawal_synth"), ("cdrift", "ConceptDrift_Agrawal")):
    _r = one(R4, dataset=_name)
    add(f"repro-{_tag}-ours", _r["ours_final"], F3, R4, f"{_name} final accuracy, ours")
    add(f"repro-{_tag}-published", _r["published_final"], F3, R4, f"{_name} final accuracy, published")

# ---- exploratory INC memory (supplementary only)
W4 = "wf4_baseline_q4/results/wf4_runs.csv"
_pk = {}
for _r in rows(W4):
    if _r["peak_mem_kb"] not in ("", "nan", "NaN"):
        _pk.setdefault(_r["variant"], []).append(float(_r["peak_mem_kb"]))
_inc = {v: _mean(x) for v, x in _pk.items() if v.startswith("INC_")}
assert len(_pk["FULL"]) == 5 and len(_inc) == 3
add("inc-full-peak", _mean(_pk["FULL"]), F2, W4, "FULL: mean tracemalloc peak, KB (5 observations)")
add("inc-peak-min", min(_inc.values()), F2, W4, "INC variants: lowest mean peak, KB")
add("inc-peak-max", max(_inc.values()), F2, W4, "INC variants: highest mean peak, KB")
add("inc-reduction-rounded", round(100 * (1 - _mean(list(_inc.values())) / _mean(_pk["FULL"]))), "int", W4, "INC vs FULL, average memory reduction, %")

# ---------------------------------------------------------------- WF3: local relevance (H3, H6)
section("WF3 local relevance (H3, H6)")
H6 = "wf3_relevance/evidence/h6_open.csv"
r3 = [float(r["R3_mean_recovery"]) for r in rows(H6) if r["R3_mean_recovered"] == "True"]
m3 = sum(r3) / len(r3)
assert len(r3) == fs["R3"]["recovered"] and round(m3) == round(fs["R3"]["observed_recovery"]["mean"]), "Figure 3 R3 != WF3"
assert sum(r["R4_recovered"] == "False" for r in rows(H6)) == fs["R4"]["censored"], "Figure 3 R4 != WF3"
add("wf3-r3-rec", m3, "int", H6, "S1 `open`: R3 (weighted mean of local scores) recovery, samples")
add("wf3-r3-rec-sd", math.sqrt(sum((x - m3) ** 2 for x in r3) / (len(r3) - 1)), "int", H6, "same, SD")
add("wf3-r4-censored", sum(r["R4_recovered"] == "False" for r in rows(H6)), "int", H6, "S1 `open`: seeds where R4 never recovered (of 10)")
add("wf3-r4-censor-limit", rows(H6)[0]["R4_censor_limit"], "int", H6, "R4 censoring limit, samples after the drift")
RR = "wf3_relevance/evidence/ranking_recovery.csv"
for lam, tag in (("0.99", "099"), ("0.995", "0995"), ("1.0", "1")):
    v = [r for r in rows(RR) if r["stream"] == "s1_gauss_abrupt" and r["variant"] == "open" and r["method"] == f"R2_{lam}"]
    ok = [float(r["recovery"]) for r in v if r["recovered"] == "True"]
    add(f"wf3-r2-{tag}-recovered", len(ok), "int", RR, f"S1 `open`: seeds where R2 (lambda = {lam}) recovered (of 10)")
    if ok:
        add(f"wf3-r2-{tag}-rec", sum(ok) / len(ok), "int", RR, f"S1 `open`: R2 (lambda = {lam}) recovery, samples (recovered seeds)")
WR = "wf3_relevance/evidence/runs.csv"
cov = [float(r["coverage_pct"]) for r in rows(WR) if r["stream"] == "s1_gauss_abrupt" and r["variant"] == "open"]
add("wf3-r3-coverage", sum(cov) / len(cov) / 100, "pct0", WR, "S1 `open`: mean R3 coverage (active rules with a valid local window), %")
H3 = "wf3_relevance/evidence/h3_summary.csv"
for variant in ("open", "ref"):
    add(f"wf3-s3-{variant}-r3-jac", one(H3, stream="s3_gauss_stationary", variant=variant, segment="0", method="R3")["mean_jaccard"],
        F3, H3, f"S3 `{variant}`: R3 top-3 Jaccard at lag 200 (R1: 1.000)")
H3P = "wf3_relevance/evidence/h3_paired_summary.csv"
for variant in ("open", "ref"):
    p3 = one(H3P, stream="s3_gauss_stationary", variant=variant, segment="0")
    add(f"wf3-s3-{variant}-r1-minus-r3", p3["mean_r1_minus_r3"], F3, H3P, f"S3 `{variant}`: R1 − R3 Jaccard, paired by checkpoint")
    add(f"wf3-s3-{variant}-pos-seeds", p3["positive_seeds"], "int", H3P, f"S3 `{variant}`: seeds with R1 more stable than R3 (of 10)")

# ---------------------------------------------------------------- WF5: restabilisation vs placebo
section("WF5 restabilisation (window analysis)")
W5 = "wf5_windows/results/table_wf5.md"
for lab, tag in (("S1 vs S3 placebo: restabilisation from dp", "s1"), ("S2 vs S3 placebo: restabilisation from dp", "s2")):
    c = md_row(W5, lab)
    add(f"wf5-{tag}-vs-placebo-p", c[3], "p", W5, f"{tag.upper()} vs placebo restabilisation time, Wilcoxon p")
    add(f"wf5-{tag}-vs-placebo-holm", c[4], "p", W5, "same, Holm p")
c = md_row(W5, "S1 vs S3 placebo: trough wτ")
add("wf5-s1-trough-holm", c[4], "p", W5, "S1 trough of weighted τ lower than placebo, Holm p")
RS = "## Restabilisation"
pl = md_row(W5, "S3 placebo (no drift; fake dp 10,000)", after=RS)
add("wf5-placebo-dropped", pl[2].split("/")[0], "int", W5, "placebo seeds that 'dropped' with no drift (of 10)")
add("wf5-placebo-restab", pl[9].split("±")[0], "int", W5, "placebo: observed 'restabilisation' from the fake drift, samples (mean)")
add("wf5-s1-restab", md_row(W5, "S1", after=RS)[9].split("±")[0], "int", W5, "S1: observed restabilisation from the drift point, samples (mean)")
add("wf5-s2-restab", md_row(W5, "S2", after=RS)[9].split("±")[0], "int", W5, "S2: observed restabilisation from the drift point, samples (mean)")

# ---------------------------------------------------------------- Results "Global, Local and Stored Relevance" (added 7 Dec;
# these 29 keys were previously typed into Overleaf's numbers.tex by hand)
section("Global, local and stored relevance: WF3 table, WF5 windows, SQ1 tau-b")
add("sq1-elec2-taub", [float(r["tau_b@200"]) for r in rows(Q1) if r["condition"] == "Elec2"][0], F2, Q1,
    "Elec2 τ-b over all features at lag 200")
tbs = [float(r["tau_b@200"]) for r in rows(Q1) if r["condition"] == "Elec2 shuffled"]
add("sq1-shuf-taub", sum(tbs) / len(tbs), F2, Q1, "shuffled Elec2: mean τ-b at lag 200")
# WF3: R3 and R4 stability (h3_summary) and R3 precision (validity), S1/S3 `open`
for seg, tag in (("0", "before"), ("1", "after")):
    for meth in ("R3", "R4"):
        add(f"wf3-s1-open-{meth.lower()}-jac-{tag}",
            one(H3, stream="s1_gauss_abrupt", variant="open", segment=seg, method=meth)["mean_jaccard"], F3, H3,
            f"S1 `open`: {meth} top-3 Jaccard at lag 200, {tag} the drift")
add("wf3-s3-open-r4-jac", one(H3, stream="s3_gauss_stationary", variant="open", segment="0", method="R4")["mean_jaccard"],
    F3, H3, "S3 `open`: R4 top-3 Jaccard at lag 200")
WV = "wf3_relevance/evidence/validity.csv"
for seg, tag in (("0", "before"), ("1", "after")):
    pr = [float(r["precision"]) for r in rows(WV)
          if r["stream"] == "s1_gauss_abrupt" and r["variant"] == "open" and r["segment"] == seg and r["method"] == "R3"]
    add(f"wf3-s1-r3-prec-{tag}", sum(pr) / len(pr), F2, WV, f"S1 `open`: R3 top-3 precision {tag} the drift (mean of seeds)")
# WF3: first vs last valid local window of each rule
FL = "wf3_relevance/evidence/first_last_summary.csv"
for stream, s in (("s1_gauss_abrupt", "s1"), ("s3_gauss_stationary", "s3")):
    for variant in ("open", "ref"):
        r = one(FL, stream=stream, variant=variant)
        add(f"wf3-fl-{s}-{variant}", r["mean_jaccard"], F2, FL, f"{s.upper()} `{variant}`: top-3 Jaccard, first vs last local window of a rule")
        add(f"wf3-fl-{s}-{variant}-n", r["run_rule_pairs"], "int", FL, f"{s.upper()} `{variant}`: rules with two valid local windows")
# WF5: first vs last 1,000-sample window
W5W = "wf5_windows/results/windows_per_run.csv"


def w5(stream, col):
    return [float(r[col]) for r in rows(W5W) if r["stream"] == stream and r[col] != ""]


def mean(xs):
    return sum(xs) / len(xs)


for s, tag in (("S1", "s1"), ("S2", "s2"), ("S3", "s3"), ("S4", "s4"), ("Elec2", "elec2")):
    add(f"wf5-{tag}-fl-jac", mean(w5(s, "first_last_jaccard")), F3, W5W, f"{s}: top-k Jaccard, first vs last 1,000-sample window (mean)")
for s, tag in (("S1", "s1"), ("S3", "s3"), ("Elec2", "elec2")):
    add(f"wf5-{tag}-consec-jac-min", min(w5(s, "consec_jaccard_min")), F3, W5W,
        f"{s}: lowest Jaccard between consecutive windows within a concept (min over runs)")
add("wf5-s1-pre-last-jac", mean(w5("S1", "pre_last_jaccard")), F3, W5W, "S1: last pre-drift window vs last window, Jaccard")
add("wf5-s1-fl-wtau", mean(w5("S1", "first_last_wtau")), F2, W5W, "S1: weighted τ, first vs last window (mean)")
wt3 = w5("S3", "first_last_wtau")
add("wf5-s3-fl-wtau", mean(wt3), F2, W5W, "S3: weighted τ, first vs last window (mean)")
add("wf5-s3-fl-wtau-sd", math.sqrt(sum((x - mean(wt3)) ** 2 for x in wt3) / (len(wt3) - 1)), F2, W5W, "S3: SD over seeds")

# ---------------------------------------------------------------- Elec2 baselines (WF4)
section("Elec2 trivial baselines (WF4; Elec2 with `date`, causal min-max)")
E4 = "wf4_baseline_q4/results/elec2_descriptive_summary.csv"
for variant, key in (("FULL", "elec2-full-acc"), ("NoChange", "elec2-nochange-acc"), ("MajorityClass", "elec2-majority-acc")):
    add(key, one(E4, variant=variant)["acc_mean_pct"], F2, E4, f"Elec2 {variant} prequential accuracy, %")


# ---------------------------------------------------------------- Table 1 and output
def val(key):
    return next(e["md"] for e in ENTRIES if e["key"] == key)


def table1():
    v = val
    return [
        "| SQ | Primary metric | Result | Verdict |", "|---|---|---|---|",
        f"| SQ1 stability | Top-3 Jaccard of R1 at lag 200, Elec2 vs {v('sq1-n-shuffles')} shuffled copies | "
        f"{v('sq1-elec2-jac')} vs {v('sq1-shuf-jac')} ± {v('sq1-shuf-jac-sd')}, exact p = {v('sq1-p')} | "
        f"Elec2 less stable than its shuffled copies; S1 and S3 (Gaussian, 10 seeds): {v('sq1-s1-jac')} and {v('sq1-s3-jac')} |",
        f"| SQ2 drift sensitivity | R1 ranking recovery on S1, samples | {v('sq2-s1-rec')} ± {v('sq2-s1-rec-sd')} "
        f"({v('sq2-s1-rec-n')}/10 recovered); S2 from the drift point {v('sq2-s2-rec')} ± {v('sq2-s2-rec-sd')} | "
        "within the predicted 100–250; grows with the window |",
        f"| SQ3 validity | R1 top-3 precision on S1, clean segments | {v('sq3-s1-r1-prec')} "
        f"({v('sq3-s1-r1-prec-seeds')}/10 seeds) | valid for mean-shift relevance |",
        f"| SQ4 information content | Accuracy, `open` FULL − SHUFFLED_W, pp | S1 {v('sq4-s1-shuf-loss')}, "
        f"S2 {v('sq4-s2-shuf-loss')}, S3 {v('sq4-s3-shuf-loss')} (10/10 seeds each; Holm p = {v('sq4-s1-shuf-holm')}) | "
        "the weights carry information the model uses (H5) |",
    ]


def inputs_commit():
    """Last commit that changed any input file (not this script, which would never reach a fixed point), so rerunning at a later commit with the same inputs
    rewrites paper_numbers.md byte for byte (reproduce.py --stage check expects a clean `git status`)."""
    paths = sorted({e["source"] for e in ENTRIES if (ROOT / e["source"]).exists()})
    out = subprocess.run(["git", "log", "-1", "--format=%h", "--", *paths], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() or "unknown (no git history)"


def main():
    git = inputs_commit()
    L = ["# Paper numbers", "",
         f"Generated by `paper/make_numbers.py`; its inputs were last changed at commit {git} (plus any uncommitted results). "
         "Do not edit by hand: change the script or rerun the experiment, then rerun the script. In LaTeX use `\\pn{key}`.", "",
         "## Table 1", ""] + table1()
    for sec in SECTIONS:
        L += ["", f"## {sec}", "", "| Key | Value | What | Source |", "|---|---|---|---|"]
        L += [f"| `{e['key']}` | {e['md']} | {e['desc']} | `{e['source']}` |" for e in ENTRIES if e["section"] == sec]
    (OUT / "paper_numbers.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    T = ["% Generated by paper/make_numbers.py -- do not edit. Usage: \\pn{key}.",
         "\\providecommand{\\pn}[1]{\\ifcsname pn@#1\\endcsname\\csname pn@#1\\endcsname\\else\\textbf{??#1??}\\fi}"]
    for sec in SECTIONS:
        T += ["", f"% {sec}"]
        T += [f"\\expandafter\\def\\csname pn@{e['key']}\\endcsname{{{e['tex']}}}" for e in ENTRIES if e["section"] == sec]
    (OUT / "numbers.tex").write_text("\n".join(T) + "\n", encoding="utf-8")
    print(f"{len(ENTRIES)} numbers in {len(SECTIONS)} sections -> paper/paper_numbers.md, paper/numbers.tex")

    # every \pn{key} used in paper/sections/*.tex must exist
    import re
    pat = re.compile(re.escape("\\pn{") + r"([^}]*)\}")
    no_comments = lambda s: re.sub(r"(?<!\\)%.*", "", s)
    used = {k for f in (OUT / "sections").glob("*.tex") for k in pat.findall(no_comments(f.read_text(encoding="utf-8")))}
    missing = sorted(used - {e["key"] for e in ENTRIES})
    print(f"{len(used)} keys used in paper/sections/; missing: {missing or 'none'}")
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
