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
    r = one(D2, stream=name, variant="open", metric="acc/recovery_censored/drift1")
    add(f"sq2-{s}-acc-recovered", r["recovered"], "int", D2, f"{s.upper()} `open`: seeds whose accuracy recovered (of 10)")
    r4 = one(D2, stream=name, variant="open", metric="recovery_censored/A/drift1")
    add(f"sq2-{s}-r4-recovered", r4["recovered"], "int", D2, f"{s.upper()} `open`: seeds where R4 recovered (of 10)")
c = starts(C2, "comparison", "s1_gauss_abrupt/open: R1 vs accuracy recovery")
add("sq2-rank-before-acc-p", c["wilcoxon_p"], "p", C2, "S1 `open`: R1 recovers before accuracy, Wilcoxon p")
add("sq2-rank-before-acc-holm", c["holm_p"], "p", C2, "same, Holm p")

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
section("SQ4 information content (rerun on protocol streams, 30 Nov)")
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

# ---------------------------------------------------------------- WF3: local relevance (H3, H6)
section("WF3 local relevance (H3, H6)")
H6 = "wf3_relevance/evidence/h6_open.csv"
r3 = [float(r["R3_mean_recovery"]) for r in rows(H6) if r["R3_mean_recovered"] == "True"]
m3 = sum(r3) / len(r3)
add("wf3-r3-rec", m3, "int", H6, "S1 `open`: R3 (weighted mean of local scores) recovery, samples")
add("wf3-r3-rec-sd", math.sqrt(sum((x - m3) ** 2 for x in r3) / (len(r3) - 1)), "int", H6, "same, SD")
add("wf3-r4-censored", sum(r["R4_recovered"] == "False" for r in rows(H6)), "int", H6, "S1 `open`: seeds where R4 never recovered (of 10)")
add("wf3-r4-censor-limit", rows(H6)[0]["R4_censor_limit"], "int", H6, "R4 censoring limit, samples after the drift")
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


def main():
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    L = ["# Paper numbers", "",
         f"Generated by `paper/make_numbers.py` from the result files at commit {git} (plus any uncommitted results). "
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
