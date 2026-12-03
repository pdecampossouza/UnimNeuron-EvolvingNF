# WF1 — Figure 3: identifying versus incorporating relevance

R1 and aggregated R3 identify the new relevant feature set before predictive
accuracy recovers in all three seeds with observed accuracy recovery. In the
other seven seeds, both rankings recover before accuracy follow-up ends at
10,000 samples after drift. Thus, the temporal ordering is supported across all
ten S1 `open` seeds within the observed horizon. This statement applies to R1
and R3 identification; R4 does not recover within follow-up in any seed.

## Research question

After abrupt concept drift, does identifying the new relevant feature set
precede predictive adaptation, and do the model's stored rule weights track
that identification?

## Provenance and reproducibility

The analysis reads existing results only; no model is trained or experiment
rerun. The population is `s1_gauss_abrupt`, variant `open`, seeds 0–9.

- R1 and accuracy: [`results_wf2/s1_gauss_abrupt/open/seed_{0..9}/metrics.json`](../results_wf2/s1_gauss_abrupt/open/),
  with each run's `meta.json` used to check stream parameters, model parameters,
  seed, drift position, zero transition width, dimensions and stream length.
- R3 and R4: [`wf3_relevance/evidence/ranking_recovery.csv`](../wf3_relevance/evidence/ranking_recovery.csv),
  restricted to the same stream and variant, and methods `R3_mean` and `R4`.
  R2 and window studies are excluded. WF3's R1 entries are used only as a
  cross-workflow consistency check, matched to WF2 by seed.
- Definitions: [`PROTOCOL.md`, §10](../PROTOCOL.md),
  [`configs/protocol/s1_gauss_abrupt.json`](../configs/protocol/s1_gauss_abrupt.json),
  [`relevance/analysis.py`](../relevance/analysis.py),
  [`relevance/recovery.py`](../relevance/recovery.py),
  [`relevance/metrics.py`](../relevance/metrics.py),
  [`wf3_relevance/analyze.py`](../wf3_relevance/analyze.py),
  [`wf3_relevance/collect.py`](../wf3_relevance/collect.py), and
  [`wf3_relevance/README.md`](../wf3_relevance/README.md).

The script requires exactly one entry per expected seed and measure. It checks
all 40 measurements against the supplied independent reference table; the table
is used only for assertions, never to populate plots or output observations.
There are **no discrepancies** from the reference values. Source-file SHA-256
hashes, exact summaries and per-seed accuracy drops are in [`summary.json`](summary.json).

Run from the repository root using the existing environment:

```powershell
.venv/Scripts/python.exe -m wf1_adaptation.figure3_recovery
.venv/Scripts/python.exe -m pytest -q tests/test_wf1_adaptation.py
.venv/Scripts/python.exe -m pytest -q
```

The analysis generates [`recovery_by_seed.csv`](recovery_by_seed.csv),
[`summary.json`](summary.json), [`figure3_recovery.pdf`](figure3_recovery.pdf), and
[`figure3_recovery.png`](figure3_recovery.png). This findings file is maintained
as explanatory text, rather than overwritten by the script. Source evidence
remains read-only. No packages were installed.

## Metric definitions and temporal alignment

S1 has 20,000 samples, with abrupt drift after sample 10,000: relevant features
change from {0,1,2} to {5,6,7}. The transition width is zero. WF2 times recovery
from transition end; WF3 times it from the drift point. These anchors coincide
at 10,000 for this stream. Both use one-based sample counts and 50-sample
checkpoints, giving a common 10,000-sample post-drift observation horizon.

All ranking measures require tie-aware precision@3 against the new ground truth
to equal 1 for three consecutive post-drift checkpoints. Recovery is recorded
at the **first** checkpoint in that sequence, not its confirmation two
checkpoints later. It is a first sustained threshold crossing, not a guarantee
of permanent recovery or absence of later deterioration.

- **R1** is the global separability estimate from the most recent 200 labelled
  samples, refreshed every 50 samples. It measures global relevance identification.
- **R3** in the figure denotes `R3_mean`: the window-count-weighted mean of valid
  rule-local separability vectors. Each local window contains the last 200 wins
  of its rule and needs at least 20 wins and two classes. It is a diagnostic
  aggregate, not a claim that every individual rule has recovered; local windows
  can cover different, longer periods of stream time.
- **R4** is the support-weighted mean of stored `rule.w`. Those weights enter
  inference and are copied from R1 at rule creation and updated on merges.
  R4 is an aggregate proxy for incorporated relevance, rather than a direct
  measurement of the full prediction computation or each rule's recovery.
- **Accuracy** uses 500-sample windowed accuracy. The reference level is its
  mean over checkpoints in (9,000, 10,000]. The trough is the minimum within
  the first 1,000 samples after drift. Starting at that trough, recovery is
  the first of three consecutive checkpoints at or above reference minus 0.02,
  again reported relative to the drift anchor. Accuracy drop is reference
  minus trough, in accuracy units.

These durations are temporally comparable but their endpoints are conceptually
different: perfect feature-set identification versus return near a predictive
baseline. Shared persistence and units do not make their thresholds equivalent.
Window lengths also differ, so the comparison is descriptive rather than an
estimate of a common latent recovery rate.

WF3 raw runs and their metadata are unavailable in this checkout. Its CSV has
no explicit drift-anchor column. WF3 alignment therefore rests on the protocol,
the inspected generation/analysis code, and exact per-seed agreement of WF3 R1
with WF2 R1. This is strong consistency evidence, not an independent raw-data
verification of WF3 provenance. The script checks all available WF2 metadata
and the protocol anchor and rejects changes; it cannot verify absent WF3 metadata.

## Results

All times below are samples after drift. SD is the sample SD (denominator n−1).
Means and SDs use **observed recoveries only**; censoring limits never enter them.

| Measure | Recovered | Right-censored | Observed recovery mean ± SD |
|---|---:|---:|---:|
| R1 | 10/10 | 0/10 | 145.0 ± 15.8 |
| R3 (`R3_mean`) | 10/10 | 0/10 | 2635.0 ± 261.5 |
| R4 | 0/10 | 10/10 | Undefined: no observed recoveries |
| Accuracy | 3/10 | 7/10 | 9300.0 ± 396.9 (conditional on recovery, n=3) |

Accuracy recovery is observed at 9,600, 9,450 and 8,850 samples in seeds 3, 6
and 9, respectively. The other seven accuracy observations and all ten R4
observations are right-censored at 10,000 samples. Missing recovery values
remain blank in the CSV; `recovered=False` and `censoring_time=10000` distinguish
them from observed events. For recovered observations, `censoring_time` is blank:
the upstream `censored_time` field equals the event time in those records and
is not itself a censoring boundary.

Mean accuracy drop across all ten seeds is **0.1274 ± 0.0246**, or
**12.74 ± 2.46 percentage points**. This is independent of whether recovery
was observed.

Seed-matched checks confirm:

- R1 recovers before accuracy in all 3 seeds with observed accuracy recovery.
- R1 recovers before the accuracy censoring boundary in all 7 other seeds.
- The same two statements hold for R3 (3/3 and 7/7).

Early identification of relevance does not necessarily translate into early
predictive adaptation. A censored observation means that the criterion was not
observed within follow-up; it does not mean recovery occurred at 10,000 or
could never occur later. The conditional accuracy mean is not a ten-seed mean
or an estimate of the uncensored population mean. No significance test treats
censored observations as exact recovery times. Although the existing protocol
mentions such a substitution for Wilcoxon tests, this analysis follows the
requested censoring-aware descriptive scope and performs no such test.

## Figure 3 and IEEE caption

The vector PDF is 3.5 inches wide for IEEE single-column placement; the PNG is
600 dpi (2100 × 1590 pixels). Each measure has one mark per seed, with the same
deterministic seed offsets in every row. Circles indicate observed events;
rightward arrows start at the censoring boundary, and their length is a visual
symbol rather than an estimated delay. The ten R4 arrows are vertically
separated and explicitly counted. The x-axis is linear; arrow extensions beyond
10,000 do not imply additional follow-up. Small offsets show multiplicity and
have no quantitative meaning on the categorical axis.

**Fig. 3.** Relevance identification precedes predictive adaptation after abrupt
concept drift in S1 (`open`, ten seeds). Recovery times are samples after drift
at sample 10,000. R1, R3 (the window-count-weighted local diagnostic aggregate),
and R4 require perfect top-3 precision for three consecutive checkpoints;
accuracy requires three checkpoints within 0.02 of its pre-drift baseline
after the post-drift trough. Circles mark observed recovery and rightward arrows
mark right-censoring at the 10,000-sample follow-up boundary. Each row contains
one observation per seed, separated by deterministic vertical offsets. R1 and
R3 recover in all seeds; accuracy recovers in three, while R4 recovery remains
unobserved in all ten. Censoring boundaries are not recovery times.

## Discussion paragraph

On S1 with abrupt drift, global relevance identification recovered after
145 ± 16 samples and aggregated rule-local relevance after 2635 ± 261 samples
(mean ± sample SD; ten seeds). Both preceded predictive recovery in all three
seeds where it was observed and recovered before follow-up ended in the seven
remaining seeds. Meanwhile, stored rule-weight relevance (R4) remained
unrecovered throughout follow-up in every seed. This separation suggests that
rapidly detecting relevant features need not lead to rapid predictive adaptation.
Delayed incorporation into stored rule weights is a plausible mechanism, but
these observations do not establish that R4 alone causes delayed accuracy
recovery. The different recovery criteria and finite observation horizon limit
direct comparisons of the underlying adaptation processes.

## Limitations and verification scope

Ten seeds on a single fixed synthetic stream and one model variant provide
limited generalizability. Seven accuracy recoveries and every R4 recovery time
are unknown beyond the finite horizon. Different windows, diagnostic aggregation,
coverage of valid local rules, and the distinction between measured relevance
and weights used by inference limit mechanistic interpretation. Establishing a
causal role for weight incorporation would require an intervention or controlled
ablation, not this temporal ordering alone.

The lightweight tests independently recompute WF2 R1 and accuracy recovery and
accuracy drop from saved checkpoint arrays without using the original precision
or recovery helpers. They also check the reference values, counts, seed joins,
missing inputs, duplicates, malformed values, drift-anchor mismatches and bytewise
determinism of CSV, JSON, PDF and PNG across repeated exports. WF3 R3/R4 are
validated against their saved evidence and definitions, not recomputed from
unavailable raw runs. The PNG was visually inspected for marks, labels,
censoring arrows and clipping at its intended single-column dimensions.

Validation in the repository `.venv`: the dedicated suite passed **29 tests**;
the complete repository suite passed **142 tests in 90.88 s**, with no failures.
The analysis command completed successfully. `git diff --check` passed;
`git diff --stat` was empty because this contribution consists entirely of new,
untracked files. No existing scientific code or WF2/WF3 result was changed,
and nothing was staged, committed or pushed.
