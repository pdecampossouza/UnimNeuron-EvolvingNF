# T17 Protocol: feature-relevance stability in UnimNeuron

**Group 17 · Theme 17 (Track D: interpretability and structural explanation)**
**Status: approved by the team on 3 Dec 2026, after the results were known.** The draft was written at the
kick-off (commit `441bbbb`, 20 Nov 2026; protocol configs and the learnability pilot in `ba76bca`, the same day).
The plan was to freeze it by tagging the approved commit `protocol-freeze`; **that tag was never created**. The
first protocol runs were committed on 21–22 Nov. Every change after the draft is in
[§14 Deviations](#14-deviations), with the date it was made or logged and whether results were already known. The
team approved the protocol and all §14 rows together on 3 Dec 2026. Nothing here may be changed because of a
result.

---

## 1. Research question, sub-questions and hypotheses

**Near-final RQ.** Does UnimNeuron's class-separability feature relevance (global window, recursive and
per-rule local) remain stable in stationary segments and re-orient to the true relevant features after drift,
compared with stationary/shuffled controls and a shuffled-weights ablation, under abrupt and gradual
feature-relevance drift, as measured by top-k overlap and weighted rank correlation across lags, top-k
precision against ground truth, and ranking recovery time?

| SQ | Question | Primary metric (expected direction) | Owner |
|---|---|---|---|
| SQ1 stability | How much do relevance rankings fluctuate when nothing changes? | Top-k Jaccard of R1 at lag 200: **Elec2 vs shuffled Elec2** (Elec2 lower = real temporal change on top of noise) | WF1 Minês |
| SQ2 drift sensitivity | After drift, how fast does the ranking re-orient? | Ranking recovery time of R1 on S1 (expected 100–250 samples for the 200-sample window, growing with window size) | WF2 Bruno + Luis |
| SQ3 validity | Do the weights rank the truly relevant features first? | Top-k precision of R1 after warm-up in the clean segments of S1 (expected 1 for mean-shift relevance) | WF2 Luis |
| SQ4 information content | Do the weights carry information the model uses? | Mean prequential accuracy, `open` FULL vs `open` SHUFFLED_W, predictive streams only (FULL > SHUFFLED_W if they do) | WF4 Diogo |

Everything else in §5 is secondary and reported as such.

**Hypotheses**
- **H1 (stability):** in stationary segments the top-k set of R1 is stable (Jaccard ≈ 1 at lags ≥ 200). The
  ordering of irrelevant features is noise (τ-b over all features stays well below 1, equally on the control).
- **H2 (drift sensitivity):** after an abrupt relevance swap, R1 reaches top-k precision 1 against the new truth
  within 100–250 samples (window 200), and the delay grows with the window size.
- **H3 (global vs local):** per-rule local relevance (R3) is less stable than global relevance (R1).
- **H4 (validity):** after warm-up, relevant features rank above irrelevant ones (top-k precision 1, AUC 1)
  when relevance shows up as a class-mean difference; it fails when it does not (Agrawal F0, §6).
- **H5 (information content):** with `open`, shuffling the weights (SHUFFLED_W) lowers accuracy.
- **H6 (outdated explanations):** after drift, the weights the rules actually use (R4) lag behind R1/R3.

Negative or inconclusive results are valid findings if the protocol is followed.

## 2. What the baseline does (read from the code)

Facts that the protocol depends on. Line numbers of `ENF_UnimNeuron_Safe.py` are those of the upstream file, which is byte-identical in this repository (`tests/test_baseline_unchanged.py`); those of `exp_sota_comparison.py` are those of the repository version (one guarded import, `docs/baseline_vs_upstream.diff`).

- **Global weights** `current_feature_weights` ([ENF_UnimNeuron_Safe.py:85](ENF_UnimNeuron_Safe.py)): a
  between/within-class variance ratio per feature over the **last 200 samples**, recomputed when
  `K % 50 == 0` (line 277), floored at 0.2 and scaled so the maximum is 1 (lines 113–114). They depend only on the
  data, not on the model state.
- **Rule weights** `rule.w` are a copy of the global weights when the rule is created (line 283) and change only
  when rules merge.
- **The rule cap freezes the rule base.** With `max_rules=5`, a new rule has support 1 and is the one pruned
  (`argmin(support)`, line 292). Measured with `RuleEventCounter` on configs/mve.json (20,000 samples, seeds
  0–2): about 19,800 rules created per run, of which **99.9 % were pruned in the same step**. Merging
  never fires (`min_rules_for_merge=5`). The surviving rules are created in the first ~20 samples with uniform
  weights `1/d`.
- `safe_threshold`, `min_firing_for_update` and `drift_sensitivity`, passed by the baseline scripts, are
  **ignored** (`**kwargs`, line 165). The configs keep them to mirror the baseline exactly.
- The model is **deterministic** (`self.rng` is never used): seeds only change the stream.
- The baseline's `min_max_scale` ([exp_sota_comparison.py:398](exp_sota_comparison.py)) uses the whole stream:
  **future-information leakage**. Not used here (§8).
- `exp_sota_comparison.py:112` imports `enfs_uni0_evolving`, which is not in the repository (WF4 fixes this
  without editing the baseline).

## 3. Relevance definitions

| Id | Name | Definition | Where | Priority |
|---|---|---|---|---|
| R1 | Global window | `model.current_feature_weights` (copy, read-only) | `relevance/extract.py` (`G`) | Must, done |
| R2 | Recursive feature distances | Per-class running mean/variance with forgetting λ ∈ {0.99, 0.995, 1.0}; per feature, between-class distance ÷ within-class spread, mapped to [0, 1]; updated only after the prediction | `wf3_relevance/collect.py` | Should |
| R3 | Local per rule | R1's formula on a 200-point window of the samples each rule wins (highest activation); NaN if < 20 points or one class; coverage logged | `wf3_relevance/collect.py` | Must |
| R4 | Effective (rule base) | Support-weighted mean of `rule.w` = what prediction uses | `relevance/extract.py` (`A`) | Must, done |
| R5 | Permutation importance | Accuracy drop when one feature is permuted on the last 200 seen samples, every 500 samples, prediction only, separate RNG, 5 repeats | WF2 | Could |

## 4. Checkpoints and windows

- A checkpoint is taken right after `partial_fit` whenever `t + 1 = K` is a multiple of **50**, which is
  when the model refreshes R1. Checkpoints in between would only repeat values.
- **WF3:** analysis skips the first 500 samples. H3 matches a rule to itself at lag 200 in stream time.
  H6 compares R1, R4 and the mean of valid R3 vectors weighted by their window sizes.
- **Clean checkpoints:** the R1 buffer (200 samples) must contain data from one concept only. This means
  at least `warmup_flush = 200` samples after the start of the segment, and no sample from a gradual
  transition. Stability and validity use clean checkpoints only.
- **Lags** for stability: 50, 200, 500 and 2,000 samples. Lag 50 is reported but flagged, because consecutive
  snapshots share 150 of 200 samples. Lag 200 is the first lag with disjoint buffers.
- **Window analysis (WF5):** non-overlapping windows of 1,000 samples, mean relevance per window; compare
  consecutive windows, the first vs the last window, and, on drift streams, the last window before the drift
  vs the last window.

## 5. Metrics

**Primary:** one per SQ (§1).
**Secondary:**
- *Stability:* weighted τ (`scipy.stats.weightedtau`, top-weighted), τ-b over all features, Spearman,
  per-feature variance in clean segments, top-k switch rate per 1,000 samples, between-seed vs within-run
  agreement. τ-b over all features measures mostly the random order of irrelevant features (§13), so it is
  never used alone.
- *Validity:* ROC-AUC of the weights vs the ground-truth mask.
- *Drift:* restabilisation time (WF5): weighted τ at lag 200 back above the 10th percentile of its pre-drift
  values for 3 checkpoints in a row.
- *Predictive:* cumulative and 500-sample windowed accuracy and macro-F1; accuracy drop and recovery (§10).
- *Structural:* rule count, rule creations / prunings / newborn prunings / merges (`RuleEventCounter`).
- *Resources:* processing time per sample, logging overhead, peak memory (WF4, tracemalloc).

`k` = number of truly relevant features (3 on S1/S2/S3/S1u/S3u/S6, 2 on S4) and 3 on Elec2. On S5 the two
concepts have relevant sets of different sizes, so k is the size of the active concept's set (`topk: "truth"`).
Top-k precision is tie-aware: ties at the k-th place count at their expected value, so uniform weights score
chance, never 1.

## 6. Streams

All synthetic streams: n = 20,000, seeds 0–9 (seed = generator seed, stream order fixed by it), fixed known
bounds (no data-dependent scaling), ground-truth relevance mask per time step. Configs in
[configs/protocol/](configs/protocol).

| Id | Config | Stream | Relevant set | Role (§7) |
|---|---|---|---|---|
| S1 | `s1_gauss_abrupt` | Gaussian mean shift (sd 0.12, class means 0.5 ± δ/2 on relevant features, clipped to [0,1]), d = 10 | {0,1,2} → {5,6,7} at 10,000, abrupt | predictive (δ = 0.3) |
| S1u | `s1u_uniform_abrupt` | Uniform features, y = 1[sum of relevant > 1.5] (Minês's stream, = configs/mve.json) | {0,1,2} → {5,6,7} at 10,000 | relevance-only |
| S2 | `s2_gauss_gradual` | S1 with sigmoid transition of width 1,000 (as river's ConceptDriftStream) | same; transition 9,500–10,500 | predictive (δ = 0.3) |
| S3 | `s3_gauss_stationary` | S1's first concept only | {0,1,2} | predictive (δ = 0.3) |
| S3u | `s3u_uniform_stationary` | S1u's first concept only (= configs/stationary_control.json) | {0,1,2} | relevance-only |
| S4 | `s4_sea_drift` | SEA, x ∈ U[0,10]³ (divided by 10), y = 1[x0 + x1 > θ], θ 8 → 7 at 10,000 | {0,1} throughout (negative control) | relevance-only |
| S5 | `s5_agrawal_pair` | river Agrawal (balance_classes off, no perturbation), fixed generator bounds; labelling function F0 → F6 at 10,000, abrupt (chosen by the rule below) | {age} → {salary, commission, loan} | relevance-only (Agrawal pilot: `open` margin over the majority class 0.0 pp on F0, -0.9 pp on F2, +2.7 pp on F6; threshold +5 pp; `results_wf2/pilot_agrawal.json`) |
| S5-F0 | `s5f0_agrawal_f0` | Agrawal F0 alone, stationary: the documented failure case | {age} | relevance-only |
| S6 | `s6_gauss_copy` | S1 plus x10 = clip(x0 + N(0, 0.02), 0, 1), a non-causal copy with its own random generator (S1's columns and labels unchanged) | {0,1,2} → {5,6,7}; x10 never | predictive (δ = 0.3) |
| E | `elec2` | river Elec2, first 10,000 samples in real order, `date` dropped, expanding min-max | unknown | descriptive (SQ1) |
| E-sh | `elec2_shuffled` | E shuffled (seed = permutation) | unknown | noise floor for E |

**Agrawal selection rule (S5, fixed now, run by WF2):** run the oracle check (R1's formula on 100,000
stationary samples per function). Choose the two functions whose relevant sets (from the generator code) are
detected with top-k precision 1 and are disjoint; ties go to the lowest function index. Function 0 is
reported as a documented failure case: age matters in a non-monotone way that a class-mean ratio cannot see.

**Outcome (23 Nov, [results_wf2/oracle/](results_wf2/oracle)):** seed 99, 100,000 samples per concept.
- Detected with top-k precision 1: F0, F2, F4, F6, F7 (and both halves of S1, both SEA concepts). Not
  detected: F1, F3, F5, F8, F9.
- Valid disjoint pairs: (F0, F6), (F0, F7), (F2, F6). The rule (lowest index) selects **F0 → F6**.
- F0 was expected to be invisible, but river draws age as an integer from 20 to 80, so the class means
  differ by 0.74 years and the statistic ranks age first on 100,000 samples. On 200-sample windows age is
  ranked first only 40% of the time: F0 fails through the second failure mode (§12, a noisy 200-sample
  estimate), not the first.
- Because the protocol also called F0 the failure case, F2 → F6 (the lowest valid pair without F0) is run
  as a labelled sensitivity analysis (`configs/wf2/s5b_agrawal_f2_f6.json`). Which pair is reported as S5
  is a team decision (§14).

## 7. Learnability rule and pilot outcome

Accuracy-based claims (accuracy recovery, SQ4) are made only on **predictive** streams. The rule was
fixed before the pilot ran ([experiments/pilot_learnability.py](experiments/pilot_learnability.py)):
- Seed 99 only (never used in experiments) and accuracy only; relevance is not looked at.
- Each family is tested on its stationary version, n = 20,000.
- A family is *predictive* if `open` (`max_rules=None`) beats the majority-class rate by ≥ 5 percentage
  points.
- Gaussian δ = the smallest of 0.3 / 0.4 / 0.5 that passes.

**Pilot outcome** (20 Nov 2026; [results_pilot/pilot.csv](results_pilot/pilot.csv),
[pilot_decision.json](results_pilot/pilot_decision.json)):

| Stream (stationary, seed 99) | `ref` accuracy | `open` accuracy | Majority | `open` margin | Role |
|---|---|---|---|---|---|
| Gaussian δ = 0.3 | 0.494 | **0.627** | 0.501 | +12.6 pp | **predictive → δ = 0.3** |
| Gaussian δ = 0.4 | 0.494 | 0.726 | 0.501 | +22.5 pp | (not needed) |
| Gaussian δ = 0.5 | 0.495 | 0.650 | 0.501 | +14.9 pp | (not needed) |
| Uniform sum (S1u/S3u) | 0.505 | 0.512 | 0.501 | +1.1 pp | relevance-only |
| SEA variant 0 (S4) | 0.678 | 0.678 | 0.678 | 0.0 pp | relevance-only |

- `ref` is at majority level on every stream, which is consistent with the frozen rule base (§2).
- Only the Gaussian family supports accuracy-based claims, and only with `open`.
- Accuracy is not monotone in δ (0.4 > 0.5). This is recorded, not acted on: the rule picks the smallest
  passing δ.
- Elec2 was not piloted (it needs `river`). It stays relevance-only until WF4's majority/no-change check
  says otherwise.

## 8. Preprocessing and leakage

- Synthetic streams are generated inside fixed bounds; no scaling is fitted to data.
- Real streams use **expanding min-max**: sample t is scaled with the minimum and maximum of samples 0..t
  only. Its label is never used before its prediction.
- Prequential order: predict, then `partial_fit` (t = 0 predicts class 0), exactly as
  `prequential_nf_generic`. `tests/test_nonintrusive.py` checks that flipping the label at t changes no
  prediction up to t.

## 9. Model variants

| Variant | Settings | Purpose |
|---|---|---|
| `ref` | baseline settings (`max_rules=5`, `tau_merge=0.62`, ignored kwargs kept) | the published configuration; structural finding (frozen rule base) |
| `open` | as `ref` with `max_rules=None` | rules created after t = 50 survive, so rule weights can change |
| NO_W (WF4) | weights set to 1 after every `partial_fit` (as `exp_ablation.py`) | tests weight *scale* + information together |
| SHUFFLED_W (WF4) | the weights in a fixed random order: one derangement per run, drawn from a separate RNG seeded with the run's seed (no feature keeps its own weight), applied when rules are created, updated and merged (`wf4_baseline_q4/wrappers.py`) | same scale, no information → SQ4 primary |

Ablations are wrappers around the unmodified model. The model files are byte-identical to upstream commit `46332f7` (`tests/test_baseline_unchanged.py`). The only change to a baseline file is the guarded optional import in `exp_sota_comparison.py`, needed to run it (`docs/baseline_vs_upstream.diff`). Explanatory comments and one docstring that WF3 had added to `ENF_UnimNeuron_Safe.py` (commit `038f2ed`, no code change) were removed on 3 Dec (§14).

## 10. Drift ground truth, recovery and censoring

- **Synthetic:** drift positions and widths come from the generator. A gradual transition is
  [dp − w/2, dp + w/2]. Checkpoints whose buffer touches it are excluded from stability and validity, and
  recovery is counted from the **end** of the transition.
- **Elec2:** no ground truth. ADWIN (δ = 0.002) on the `ref` error stream gives estimated change points,
  used only as an overlay in descriptive plots. No recovery claims on Elec2.
- **Ranking recovery:** first checkpoint after the drift (or transition end) where top-k precision vs the
  new truth = 1 for **3 checkpoints in a row**.
  - Timed from the transition end, a gradual drift has a floor of one checkpoint (50 samples) and cannot
    show a ranking that re-oriented during the transition. Abrupt and gradual drifts are therefore
    compared with `recovery_from_dp/*`: the same rule, timed from the drift point (the transition
    midpoint). For an abrupt drift the two are identical. (§14, 23 Nov.)
- **Accuracy recovery** (predictive streams only):
  - Pre-drift level = mean 500-window accuracy over the last 1,000 samples before the drift (or
    transition start).
  - Trough = minimum within 1,000 samples after the drift.
  - Recovered = the first point from the trough on where windowed accuracy ≥ pre-drift − 0.02 for
    **3 checkpoints in a row**.
- **Censoring:** if never reached, the run is censored at the end of the segment. Report the % censored, use
  the censoring value (`recovery_censored/*`) in a Wilcoxon test, and add a sign test as a check.

## 11. Statistical plan

- 10 seeds (0–9). Report mean ± SD and a 95 % bootstrap CI (10,000 resamples) of the per-seed values.
- Elec2 has one real order. Its CI uses a block bootstrap over checkpoints, with blocks of 500 samples.
- **Paired comparisons** (same seed = same stream): Wilcoxon signed-rank + matched-pairs rank-biserial
  effect size, Holm correction within each SQ. With 10 seeds the smallest two-sided p is 0.002 (5 seeds
  could never reach 0.05).
- **SQ1 noise floor:** compare Elec2 with the 10 shuffled-Elec2 values (empirical percentile).
  - S3 within-run vs between-seed agreement is a sanity check only. For a window statistic on an iid
    stream the two match by construction.

## 12. Are the relevance scores meaningful?

- Ground-truth recovery on S1, S2 and S5 (SQ3).
- Negative controls:
  - S3 / S3u: nothing changes.
  - S4: accuracy can drop but the relevant set doesn't change. On S4, `recovery/*` is trivially the first
    checkpoint after the drift and is not reported. The check is that the top-2 set before and after the
    drift is identical (window analysis, WF5). Report macro-F1 next to accuracy on S4, because its classes
    are unbalanced (about 68/32 before the drift, 76/24 after).
  - Elec2 shuffled: no temporal structure.
- The oracle check separates two failure modes: the statistic can't see the feature, or the 200-sample
  estimate is noisy.
- R5 permutation importance is a model-based cross-check (Could).
- SHUFFLED_W tests whether the information in the weights matters for prediction.

## 13. Pre-registration status (what was seen before the protocol was written)

To be stated in the report. These results are **exploratory**; confirmatory results come only from
`configs/protocol/` with seeds 0–9, run after the protocol draft of 20 Nov (no `protocol-freeze` tag was made).
- `results_relevance/mve` and `results_relevance/stationary_control` (Minês, 19 Nov, `ref`, seeds 0–2,
  uniform-sum stream):
  - R1 top-3 precision 1.0 in both segments; ranking recovery 150 samples in every seed.
  - τ-b ≈ 0.47 at lags ≥ 200 on both streams, against top-3 Jaccard 1.0.
  - R4 frozen; accuracy ≈ 0.50.
- `results_q2/window_sensitivity` (Bruno, 19 Nov, `ref`, seeds 0–9, same stream): recovery 100 / 100 / 150 /
  310 / 580 samples for windows 50 / 100 / 200 / 500 / 1,000.
- Kick-off checks (20 Nov):
  - The `ref` model stays at chance on uniform-sum streams.
  - On a Gaussian mean-shift stream, `open` reached 0.612 against 0.506 majority (one run, not a protocol
    seed).
- WF4 exploratory SQ4 (Diogo, `wf4_baseline_q4/results/`, WF4's own S1–S4 + Elec2, `ref` and `open`, seeds 0–9, 2 pp gate):
  seen before the SQ4 rerun below. No stream was eligible; on the streams where the model collapses to the
  majority class, FULL, SHUFFLED_W and NO_W are identical or within 0.2 pp.
- SQ4 rerun on protocol S1–S3 (Gaussian, `open`, seeds 0–9, 5 pp gate): started after the WF4 results above were
  known. The first two seeds were looked at before the full run finished. Treat the SQ4 row as confirmatory only
  for the analysis fixed in §11, not for the choice of streams or gate.
- So H2's "100–250 samples" was derived from the mechanism and is *consistent with* the exploratory runs.
  The confirmatory tests of H2 are S1 (Gaussian), S2 (gradual) and the window-size scaling on S1.

## 14. Deviations

| Date | Section | Change | Reason | Approved by |
|---|---|---|---|---|
| 23 Nov (logged the same day, after the first WF2 runs of 22 Nov) | §10 | Added `recovery_from_dp/*` (recovery timed from the drift point) for comparing abrupt and gradual drift; the protocol metric is still reported. | On S2 the protocol metric was 50 in every seed: a one-checkpoint floor, because R1 re-oriented before the transition ended. Found in the PR #5 review. | team, 3 Dec 2026 (after the results were known) |
| 23 Nov (logged the same day, after the first WF2 runs of 22 Nov) | §13, §15 | Ran the window-size part of H2 on S1 (`configs/wf2/s1_window_study.json`, windows 50–1,000, `ref` settings, seeds 0–9). | H2's second part had only been run on the uniform stream (exploratory). | team, 3 Dec 2026 (after the results were known) |
| 23 Nov (logged the same day, after the first WF2 runs of 22 Nov) | §6 | S5 = Agrawal F0 → F6 by the frozen rule; F2 → F6 run as a sensitivity analysis. | The oracle check detected F0 (see §6 Outcome), which the protocol had expected to be invisible; the rule and the F0 statement then conflict. Decided with the approval of 3 Dec: F0 → F6 is the main pair and F2 → F6 the sensitivity pair, as in the paper. | team, 3 Dec 2026 (after the results were known) |
| 23 Nov (logged the same day, after the first WF2 runs of 22 Nov) | §5, §6 | S5 uses k = size of the active concept's relevant set; S6's "small noise" fixed at sd 0.02 (a sixth of the feature sd); oracle check on seed 99. | Values the protocol left open, fixed before the S5/S6 runs. | team, 3 Dec 2026 (after the results were known) |
| 24–25 Nov 2026 (made during the WF5 analysis, commits `e42800f` and `44c1a33`; logged 25 Nov) | §4 | WF5 clarification: window means use clean checkpoints only. | Excludes warm-up and mixed-concept buffers; extends the existing stability rule to window means. Made while the WF5 results were being produced (result-informed). | team, 3 Dec 2026 (after the results were known) |
| 24–25 Nov 2026 (made during the WF5 analysis, commits `e42800f` and `44c1a33`; logged 25 Nov) | §4 | WF5 clarification: last pre-drift window is the last full 1,000-sample window ending at or before transition start. | Prevents transition leakage, including on S2. Made while the WF5 results were being produced (result-informed). | team, 3 Dec 2026 (after the results were known) |
| 24–25 Nov 2026 (made during the WF5 analysis, commits `e42800f` and `44c1a33`; logged 25 Nov) | §5, §10 | WF5 operational deviation: search from the stability trough in (transition start, transition end + 1,000 samples]. | Aligns with the accuracy-recovery construction and limits late-noise selection. Existing README describes this choice after inspecting S2 dips/late noise; it is result-informed, not claimed as pre-specified. Protocol search starts after transition end; midpoint search starts at the trough and retains signed negative offsets. | team, 3 Dec 2026 (after the results were known) |
| 24–25 Nov 2026 (made during the WF5 analysis, commits `e42800f` and `44c1a33`; logged 25 Nov) | §5, §12 | Additional WF5 control: stationary Gaussian S3 with a fake drift at 10,000. | Quantifies threshold crossings from stationary noise. Made while the WF5 results were being produced (result-informed); no claim of pre-registration. | team, 3 Dec 2026 (after the results were known) |
| 24–25 Nov 2026 (made during the WF5 analysis, commits `e42800f` and `44c1a33`; logged 25 Nov) | §6, §8 | Data alignment clarification: regenerate protocol Gaussian S3 because the earlier saved S3 used uniform-sum data; reuse WF1 no-date Elec2. | Matches specified stream and feature definitions rather than mixing incompatible runs. Existing WF5 README reports regeneration; no new experiment is implied by this log. Made while the WF5 results were being produced (result-informed). | team, 3 Dec 2026 (after the results were known) |
| 22 Nov (WF1; logged 30 Nov) | §11 | SQ1 noise floor uses 30 shuffled copies of Elec2, not 10. | With 10 copies the smallest exact p is 0.091, so the test could never reach 0.05; with 30 it is 0.032 (`wf1_stability/PROTOCOL_SQ1.md`). The switch to 30 copies was committed with the first SQ1 results (`c0f4cd4`, 22 Nov); git cannot show whether it was made before or after a 10-copy result was seen. | team, 3 Dec 2026 (after the results were known) |
| 22 Nov (WF1; logged 30 Nov) | §6, §8 | WF1 Elec2: fixed domain scaling (`day` → (day − 1)/6, other features as given) instead of expanding min-max, and every Elec2 result also run with `date` kept as a sensitivity analysis (§6 drops it). | Expanding min-max turns the monotone `date` into a constant in the real order but not in the shuffled order, which would bias Elec2 vs shuffled; domain scaling is leak-free and independent of row order (`PROTOCOL_SQ1.md`). The 26 Nov SQ1 review found the same top-3 at 100% of checkpoints and the same Jaccard@200 (0.703) under both scalings (check script not in the repo). | team, 3 Dec 2026 (after the results were known) |
| 22 Nov (WF1; logged 30 Nov) | §4 | WF1 also reports lags 100 and 150. | Only to show the overlap effect (the windows share 50% and 25%); never used for conclusions (`PROTOCOL_SQ1.md`). | team, 3 Dec 2026 (after the results were known) |
| 24 Nov (WF3; logged 30 Nov) | §4 | WF3 (R3, H3, H6) skips the first 500 samples instead of the 200-sample warm-up. The WF3 line in §4 was added together with the WF3 results (commit 038f2ed). | Reason not documented in `wf3_relevance/`; approved without a recorded reason. | team, 3 Dec 2026 (after the results were known) |
| 26 Nov (WF4; logged 30 Nov) | §6, §7, §8, §9 | WF4's first SQ4 run (PR #13) used its own S1–S4 instead of `configs/protocol/`, a gate of +2 pp over both the majority and no-change baselines (§7: +5 pp over the majority rate), one derangement per run applied to every rule (§9: one permutation per rule), causal min-max scaling on the synthetic streams (§8: fixed bounds, no scaling), and kept `date` on Elec2 (§6: dropped). | For SQ4 these runs are replaced by the 30 Nov rerun (next row) and kept as exploratory. The Elec2 `date` difference affects WF4's Elec2 numbers only (FULL vs no-change). | team, 3 Dec 2026 (after the results were known) |
| 30 Nov | §1 (SQ4), §7, §9, §11 | SQ4 sensitivity rerun on protocol S1, S2 and S3 with one permutation per rule (`wf4_baseline_q4/sq4_protocol.py`, results moved on 2 Dec to `wf4_baseline_q4/results_protocol_per_rule/`; the paper's SQ4 numbers come from Diogo's rerun in the row below, `make_sq4_protocol.py` → `results_protocol/`): FULL / SHUFFLED_W / NO_W, `open`, seeds 0–9. Choices the protocol left open: each rule's permutation is applied when the rule is born, from `default_rng([seed, 4])`; NO_W sets the weights to 1 after every `partial_fit`; the §7 gate is applied per stream to the mean FULL accuracy; Holm within the primary family (FULL vs SHUFFLED_W) and separately within NO_W. Added: accuracy loss before vs after the drift (S2 split at the transition start/end here; at 10,000 in Diogo's rerun). | The first WF4 run did not use the protocol streams (row above). The before/after split was added after an exploratory check on 27 Nov had shown a larger loss before the drift than after, so it is result-informed and reported as descriptive only. | team, 3 Dec 2026 (after the results were known) |
| 30 Nov | §12 (R5) | R5 on S1 is reported as two numbers: the share of clean checkpoints where R5 is zero for every feature (the model predicts one label for the whole window), and R5's top-3 precision at the other checkpoints (`results_wf2/sq3/r5_split.csv`). The average over all checkpoints is still reported. | Found in the 27 Nov SQ3 review: the average mixes chance-level ties with informative checkpoints, and it had been read as "the model barely uses the new features". Result-informed. | team, 3 Dec 2026 (after the results were known) |
| 1 Dec | §12 (S6) | S6 noise sweep: the S6 check repeated with copy noise sd 0, 0.02, 0.06, 0.12 and 0.24, seeds 0–9, R1 recomputed from the data (`wf2_drift_validity/s6_noise_sweep.py`, `results_wf2/sq3/s6_noise_sweep.csv`; sd 0.02 reproduces the protocol S6 run exactly). | Added after the S6 result, to show how close the copy must be for R1 to rank it as relevant. Result-informed; descriptive only. | team, 3 Dec 2026 (after the results were known) |
| 30 Nov | §6, §8 | Elec2 preprocessing differs between workflows: protocol = expanding min-max with `date` dropped; WF1 and WF5 = fixed domain scaling, with and without `date`; WF4 = causal (expanding) min-max with `date` kept. | Decided with the approval of 3 Dec: the difference is reported, not aligned; every Elec2 number in the paper names the version it uses (Streams section, Negative Results). | team, 3 Dec 2026 (after the results were known) |
| 30 Nov 2026 (logged after WF4 results were seen) | §7, §9, §11 | SQ4 is rerun on protocol S1, S2, S3 (Gaussian, `open`, seeds 0–9) with the protocol's 5 pp gate over the majority-class rate; WF4's own S1–S4 (2 pp gate, no eligible stream) stay as exploratory results. | WF4's streams differ from the protocol's. Applying the frozen gate to the frozen streams avoids a second, looser definition of "predictive". | team, 3 Dec 2026 (after the results were known) |
| 30 Nov 2026 (logged after WF4 results were seen) | §9 | SHUFFLED_W is one derangement per run, not one permutation per rule. | The wrapper keeps merging coherent (the mean of two equally permuted vectors is the permutation of the mean) and forbids fixed points; with 10 seeds it still gives 10 independent permutations. The §9 text described a different design. | team, 3 Dec 2026 (after the results were known) |
| 2 Dec | §9, §11 | Two SQ4 reruns exist: one derangement per run (Diogo, `results_wf0/sq4_protocol_runs_v2.csv`, used in the paper) and one permutation per rule at birth (Luis, `results_protocol_per_rule/`). FULL and NO_W agree; the SHUFFLED_W loss is 3.57 / 3.35 / 7.03 pp (per run) vs 2.99 / 2.77 / 5.77 pp (per rule) on S1/S2/S3, 10/10 seeds and Holm p = 0.006 in both. | On 2 Dec Diogo confirmed his rerun as final; it matches the §9 text as amended on 30 Nov. The per-rule run is reported as a sensitivity analysis; the H5 verdict does not change. | team, 3 Dec 2026 (after the results were known) |
| 2 Dec | §5, §10, §12 | Three descriptive analyses for the Interpretability and Discussion sections, added after all results were known: (1) R1 recovery on S1 for δ = 0.1–0.5, R1 recomputed from the data with the model's own `FeatureSeparabilityBuffer` (`wf2_drift_validity/r1_delta_sweep.py`, `results_wf2/sq2_delta_sweep.csv`; δ = 0.3 reproduces the saved S1 recoveries in 10/10 seeds); (2) share of support held by rules born after the drift and the accuracy gap that persists at the end of S1 `open` (`s1_rule_support.py`, `results_wf2/statistics/s1_open_support.csv`, from the saved runs); (3) one exported rule before/after the drift, seed 0 (`export_rule_example.py`, a rerun checked against the saved `per_rule.csv`). | To show that R1's recovery time does not depend on the strength of the drift and why R4 stays outdated. Result-informed; descriptive only, no test. The accuracy gap has no protocol definition: reference (§10) minus the mean 500-sample window accuracy over the last 5,000 samples (0.05–0.06 for any end window from 500 to 5,000 samples). | team, 3 Dec 2026 (after the results were known) |
| 3 Dec | §2, §9 | `ENF_UnimNeuron_Safe.py` restored to the upstream file (commit `46332f7`); §2 line numbers moved back to the upstream ones (2–5 lower). `tests/test_baseline_unchanged.py` checks the model files against upstream hashes; `docs/baseline_vs_upstream.diff` shows the one change to `exp_sota_comparison.py`. | Commit `038f2ed` (WF3, 24 Nov) had added comments and one docstring, with no code change, which contradicted §9. No result changes: comments do not change behaviour. | logged by Luis, 3 Dec 2026 |

## 15. Workflows, priorities and report

| Workflow | Owner(s) | Delivers |
|---|---|---|
| WF1 Stability (SQ1) | Minês | SQ1 row of Table 1, Figure 2a |
| WF2 Drift + validity (SQ2, SQ3) | Bruno + Luis | SQ2/SQ3 rows, Figure 1, S5/S6, window-size study (Bruno, already explored) |
| WF3 Feature relevance (R2, R3) | João | R2, R3, H3/H6 results |
| WF4 Baseline + information content (SQ4) | Diogo | runnable baseline, `REPRODUCE.md`, ablations, SQ4 row, demo |
| WF5 Windows + restabilisation (SQ1×SQ2) | Minês + Bruno | Figure 2b (first vs last window), restabilisation |

- **Priorities:**
  - Must = kick-off, baseline + tests, S1/S3 results, first vs last window, SQ4 with `open`, R3.
  - Should = R2, H6, S5 Agrawal, S6, window-size trade-off.
  - Could = R5, proposal Alternative 3.
  - On Tue 24 Nov, if a Must item is late, Could items are dropped.
- **Progress report (2–3 pages):**
  - Figure 1: S1 heatmap + accuracy + rule count.
  - Figure 2: (a) stability over time, (b) first vs last window.
  - Table 1: one row per SQ with its primary metric.

## 16. How to run

```powershell
python -m pip install -r requirements.txt
python tests/test_nonintrusive.py
python tests/test_regression_saved_results.py
python tests/test_kickoff_core.py
python experiments/pilot_learnability.py
python run_relevance.py --config configs/protocol/s1_gauss_abrupt.json --plot
python run_relevance.py --config configs/protocol/s3_gauss_stationary.json --variants open --outdir results_wf1
```

Each run writes `<outdir>/<config>/<variant>/seed_<s>/`:
- `checkpoints.npz` and `checkpoints.csv` (the same numbers).
- `per_rule.csv`.
- `metrics.json`.
- `meta.json`: git commit, versions, stream parameters, rule-event counts.
