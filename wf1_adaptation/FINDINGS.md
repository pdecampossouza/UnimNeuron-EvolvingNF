# WF1 — Figure 3: identifying versus incorporating relevance

On S1 `open` (10 seeds), the global relevance estimate (R1) and the aggregated rule-local estimate (R3) identified the new relevant features before predictive accuracy recovered in the three seeds with observed accuracy recovery. In the seven remaining seeds, both identified the new features before the 10,000-sample accuracy follow-up ended. **The new per-rule analysis identifies a concrete mechanism behind the persistent mismatch:** post-drift rules largely encode the new relevance, but pre-drift rules retain their birth-time weights and dominate the support-weighted R4 summary. This is an explanation of the observed *stored-relevance* mismatch, **not** causal proof of the accuracy delay.

## Research question

After abrupt concept drift, does identifying the new relevant feature set precede predictive adaptation? How does new relevance enter the model's rules, and why can the support-weighted relevance of the whole rule base remain outdated?

## Scope, provenance and reproducibility

Two complementary analyses use the existing S1 Gaussian abrupt-drift experiments with variant `open`, seeds 0–9; **neither analysis trains or modifies the baseline**:

1. **Recovery and Figure 3.** R1 and accuracy are read from `results_wf2/s1_gauss_abrupt/open/seed_{0..9}/metrics.json`, with associated `meta.json` validation. R3 and R4 recovery events come from [`wf3_relevance/evidence/ranking_recovery.csv`](../wf3_relevance/evidence/ranking_recovery.csv), restricted to `R3_mean` and `R4` for those same seeds. WF3 R1 values independently agree with WF2 R1 per seed. The recovery exporter cross-checks its 40 seed-by-measure observations against a reference table used for assertions, not as plotted data. The saved source hashes and recovery summaries are in [`summary.json`](summary.json).
2. **Per-rule mechanism.** The new read-only script `wf1_adaptation/rule_mechanism.py` uses the `per_rule.csv` exports in `results_wf3/s1_gauss_abrupt/open/seed_{0..9}/`. Each row contains the checkpoint `t`, persistent rule identifier `uid`, creation time `birth_t`, rule `support`, and the ten stored weights `w0`–`w9`. It writes [`rule_mechanism_by_seed.csv`](rule_mechanism_by_seed.csv). Its unit of comparison is the **final checkpoint** (sample 20,000), separating rules born at or before sample 10,000 from those born afterwards.

The original Figure 3 evidence was validated against saved aggregates; the subsequent per-rule mechanism analysis uses locally regenerated WF3 raw runs. These are separate verification scopes. Regenerating the raw WF3 runs does not retroactively change the Figure 3 recovery observations or the provenance checks performed by the earlier exporter.

Run from the repository root in an environment with the project dependencies installed:

```powershell
# Full WF3 inputs: S1 and S3, both ref and open, seeds 0–9 (40 runs).
python run_relevance.py --wf3 --config configs/protocol/s1_gauss_abrupt.json
python run_relevance.py --wf3 --config configs/protocol/s3_gauss_stationary.json

# Analyze the per-rule mechanism; requires the ten S1 open per_rule.csv files.
python -m wf1_adaptation.rule_mechanism

# Rebuild the original recovery plot and its summary.
python -m wf1_adaptation.figure3_recovery
python -m pytest -q tests/test_wf1_adaptation.py
```

The `results_wf3/` folder is currently ignored by Git. **A clean checkout does not contain those raw runs.** Until their distribution or the full regeneration procedure is finalized and verified on a clean checkout, the per-rule reproduction depends on first running the commands above. No claim is made here that the raw WF3 inputs have already been committed.

## Metric definitions and temporal alignment

S1 contains 20,000 samples and an abrupt drift **after sample 10,000**, changing ground-truth relevant features from `{0,1,2}` to `{5,6,7}`. The transition width is zero, so the WF2 transition-end anchor and the WF3 drift-point anchor coincide. Checkpoints are every 50 samples; follow-up ends 10,000 samples after drift.

R1, R3 and R4 recovery require *tie-aware precision@3 = 1* for three consecutive post-drift checkpoints, with the time reported at the first qualifying checkpoint:

- **R1 — global relevance:** class-separability weights from the latest 200 labelled samples, refreshed every 50 samples. This measures **relevance identification in recent data**, not adaptation of the rule base.
- **R3 — rule-local relevance:** Figure 3 uses `R3_mean`, the window-count-weighted mean of eligible per-rule separability estimates. A local estimate uses the last 200 wins of its rule and requires at least 20 wins and both classes. Recovery of this *aggregate* does not mean every rule has recovered.
- **R4 — stored rule relevance:** a **support-weighted** mean of the rules' stored `rule.w` vectors. The individual vectors affect membership and activation, but **R4 itself is not used as a single vector in inference**: prediction aggregates rules according to their activations.
- **Accuracy:** 500-sample windowed accuracy. The reference level is the mean over checkpoints in `(9,000, 10,000]`; the trough is the minimum in the first 1,000 post-drift samples. Recovery starts at that trough and requires three checkpoints at or above the pre-drift reference minus 0.02. Reported recovery time is relative to the drift anchor.

These definitions yield comparable post-drift sample counts, **not equivalent recovery thresholds**. A first sustained threshold crossing need not imply permanent stability, and different window lengths further limit direct mechanistic comparisons.

## Figure 3 — observed recovery

All recovery times are samples after drift. Reported SD is the sample standard deviation (`n−1`); means and SDs use **observed events only**, never censoring limits.

| Measure | Observed recovery | Right-censored | Mean recovery ± sample SD |
|---|---:|---:|---:|
| R1 | 10/10 | 0/10 | 145.0 ± 15.8 |
| R3 (`R3_mean`) | 10/10 | 0/10 | 2635.0 ± 261.5 |
| R4 | 0/10 | 10/10 | Undefined: no observed events |
| Accuracy | 3/10 | 7/10 | 9300.0 ± 396.9 (conditional on recovery, `n=3`) |

Accuracy recovery was observed at 9,600, 9,450 and 8,850 samples for seeds 3, 6 and 9 respectively. The other seven accuracy runs and all ten R4 runs are right-censored at the 10,000-sample boundary: **censoring does not assign a recovery time of 10,000**, nor establish that recovery is impossible later.

The mean accuracy drop across all ten seeds was **0.1274 ± 0.0246**, equivalent to **12.74 ± 2.46 percentage points**, independent of the recovery status. R1 and R3 recovered before the observed accuracy-recovery event in each of the three recovered seeds; in the other seven they recovered before accuracy follow-up ended. No inferential test substitutes censoring limits for event times.

## Mechanism — birth-time weights and support dominance

The per-rule decomposition examines the final S1 `open` checkpoint, using `birth_t` to distinguish **pre-drift rules** (`birth_t ≤ 10000`) from **post-drift rules** (`birth_t > 10000`).

### Why rule weights do not update

In `ENF_UnimNeuron_Safe.py`, `_create_rule` copies the current global relevance into the new rule's `w` and initializes its support to 1. Ordinary rule updates change other rule state but not `w`. The only subsequent assignment to `w` is in the rule-merging path. However, `_maybe_merge_last_rule` is called immediately after creation and requires **both** merging rules to have support of at least 10. The newborn rule cannot satisfy this condition; thus this path cannot update stored weights under the implemented call sequence.

Consistent with that code-level mechanism, **no changes in any individual rule's exported weights were observed across the 50-sample checkpoints** for the ten S1 `open` seeds. The checkpoint comparison alone cannot rule out changes between checkpoints; the implementation analysis supplies the stronger explanation. The observed outputs are also consistent with the previously reported absence of merge events.

### What changes after drift

The final-checkpoint per-rule results are:

| Measure | Result across ten seeds |
|---|---|
| Post-drift rules whose individual top-3 is `{5,6,7}` | **88.46%–100%** per seed |
| Support-weighted top-3 of **post-drift rules only** | `{5,6,7}` in **10/10** seeds |
| Support-weighted top-3 of **pre-drift rules only** | `{0,1,2}` in **10/10** seeds |
| Post-drift rules' share of total support | **7.84%–23.61%**, mean **17.36%** |
| Support-weighted top-3 of **all rules (R4)** | `{0,1,2}` in **10/10** seeds |
| Rules with observed changes to stored weights | **0** |

The per-seed observations and old/new support totals are in [`rule_mechanism_by_seed.csv`](rule_mechanism_by_seed.csv). For the post-drift individual top-3 calculation, a tie at the third-place cutoff is marked ambiguous rather than silently resolved by feature index; no such ambiguities occurred in these ten final checkpoints.

**Interpretation.** The model *does* acquire the new feature-relevance information, but through **new rules**, not by updating the weights of existing rules. Since pre-drift rules retain most of the cumulative support, they dominate the support-weighted R4 summary at the end of the stream. Hence the old top-3 persists in R4 even though the newly created rules collectively identify the new top-3. This is more precise than describing R4 as merely “slow to catch up”: its recovery criterion was not met during follow-up, and the observed persistent mismatch has a concrete structural explanation.

**Predictive caveat.** Rule support determines the **R4 diagnostic average**, not the weighting of votes at prediction time. Prediction normalizes rule *activations* and combines rule class probabilities. The decomposition therefore explains why **stored-relevance summary R4** remains outdated, but **does not causally establish** that support dominance or frozen weights alone produced delayed accuracy recovery. A controlled intervention (such as updating `rule.w` during ordinary rule adaptation) would be required to test that explanation.

## Figure 3 and IEEE caption

The existing vector PDF is 3.5 inches wide for IEEE single-column placement; the PNG is 600 dpi (2100 × 1590 pixels). One mark per seed is shown for each measure. Circles are observed recovery events; rightward arrows denote **right-censoring starting at 10,000 samples**, with arrow length only a graphic symbol. Small deterministic vertical offsets prevent marks from overlapping and have no quantitative meaning.

**Fig. 3.** Relevance identification precedes predictive adaptation after abrupt concept drift in S1 (`open`, ten seeds). Times are samples since the drift at 10,000. R1, R3 (aggregated rule-local relevance) and R4 require perfect top-3 precision for three consecutive checkpoints; accuracy requires three consecutive checkpoints within 0.02 of its pre-drift reference after the post-drift trough. Circles mark observed recovery and rightward arrows mark right-censoring at the 10,000-sample follow-up boundary. R1 and R3 recover in all seeds; accuracy recovers in three, and R4 in none. The censoring boundary is not a recovery time.

## Discussion and limitations

The key result is the **separation of three processes**: identifying recently relevant features, incorporating relevance into stored model parameters, and restoring predictive performance. The post-drift rule decomposition demonstrates that correct new weights can enter the rule base while the support-weighted summary remains dominated by obsolete weights assigned at rule birth. This narrows the mechanistic explanation for R4; it does not establish a causal account of classifier accuracy.

The study uses ten seeds of one synthetic stream and one model variant, and the per-rule decomposition is evaluated at the final checkpoint. Seven accuracy recovery times and all R4 recovery times are unobserved beyond finite follow-up. R3 is an aggregate of eligible local windows whose time spans and coverage differ; R4 is a support-weighted diagnostic rather than the activation-weighted prediction itself. Further investigation should examine whether interventions on rule-weight refresh or historical-rule influence change predictive outcomes, ideally beyond the Gaussian stream family.

## Verification status

The earlier Figure 3 exporter independently checked the WF2 recovery evidence, seed matching, definitions, censoring, metadata, source-file hashes and deterministic graphics; the historical validation report recorded 29 dedicated tests and 142 total tests passing. **These are historical results, not a claim that the current branch was re-tested after the new per-rule script was added.**

The new S1 and S3 WF3 runs have since been regenerated locally for both `ref` and `open`, seeds 0–9 (40 runs). The ten S1 `open` exports were used to calculate the table above. Because the raw `results_wf3/` outputs remain ignored by Git, clean-checkout reproduction and integration into the final paper still require follow-up work. The exact regenerated file inventory, tests of the new script, and Overleaf inclusion of Figure 3 should be verified before closing those tasks.
