
# Workflow 3 · Global and Rule-Local Feature Relevance

See [FINDINGS.md](FINDINGS.md) for the experiment results, detailed methodology, and interpretation.

This workflow evaluates how feature-relevance estimates behave under stationary conditions and abrupt concept drift, distinguishing global relevance, rule-local relevance, and the relevance weights stored in the model's rules.

## 1. Running the experiments

Run all commands from the repository root using the project's Python environment.

```powershell
# Optional: single-seed demonstration
python run_relevance.py --wf3 --config configs/protocol/s1_gauss_abrupt.json --variants open --seeds 0

# Complete S1 protocol: abrupt drift, ref and open, seeds 0–9
python run_relevance.py --wf3 --config configs/protocol/s1_gauss_abrupt.json

# Complete S3 protocol: stationary control, ref and open, seeds 0–9
python run_relevance.py --wf3 --config configs/protocol/s3_gauss_stationary.json

# Aggregate WF3 analysis
python -m wf3_relevance.analyze

# Reproduce the per-rule mechanism analysis for S1 open
python -m wf1_adaptation.rule_mechanism

# Run relevant tests
python -m pytest -q tests/test_wf3_relevance.py tests/test_wf1_adaptation.py
```

The complete protocol comprises **40 runs**:

- S1 Gaussian abrupt drift: 2 variants × 10 seeds = 20 runs.
- S3 Gaussian stationary control: 2 variants × 10 seeds = 20 runs.

Use `--outdir` with the experiment runner and `--results` with the analysis command to specify a custom results directory.

The default `results_wf3/` directory contains generated data and is excluded from Git by `.gitignore`.

### Dependencies

Use the repository's existing Python environment and project dependencies. The commands above were validated with the project's Windows virtual environment.

### Expected outputs

| Path | Contents |
|---|---|
| `results_wf3/s1_gauss_abrupt/` | Raw outputs for 20 S1 runs |
| `results_wf3/s3_gauss_stationary/` | Raw outputs for 20 S3 runs |
| `results_wf3/analysis/` | Aggregated WF3 analysis |
| `wf1_adaptation/rule_mechanism_by_seed.csv` | Per-seed analysis of stored relevance and rule support |

Each seed's output includes:

- `wf3_checkpoints.csv`: R1, R4, R3 aggregate, coverage, R2 variants, and global diagnostic window results.
- `wf3_local.csv`: R3 values by rule identifier, including window size and first/last sample.
- `per_rule.csv`: rule identifier (`uid`), checkpoint (`t`), creation time (`birth_t`), support, and stored feature weights (`w0`–`w9`).
- `metrics.json`: experiment metrics, including WF3 callback timing.

The metric `wf3_ms_per_sample` measures wall-clock time spent in WF3 callbacks per input sample, including activation recomputation and checkpoint collection. File writing is excluded.

Sample times use one-based counts.

### Committed evidence

The summary tables referenced in [FINDINGS.md](FINDINGS.md) are committed under [`evidence/`](evidence/).

After regenerating the complete S1/S3 protocol, the evidence tables can be rebuilt with:

```powershell
python -m wf3_relevance.analyze --evidence-dir wf3_relevance/evidence
```

Runtime values in `runs.csv` can differ across machines and levels of concurrent load.

Regenerating evidence may modify tracked CSV files. Review any differences before committing them.

---

## 2. Where relevance lives

### R1 — Global relevance

R1 reads `current_feature_weights`, which the model refreshes every 50 samples using its most recent 200 labelled observations.

A non-degenerate separability vector has a floor of 0.2 and a maximum of 1.0.

The model uses uniform weights during initialisation or when no class separation is detected.

R1 reflects recent global feature relevance, but does not directly describe the weights already stored in existing rules.

### R2 — Exponentially weighted relevance

R2 applies the same between-class/within-class separability statistic to exponentially weighted class masses, means, and sums of squared deviations.

At each sample, every class's mass and scatter are decayed by the forgetting factor λ.

With λ = 1, the statistic corresponds to a batch estimate over the complete history.

### R3 — Rule-local relevance

R3 uses the model's separability formula on the last 200 winning observations of each rule.

The highest-activation rule is determined from the state used for prediction. The true label is incorporated only after the prediction.

A rule-local window is valid when it contains:

- At least 20 winning observations.
- Observations from both classes.

Coverage measures how many active rules have valid local windows.

When a merge occurs, the surviving rule retains its own local history.

The aggregate `R3_mean` is a window-count-weighted mean of valid rule-local relevance vectors. Its recovery does not imply that every individual rule has recovered.

### R4 — Stored rule relevance

R4 is the **support-weighted mean of stored rule-weight vectors** (`rule.w`).

When a rule is created, it copies the current R1 relevance weights. Ordinary rule updates do not refresh these weights.

Although the implementation contains a merge operation capable of updating rule weights, the implemented call sequence prevents that mechanism from operating: `_maybe_merge_last_rule` is called immediately after rule creation, when the new rule has support 1, while merging requires both participating rules to have support at least 10.

Consequently, the existing rules retain their birth-time weights under the evaluated implementation.

Feature relevance enters the rule antecedent through:

`h = w·a + (1−w)·e`

where `a` denotes membership, `w` is the stored feature weight, and `e` is the neutral element.

**Important distinction:** R4 is a support-weighted diagnostic summary. Prediction itself combines rules using their activations, not their support weights as R4 does. Therefore, support dominance in R4 does not, by itself, establish a causal explanation for predictive accuracy.

In the `ref` variant, the five-rule cap additionally limits the introduction of new rules, allowing initial uniform weights to persist.

---

## 3. Illustrative rules from archived experiments

| Dataset | Rule 1 antecedents shown in the export | Consequent | Interpretation |
|---|---|---|---|
| Elec2 | `day` Medium (1.00), `nswprice` Low (0.22), `date` Low (0.20), `period` Medium (0.20), `nswdemand` Medium (0.20), `vicprice` Low (0.20) | Class 0, p = 0.554, support 747 | Membership for `day` enters at full strength. Other memberships are pulled closer to the neutral element. |
| Agrawal | `salary` Medium, `commission` Low, `age` Medium, `elevel` Low, `car` Low, `zipcode` Medium (all 0.11, rounded from 1/9) | Class 0, p = 0.679, support 127 | Stored weights assign equal influence to all listed inputs in their adjustment towards the neutral element. |

Sources: [Elec2 export](../results_exp/Elec2_real/rules_ENF_Unim_Safe.tex) and [Agrawal export](../results_exp/Agrawal_synth/rules_ENF_Unim_Safe.tex).

The historical Elec2 export includes `date`; the current protocol loader drops this feature.

---

## 4. Analysis methodology

### H3 — Local relevance stability

H3 uses top-3 Jaccard similarity at lag 200 within one concept, after the first 500 samples.

The paired comparison evaluates R1 and R3 at corresponding checkpoints for each eligible rule-level pair and averages the differences within seeds.

Rules must be active at both checkpoints and have valid, nonuniform local relevance vectors.

The evidence reports the number of matched pairs and participating active rules.

### H6 — Outdated stored explanations

H6 compares relevance identification against the relevance represented in stored rule weights.

The local diagnostic ranking uses the window-count-weighted mean of valid R3 vectors.

Recovery is defined as the first of three consecutive post-drift checkpoints with tie-aware top-3 precision equal to 1.

For right-censored runs, the H6 evidence records the follow-up limit but leaves recovery times and exact pairwise delays undefined.

The supplementary per-rule analysis in Section 6 explains why R4 can remain outdated despite correct relevance estimates in newly created rules.

### Global window sweep

Global diagnostic windows are evaluated for stability under S3 and recovery under S1.

The expected recovery range extends from half the window length to the complete window length plus the 50-sample refresh interval.

Results are summarised as mean ± sample standard deviation across seeds.

Both variants use the same global diagnostic windows for each seed.

### Interpretation risks

Sparse rule winners can produce local windows that are short, stale, or overlapping in stream time. Therefore, the analysis reports coverage, window bounds, and eligible comparison pairs.

Activation recomputation also adds computational cost proportional to the active rule count, which may grow considerably in the `open` variant.

WF3 callback time is measured separately from file-writing time.

---

## 5. Results — 40 protocol runs

| Result | Observation |
|---|---|
| H3, S3 `open` | Mean top-3 Jaccard: **1.000** for R1 and R4, **0.948** for R3 across ten seeds, using 145,027 eligible local pairs. In `ref`, R3 was **0.999**, and R4 was uniform throughout in six seeds. |
| H6, S1 `open` | R1 recovered after **145** samples on average; aggregated R3 after **2,635**. Both recovered in all ten seeds. R4 recovery was not observed within the **10,000-sample** follow-up in any seed. |
| Window sweep | All five windows had mean Jaccard **1.000** on S3. For window lengths of 50 to 1,000, mean S1 recovery times were **50, 90, 145, 295, 545** samples. Every mean was inside its predicted range. |
| Validity, S1 `open` | On clean post-drift checkpoints, mean precision@3 was **1.000** for R2 with λ = 0.99 or 0.995, **0.011** with λ = 1, and **0.806** for eligible R3 windows. |
| Coverage and cost, S1 `open` | Mean R3 coverage was **61.35%**. Seed 0 had 44/73 valid rules at drift and 78/106 at the end. WF3 callback time for seed 0 was **1.50 ms/sample**. |

The first/last comparison contains 1,361 run-rule pairs with distinct valid windows.

All 20 S1 runs reproduced the saved WF2 checkpoints for every compared field except runtime.

The 200-point global diagnostic vector agreed exactly with R1 at all 16,000 evaluated checkpoints across both streams.

---

## 6. Per-rule mechanism — Why R4 remains outdated

To explain the absence of R4 recovery, we analysed the individual rule weights and supports in S1 `open`, seeds 0–9.

The abrupt drift occurs after sample 10,000, changing the relevant features from `{0,1,2}` to `{5,6,7}`.

Rules were divided according to creation time:

- **Pre-drift rules:** `birth_t ≤ 10000`.
- **Post-drift rules:** `birth_t > 10000`.

The analysis compares the rule populations at the final checkpoint, sample 20,000.

### Main findings

| Measure | Result |
|---|---|
| Post-drift rules individually identifying `{5,6,7}` as top-3 | **88.46%–100%** per seed |
| Mean percentage of post-drift rules identifying the correct top-3 | **95.34%** |
| Support-weighted top-3 of post-drift rules | `{5,6,7}` in **10/10 seeds** |
| Support-weighted top-3 of pre-drift rules | `{0,1,2}` in **10/10 seeds** |
| Support share of post-drift rules | **7.84%–23.61%**, mean **17.36%** |
| Support-weighted top-3 across all rules (R4) | `{0,1,2}` in **10/10 seeds** |
| Individual rules with observed stored-weight changes | **0** |

For individual top-3 rankings, a tie at the third-place cutoff is treated as ambiguous rather than arbitrarily resolved. No such ambiguity occurred at the final checkpoint in these ten seeds.

### Interpretation

The results reveal that **the model does acquire new relevance information after drift**, but this information enters through newly created rules.

Existing rules retain their birth-time relevance vectors.

Although most post-drift rules identify the correct new features, these rules account for only a minority of total rule support at the final checkpoint.

The support-weighted R4 aggregate is therefore dominated by pre-drift rules, which continue to favour `{0,1,2}`.

This explains the persistent discrepancy between relevance identification and stored relevance.

It is more informative than simply describing R4 as slow to adapt: the observed failure to meet the recovery criterion is consistent with a concrete structural mechanism involving frozen rule weights and the support dominance of older rules.

### Causal limitation

The decomposition explains the persistence of outdated **R4 diagnostic relevance**, but it does not demonstrate that support dominance alone causes delayed predictive recovery.

Predictions depend on rule activations and their class estimates, rather than the support-weighted R4 aggregate.

A controlled intervention that refreshes stored rule weights would be needed to evaluate their causal effect on predictive recovery.

### Reproducing the mechanism analysis

After generating the S1 `open` runs:

```powershell
python -m wf1_adaptation.rule_mechanism
```

The script reads:

`results_wf3/s1_gauss_abrupt/open/seed_{0..9}/per_rule.csv`

and writes:

`wf1_adaptation/rule_mechanism_by_seed.csv`

It does not train models or modify the original experiment outputs.

The CSV contains the old/new rule counts, support totals, top-3 rankings, and observed weight-change counts for each seed.

See [`../wf1_adaptation/FINDINGS.md`](../wf1_adaptation/FINDINGS.md) for the complete Figure 3 analysis.

---

## 7. Reproducibility and validation

### Raw data availability

The regenerated raw WF3 experiment directory occupies approximately **208.89 MiB** in the validated local environment.

Because `results_wf3/` is excluded from Git, a fresh checkout does not contain these experiment runs.

The regeneration commands in Section 1 provide the documented procedure for producing all required raw outputs.

The committed evidence tables under `wf3_relevance/evidence/` provide compact aggregate results, while the per-rule mechanism CSV provides the additional S1 `open` decomposition.

### Local validation — 3 December 2026

All 40 runs were regenerated in the project's Windows environment.

The following validation commands completed successfully:

```powershell
python -m wf3_relevance.analyze
python -m wf1_adaptation.rule_mechanism
python -m pytest -q tests/test_wf3_relevance.py tests/test_wf1_adaptation.py
```

Observed results:

- **40 runs successfully analysed.**
- **36 tests passed.**
- The per-rule mechanism results were reproduced for all ten S1 `open` seeds.
- No changes to stored rule weights were observed across exported checkpoints.
- New-rule aggregate top-3 was `{5,6,7}` in all ten seeds.
- Overall R4 top-3 remained `{0,1,2}` in all ten seeds.

### Verification scope

These results confirm successful regeneration and analysis in the existing project environment.

They do **not** establish that the full process has already been tested on an independent clean checkout or another machine.

The raw experiment outputs remain excluded from version control. Reproduction from a fresh checkout requires installing the project's dependencies and executing the documented generation commands.

The experiment evidence, per-rule analysis script, and its resulting CSV should be included in the repository so the reported scientific conclusions can be inspected without repeating the full experimental suite.
