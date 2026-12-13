# UnimNeuron Enhanced

**Restoring the intended behavior of interpretable evolving neuro-fuzzy classifiers**

> Review candidate · Safe and PA · Reproducible, paired experiments · Historical implementations preserved

UnimNeuron automatically selects AND-like, OR-like or compensatory aggregation from the current input. The Enhanced implementation restores intended mechanisms and repairs implementation and experimental-protocol inconsistencies identified through extensive independent student investigations. It is a shared experimental baseline, not a replacement for the individual research contributions that motivated the audit.

[Quick start](#-quick-start) · [What's changed](#-what-changed) · [Results](#-validation-results) · [Experiments](#-reproduce-the-experiments) · [Acknowledgments](#-acknowledgments)

## 🧭 Two generations, one reproducible baseline

| Historical implementation | Enhanced implementation |
| --- | --- |
| `ENF_UnimNeuron_Safe.py` | `enhanced.ENFUnimSafeEnhanced` |
| `ENF_UnimNeuron_PA.py` | `enhanced.ENFUnimPAEnhanced` |
| `exp_sota_comparison.py` | `exp_sota_enhanced.py` |
| `exp_ablation.py` | `exp_ablation_enhanced.py` |

The original source files and experimental results are retained. The immutable [historical reference](https://github.com/pdecampossouza/UnimNeuron-EvolvingNF/tree/46332f735edb0c327c000b9f531baef623a52271) remains available for reproduction. The predecessor snapshot `668ab69fa7cf121a4be3bda4432b95cbc51c3447` contains the same four source blobs. The Enhanced classes are separate subclasses, so existing imports and experiments can still use the original behavior.

## 🚀 Quick start

```bash
git clone https://github.com/pdecampossouza/UnimNeuron-EvolvingNF.git
cd UnimNeuron-EvolvingNF
git switch feature/unimneuron-enhanced
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-core.txt
python -m pytest -q
```

A minimal example (predict before revealing each label):

```python
import numpy as np
from enhanced import ENFUnimSafeEnhanced, ENFUnimPAEnhanced
from enhanced import controlled_stream

X, y, _ = controlled_stream(n=600, seed=291, scenario="recurring")
model = ENFUnimSafeEnhanced(n_features=2, n_classes=2, max_rules=5)
# Alternatively: ENFUnimPAEnhanced(n_features=2, n_classes=2, max_rules=5)
model.partial_fit(X[:60], y[:60])
predictions = []
for x, label in zip(X[60:], y[60:]):
    predictions.append(model.predict(x[None, :])[0])
    model.partial_fit(x[None, :], np.array([label]))
print("Accuracy:", np.mean(np.asarray(predictions) == y[60:]))
print("Rules:", model.n_rules_)
print("Events:", dict(model.event_counts))
print(model.rule_snapshot())
```

The example uses a synthetic stream with known input bounds. For unknown bounds, fit `PrefixMinMax` on an initial unscored calibration prefix, not on the full stream. See [migration guide](docs/MIGRATION_GUIDE.md).

## 🛠️ What changed

- **Safe merging:** the explicitly identified new candidate can merge into an eligible existing rule before eviction. Configurable defaults: rule floor 2, resident support 2, candidate support 1; library similarity threshold remains 0.70. The original weighted merge formula is retained.
- **Safe feature relevance:** the original separability estimator refreshes all live rule weights every 50 observed labels. No new local relevance estimator is introduced.
- **PA integrity:** rule creation and deletion maintain the corresponding rows of `W`, preserve bias, and reject implicit resizing on an alignment violation.
- **Faithful explanations:** observation-dependent numerical operator reconstruction and stable rule IDs, rather than a fixed conjunction for every observation.
- **Experimental integrity:** strict parameter validation, initial-prefix scaling, paired data hashes, explicit generator seeds and corrected drift settings in successor scripts.

The merging and relevance corrections can be turned off independently. The support-based eviction policy and rule-budget interpretation remain unchanged. Candidate absorption is not the same as admitting a new independent rule. Unmatched low-support candidates may still be rejected. Semantic merging, alternate admission/retention, local consequents and selective inference are separate research directions, not features of Enhanced.

[Full correction catalog and status](docs/CORRECTIONS.md) · [Architectural decisions](docs/ARCHITECTURAL_DECISIONS.md)

## 📊 Validation results

**102 tests passed; 4 skipped** because River was unavailable. **144 completed runs; 141,984 scored predictions** across controlled comparisons, real-data prefixes, operator ablations and explicitly labeled historical diagnostics. These are descriptive development validations, not a claim of universal superiority or a formal statistical comparison.

### Safe: controlled streams, cap = 5

Accuracy (%), mean over three paired seeds (291–293), 600 observations per stream, initial 60 unscored. All variants retained five live rules on average during evaluation.

| Scenario | Original | Merge only | Refresh only | Enhanced | Δ Enhanced vs original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | 58.77 | 69.07 | 82.04 | **83.70** | +24.94 pp |
| Recurring drift | 57.22 | 57.65 | **64.63** | 62.96 | +5.74 pp |

![Paired controlled accuracy and structural events](validation/controlled_comparison.svg)

The full model performed an average of **248.67 candidate merges** per run, versus zero in the historical cap-5 implementation. Mean immediate rejections decreased from **429.33 to 109.67** (counts include calibration). Refresh alone outperformed the combined restoration on the recurring scenario. No optimality claim is made for the relaxed merge thresholds.

### Safe: real-data chronological prefixes

Balanced accuracy (%); 4,096 observations per dataset with first 512 reserved for training/calibration. One temporal prefix per dataset, cap = 5. Metro is a derived next-hour binary traffic task, not the original regression benchmark.

| Dataset | Original | Enhanced | Δ (pp) | Enhanced merges |
| --- | ---: | ---: | ---: | ---: |
| Electricity | 55.74 | 57.17 | +1.42 | 763 |
| Occupancy | 77.97 | 78.01 | +0.04 | 381 |
| Metro traffic | 50.06 | 51.12 | +1.06 | 542 |

Original Safe performed zero merges in each of these runs. The changes are small in the real-data prefixes; Occupancy's ordinary accuracy actually declined slightly (74.11% to 73.97%). PA alignment is a correctness repair, not a claimed predictive improvement. Full [validation report](docs/VALIDATION.md), [paired run CSV](validation/all_runs.csv), and [reproduction protocol](docs/REPRODUCIBILITY.md).

## 🔬 Reproduce the experiments

Run a dependency-light paired comparison (includes all seven variants):

```bash
python exp_sota_enhanced.py --datasets controlled_stationary controlled_recurring --seeds 291 292 293 --n 600 --prefix 60 --caps 5 --models Safe-original Safe-corrected Safe-merge-only Safe-refresh-only Safe-Enhanced PA-original PA-Enhanced --out results/enhanced_cap5 --no-plots
```

Test structural capacity and operator ablations:

```bash
python exp_sota_enhanced.py --datasets controlled_recurring --n 600 --prefix 60 --caps 3 5 10 20 unlimited --no-plots
python -m pip install -r requirements-pipeline.txt
python exp_ablation_enhanced.py --datasets controlled_recurring --n 600 --prefix 60 --models Safe-original Safe-Enhanced PA-original PA-Enhanced --no-plots
```

The successor retains the historical River dataset family names and active parameters (experimental `tau_merge=0.62`, PA `C=0.25`), but fixes the causal protocol. To try the optional River integration:

```bash
python exp_sota_enhanced.py --mode prelim --datasets ConceptDrift_Agrawal Agrawal_synth RandomRBFDrift_synth Sine_synth --seeds 42
```

River and external eFS execution remain **unverified** in the validation environment; dependencies could not be installed there. The optional `--efs` flag requires `evolvingfuzzysystems`. The new runner fails visibly on errors. The complete historical experiment is still available via `exp_sota_comparison.py` and `exp_ablation.py`; the successor's `--protocol historical` diagnostic is deliberately noncausal and is not an exact numerical replay. Do not mix its scores with causal results.

For local real archives, install `requirements-real.txt` and use `--real-dir /path/to/archives`. Archive names and data provenance are documented in the validation materials. Raw data are not redistributed. The output includes metrics, paired input hashes, prediction arrays, per-step rule counts and numeric snapshots. Use identical input hashes and scoring intervals when comparing variants.

## 📁 Repository map

```text
ENF_UnimNeuron_Safe.py      # historical Safe, untouched
ENF_UnimNeuron_PA.py        # historical PA, untouched
exp_sota_comparison.py      # historical experiments, untouched
exp_ablation.py
 enhanced/                  # separate corrected models and paired runner
 tests/                     # integrity, regression and optional River tests
 docs/                      # corrections, migration, scope, reproducibility
 validation/                # completed validation summaries and test log
 exp_sota_enhanced.py
 exp_ablation_enhanced.py
 prepare_real.py
```

## 🤝 Acknowledgments

The project maintainer gratefully acknowledges the student researchers whose careful reproduction attempts, independent debugging, experimental comparisons, and critical questioning identified the issues addressed in this review candidate. Their work is an essential part of this restoration. Technical corrections and student-led scientific extensions are distinguished throughout the project. Attribution of individual findings does not automatically imply article authorship, nor transfer ownership of independent student methods.

### 🎓 Student team contributions

Thank you to **all student teams** for your rigorous investigations, constructive criticism, reproducibility checks, and commitment to improving the model. The following acknowledgments use the original project team codes so that students can recognize their contributions without listing individual names in this documentation.

| Finding | Reported or corroborated by |
| --- | --- |
| BUG-001 — Safe merging restrictions and immediate candidate rejection | T01, T06, T07, T08, T11, T12, T14, T16+T29, T17, T19, T20, T26, T27, T28 |
| BUG-002 — Incorrect merge-candidate identity after eviction | T16+T29, T19 |
| BUG-003 — Inactive Safe configuration parameters | T01, T08, T11, T13, T14, T16+T29, T17, T19, T20, T27 |
| BUG-004 — Drift-generator configuration | T06, T08, T11, T13, T14, T16+T29, T19, T20 |
| BUG-005 — PA rule/consequent alignment | T05, T13, T18, T27 |
| BUG-006 — Faithful representation of dynamic fuzzy operators | T18 |
| BUG-007 — Causal feature normalization | T06, T07, T12, T13, T14, T17, T19, T27 |
| BUG-008 — Inactive PA configuration parameters | T01, T13, T27 |
| BUG-009 — Refresh of feature relevance in existing Safe rules | T01, T08, T11, T13, T17, T19, T26 |
| BUG-010 — Missing experimental dependency/import | T11, T14, T17, T27 |
| BUG-011 — Deterministic learner and unused random seed | T09, T17, T20 |
| BUG-012 — Explicit RBF generator seeds | T06, T11, T12, T20 |
| BUG-013 — Inactive PA merging parameter | T12 |

**Recognition and scope.** T16+T29 denotes one joint project. These credits acknowledge reports and corroborations, not a claim that every group independently verified or implemented each correction. For BUG-001, T26 reported a related possibility of self-eviction rather than a direct merging test. The [technical correction catalog](docs/CORRECTIONS.md) distinguishes confirmed repairs, architectural decisions, and remaining validation. Student-led research extensions remain separate from this baseline.

### 🔗 Student research projects and public repositories

These student-led repositories and branches document the investigations that helped motivate this audit and restoration. Please explore their work and give the original teams appropriate credit. The branch links lead to the teams' own projects; the snapshot links identify the public commits checked on 13 December 2026.

| Team | Public project / branch | Research contribution |
| --- | --- | --- |
| **T05** | [UnimNeuron-EvolvingNF · `changes`](https://github.com/jp2oo5/UnimNeuron-EvolvingNF/tree/changes) · [snapshot](https://github.com/jp2oo5/UnimNeuron-EvolvingNF/tree/209bb3b758ef8e5fb20cddbc999ebb3ffec83f41) | PA rule/consequent alignment and an experiment-side deletion patch; independent research on minority-aware learning. |
| **T09** | [T09-UnimNeuron · `main`](https://github.com/JoaoSilva042/T09-UnimNeuron/tree/main) · [snapshot](https://github.com/JoaoSilva042/T09-UnimNeuron/tree/ee735c4935b52e49d442d1fac9f4f3e5ea3aba3f) | Rule inactivity and proactive pruning; investigation of deterministic learner behavior and structural retention. |
| **T14** | [dsm-t14 · `main`](https://github.com/pedrocorreia-lab/dsm-t14/tree/main) · [snapshot](https://github.com/pedrocorreia-lab/dsm-t14/tree/e7db59ea4887443eef8179a37f526aff083df9c9) | Drift-triggered structural responses, reproduction checks, candidate survival and experimental-protocol auditing. |
| **T16+T29** | [UnimNeuron-EvolvingNF · `main`](https://github.com/marianasobrall/UnimNeuron-EvolvingNF/tree/main) · [snapshot](https://github.com/marianasobrall/UnimNeuron-EvolvingNF/tree/cf53fdfc2ab9a789cdb67e8b792f14c2e9507759) | Persistent rule identities, immediate self-eviction, blocked merging and comparative retention policies. |
| **T19** | [UnimNeuron-T19 · `main`](https://github.com/FHunter2005/UnimNeuron-T19/tree/main) · [snapshot](https://github.com/FHunter2005/UnimNeuron-T19/tree/e02cebf955460d5d695bd4ebee69baa1401456) | Structural interpretability scorecard, rule-event instrumentation and identification of candidate-selection inconsistencies. |
| **T20** | [DSM_T20 · `main`](https://github.com/uu324/DSM_T20/tree/main) · [snapshot](https://github.com/uu324/DSM_T20/tree/5cb22bc7782da5c10edc23693846014e239aa923) | Rule competition, ambiguity, local uncertainty and investigation of merging restrictions. |
| **T26** | [DSM_T26 · `main`](https://github.com/constancalferreira/DSM_T26/tree/main) · [snapshot](https://github.com/constancalferreira/DSM_T26/tree/af6e879eff071f207e0377c3a7c6532cf52121c8) | Robustness under feature and label noise; identification of unrefreshed feature-relevance weights. |

**Related student project:** T30 — [UnimNeuron-EvolvingNF-T30](https://github.com/LuCasRochA2023/UnimNeuron-EvolvingNF-T30) (selective rule evaluation for fraud detection). At the time of verification, its public `main` branch matched the historical baseline; the project-specific implementation could not be verified in that fork. It is listed to recognize the related research project, not as evidence of a correction incorporated here.

These links are acknowledgments of independent student research, not a claim that the Enhanced implementation incorporates the teams' complete algorithms or that all their results have been independently reproduced. Alternative eviction, drift-triggered adaptation, semantic merging, class weighting, local learning and selective inference remain distinct student research directions. Credit for the findings is also given to teams whose project repositories are not publicly available or have not been verified; the table above is not an exhaustive list of contributors.

The documentation uses team codes rather than listing individual names or student identifiers. Public project pages may identify their authors. No private assessment records or student source code are copied into this repository as part of these acknowledgments.

**To all the student researchers: thank you for challenging the original implementation, making your experiments reproducible, and helping improve UnimNeuron. Your independent projects are an important part of its scientific evolution.**

## 📖 Citation and license

Use the immutable commit above when referring to the original implementation. Use the exact Enhanced commit for subsequent experiments; this review candidate is not yet a versioned release. See the repository's existing license file; no licensing change is made. Citation metadata for a future publication will be added when confirmed.
