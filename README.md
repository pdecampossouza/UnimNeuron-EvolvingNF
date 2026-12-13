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

Named acknowledgments, group-level credit and links to student repositories are prepared separately for review, pending confirmation of contributor authorization and the status of the original anonymous-review repository. The historical source remains available. No research extensions, student code, grades, private course records, or personal student identifiers are included here.

## 📖 Citation and license

Use the immutable commit above when referring to the original implementation. Use the exact Enhanced commit for subsequent experiments; this review candidate is not yet a versioned release. See the repository's existing license file; no licensing change is made. Citation metadata for a future publication will be added when confirmed.
