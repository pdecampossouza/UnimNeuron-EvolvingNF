# UnimNeuron: rule evolution and memory under concept drift
 
Final research project for Data Stream Mining (Nova IMS, 2026), built on the
[UnimNeuron baseline](https://github.com/pdecampossouza/UnimNeuron-EvolvingNF).
 
**Research question.** When the data stream changes, does UnimNeuron-Safe adapt
through its structure (creating and removing rules) or through its memory
(moving the centre and width of the rules it already has)? And how does this
depend on the rule limit, the eviction policy, the data complexity and the type
of drift?
 
**Group:** Alexandre Miguel (20260497), António Gonçalves (20260536),
Inês Calado (20260537), Leonardo Santos (20260517), Mariana Sobral (20260489).
 
## Setup
 
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows
source .venv/bin/activate           # Linux / macOS
pip install -r requirements.txt
pip install -r requirements-notebooks.txt   
```
 
Run every command from the repository root.
 
## Repository structure
 
```
ENF_UnimNeuron_Safe.py, ENF_UnimNeuron_PA.py   original models (unchanged)
exp_sota_comparison.py, exp_ablation.py        original experiments (unchanged)
results_exp/, results_exp2/                    original results
src/            shared code: instrumentation, eviction policies, streams, metrics
experiments/    one script per experiment and one notebook per point
results/        outputs of each experiment (JSON summaries, figures, event logs)
tests/          unit tests
```
 
The original model files are never edited. `src/instrumented.py` subclasses
the Safe model to record rule events (create, evict, adapt, class change) and
checks that its predictions match the original model.
 
## Experiments
 
| Point | Topic | Script(s) | Notebook | Results |
|---|---|---|---|---|
| 1 | Baseline on Sine | `baseline_sine.py` | `1_baseline_sine.ipynb` | `results/1_baseline_sine` |
| 2 | Rule evolution timeline | `rule_evolution.py` | `2_rule_evolution.ipynb` | `results/2_rule_evolution` |
| 3 | Rules and memory around an AGRAWAL drift | `drift_agrawal.py`, `rule_memory.py`, `rule_activation_trace.py` | `5_drift_agrawal.ipynb`, `3_rule_memory.ipynb` | `results/3_drift_agrawal`, `results/4_rule_memory` |
| 4 | Data complexity | `complexity_levels.py` | – | `results/5_complexity` |
| 5 | Drift types (abrupt, gradual, incremental) | `drift_types.py` | `5_drift_types.ipynb` | `results/5_drift_types` |
| 6 | Recurring drift | `recurring_drift.py` | `6_recurring_drift.ipynb` | `results/6_recurring_drift` |
| 7 | Rule limit (5, 10, 20, none) | `rule_budget.py` | `7_rule_budget.ipynb` | `results/7_rule_budget` |
| 8 | Eviction policies (support, LRU, FIFO) | `retention_comparison.py`, `retention_recurring.py` | `8_retention_policies.ipynb` | `results/6_retention` |
 
`reproduce_baseline.py` reproduces Experiment 1 of the original repository
(results in `experiments/results_repro`).
 
Some scripts read the output of others, so run them in this order:
 
```bash
python experiments/baseline_sine.py
python experiments/rule_evolution.py
python experiments/drift_agrawal.py
python experiments/rule_memory.py
python experiments/rule_activation_trace.py
python experiments/complexity_levels.py
python experiments/drift_types.py
python experiments/recurring_drift.py
python experiments/rule_budget.py
python experiments/retention_comparison.py
python experiments/retention_recurring.py
```
 
Scripts with a `--quick` option run a short version for testing.
`rule_budget.py` does not overwrite an existing results folder; use
`--output <new folder>` to run it again.
 
## Protocol
 
- Prequential evaluation (test-then-train): each sample is predicted before the
  model learns from it.
- Main metric: macro-F1, overall and over a sliding window.
- Features are scaled with an online min–max that only uses samples already
  seen (`src/preprocessing.py`). The A/B streams are generated in [0, 1].
- Fixed seeds; the newer experiments use five seeds (0–4).
## Tests
 
```bash
python -m unittest discover -s tests
```
 
## Known issues in the original model
 
These are documented with reproducible examples in the supplementary material
of the paper.
 
- Rule merging never happens: `_maybe_merge_last_rule` requires both rules to
  have support ≥ 10, but a new rule always has support 1.
- `safe_threshold`, `min_firing_for_update` and `drift_sensitivity` are passed to
  the model but ignored (absorbed by `**kwargs`).
- In the original experiments, `ConceptDrift_Agrawal` uses classification
  function 0 before and after the drift, so the concept never changes.
 