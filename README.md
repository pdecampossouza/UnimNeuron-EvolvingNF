# UnimNeuron: Automatic Connective Selection for Interpretable Evolving Neuro-Fuzzy Systems

This repository provides a **reproducible and anonymous research codebase** accompanying the paper:

> *UnimNeuron: Automatic Connective Selection for Interpretable Evolving Neuro-Fuzzy Rules*

The project introduces the **UnimNeuron**, a novel neuro-fuzzy neuron whose logical connective
(AND / OR / COMP) is **automatically selected from data**, enabling transparent and adaptive
rule-based reasoning in **non-stationary data streams**.

---

## 🔹 Quick Start

```bash
git clone https://github.com/pdecampossouza/UnimNeuron-EvolvingNF.git
cd UnimNeuron-EvolvingNF
pip install -r requirements.txt
python exp_sota_comparison.py
python exp_ablation.py
```

All figures, LaTeX tables, and exported rules will be generated automatically.

---

## 📁 Repository Structure

```
UnimNeuron-EvolvingNF/
├── ENF_UnimNeuron_PA.py
├── ENF_UnimNeuron_Safe.py
├── exp_sota_comparison.py
├── exp_ablation.py
├── results_exp/
│   └── <dataset_name>/
│       ├── *_acc_all_models.png
│       ├── *_rules_all_models.png
│       ├── rules_*.tex
│       └── summary tables (.tex)
├── results_exp2/
│   └── <dataset_name>/
│       ├── *_acc_ablation.png
│       └── ablation summary (.tex)
├── README.md
```

---

## 🔬 Experiments

### Experiment 1 – State-of-the-Art Comparison
- Benchmarks UnimNeuron models against evolving fuzzy systems
- Evaluated under **prequential (test-then-train)** protocol
- Includes accuracy, rule growth, drift markers, and statistical tests

Run:
```bash
python exp_sota_comparison.py
```

---

### Experiment 2 – Ablation Study
Evaluates the contribution of each UnimNeuron component:
- FULL, FIXED_AND, FIXED_OR, FIXED_COMP, NO_W

Run:
```bash
python exp_ablation.py
```

---

## 🔍 Interpretability & Rules

Each UnimNeuron corresponds to the **antecedent of a fuzzy rule**.
Rules are automatically exported in LaTeX, including:
- Feature names
- Linguistic labels
- Feature relevance weights
- Logical regime statistics (AND / OR / COMP)

---

## 📦 Dependencies

Main dependencies:
```
numpy
matplotlib
tqdm
river
evolvingfuzzysystems
scipy
scikit-posthocs
```

---

## 📝 Anonymity & Reproducibility

This repository is structured for **anonymous peer review**.
All results reported in the paper can be reproduced by running the scripts.


---

## 🔍 Experimental protocol

All streams follow a **prequential test-then-train** protocol.  
Features are min–max normalized to `[0,1]`.  
Reported metrics include accuracy, rule growth, runtime, and stability indicators.

---

## 🔍 Interpretability

The repository supports exporting **human-readable fuzzy rules** for UnimNeuron-based models, including:
- feature relevance weights,
- adaptive connective behavior (AND / OR / COMP),
- rule support and dispersion,
- class preferences.

These exports are intended to support interpretability analysis in the paper.

---

## 📝 Reproducibility notes

- Synthetic datasets use fixed random seeds.
- Minor numerical differences may occur across platforms.
- Repository is anonymized for double-blind review.

---

## 📖 License and citation

License: to be defined.  
Citation details will be added after publication.

## Final project (DSM 2026): rule evolution and memory

Original baseline files are kept unchanged for comparison.
All project code lives in `src/`; outputs go to `results/`.

The T29 rule-memory analysis reuses the T16 event logs without changing the
classifier. See `docs/point3_rule_memory.md` and `experiments/3_rule_memory.ipynb`
for the method, preliminary findings, limitations, and reproduction commands.

Recurring A–B–A and A–B–A–B–A experiments, with AAA/ABB controls and fresh-model
comparisons, are in `experiments/recurring_drift.py`. The executed notebook is
`experiments/6_recurring_drift.ipynb`; reproducible outputs are in
`results/6_recurring_drift/`.

### Point 7: compare rule budgets

`experiments/rule_budget.py` compares `max_rules=5`, `10`, `20`, and `None`
on the same AAA/ABB/ABA/ABABA streams as point 6, using five paired seeds and
3,000 observations per phase (80 runs; 840,000 evaluated observations). It keeps
the original support-based eviction policy and uses no stream-wide scaling.

The Portuguese walkthrough is `experiments/7_rule_budget.ipynb`. It explains
the existing pipeline, review findings, experimental design, results and limits.
See `docs/revisao_pontos_foto.md` for the review of the photographed checklist.

```bash
python experiments/rule_budget.py --workers 4 --output results/7_rule_budget/new_run
python -m unittest discover -s tests -v
```

Full outputs go to `results/7_rule_budget/full/`; `--quick` uses a separate
`quick/` directory with one seed and 500 observations per phase. Both refuse to
overwrite existing directories; use `--output results/7_rule_budget/new_run`
to repeat. Default outputs are compact JSON summaries and figures, without CSVs.
The notebook reads its tables directly from the JSON. Optional `--details`
enables local audit logs, which are ignored by Git. The completed run's logs
are retained in one local `local_details.zip`, also ignored by Git.
The verifier reads that archive or optional logs to recompute F1 and lifecycles.
For a new independent audit, run the experiment with `--details` first.
For notebook execution, also install `requirements-notebooks.txt`.

Point-7 implementation, review and walkthrough received OpenAI Codex assistance
on 2026-11-30. Review and understand the code and results before submission.

Setup:
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
