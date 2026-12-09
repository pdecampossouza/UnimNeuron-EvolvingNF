# T17: Feature-relevance stability in UnimNeuron

Group 17 · Data Stream Mining research project, NOVA IMS 2026/2027 · Theme 17 (interpretability and structural
explanation).

**Research question.** Does UnimNeuron's class-separability feature relevance stay stable when nothing changes,
re-orient to the truly relevant features after abrupt and gradual relevance drift, and reflect the features the
model relies on? We compare it with stationary, shuffled and shuffled-weight controls.

We read five relevance vectors from the model, with its learning code left unchanged (R1 global window, R2 recursive, R3 per rule, R4 the
weights stored in the rules, R5 permutation importance). We use synthetic streams with known relevant features
(S1–S6) and Elec2, with seeds 0–9. The full protocol, the hypotheses H1–H6 and every deviation are in
[PROTOCOL.md](PROTOCOL.md).

---

## 1. Setup

Python 3.11 or 3.12. The saved runs used Python 3.11.9 and 3.12.10, and each run records its versions in
`meta.json`.

Create a virtual environment in the repository root and install the requirements.

Linux and macOS (bash or zsh):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Notes for all systems:

- After activation, `python` is the interpreter of the environment, and every command in this repository starts
  with `python` and runs from the repository root. Without activating, call the interpreter directly:
  `.venv/bin/python` on Linux and macOS, `.venv\Scripts\python.exe` on Windows.
- Linux (Debian, Ubuntu): if `python3 -m venv` fails, install the module first with `sudo apt install python3-venv`.
- macOS: use Python 3.11 or 3.12 from python.org or Homebrew (`brew install python@3.12`), and `python3` outside
  the environment. The pinned packages in `requirements.txt` have binary wheels for 3.11 and 3.12.
- Figures need no display. On a Linux server without a screen, set `MPLBACKEND=Agg` before running the plotting
  scripts.
- `--jobs N` starts N worker processes. It works on Linux, macOS and Windows.
- A different virtual-environment folder is fine; only the activation line changes.

`river` downloads Elec2 on first use, so the first Elec2 step needs internet access. WF4's first benchmark used
its own environment ([wf4_baseline_q4/requirements.txt](wf4_baseline_q4/requirements.txt), Python 3.12.12,
river 0.26.1). All other runs used river 0.27.0.

Command blocks in the other READMEs (`wf3_relevance/`, `wf5_windows/`, `wf1_adaptation/`) and in
[PROTOCOL.md](PROTOCOL.md) use the same `python ...` commands and work unchanged on Linux and macOS.

## 2. Reproduce

[`reproduce.py`](reproduce.py) runs everything in order. Without `--run` it only lists the commands.

```bash
python reproduce.py                               # list every step
python reproduce.py --stage check --run           # tests + paper numbers from the committed results (minutes)
python reproduce.py --stage analysis --run        # recompute every table and figure from the saved runs
python reproduce.py --stage runs --run --jobs 8   # rerun every experiment (many hours), then `--stage analysis`
```

- **check** must leave `git status` clean. It regenerates `paper/numbers.tex` exactly from the committed result
  files.
- **analysis** rewrites committed outputs in place, so `git diff` shows anything that does not reproduce.
- **runs** writes to the same result folders. The SQ4 rerun writes a new file,
  `results_wf0/sq4_protocol_runs_rerun.csv`, so the committed one is not overwritten.

Single commands, if you want only one part:

| What | Command |
|---|---|
| One protocol stream, both variants, seeds 0–9 | `python run_relevance.py --config configs/protocol/s1_gauss_abrupt.json --outdir results_wf2 --jobs 8` |
| SQ1 analysis (Elec2 without `date`, as reported) | `python wf1_stability/analyze_sq1.py --suffix _nodate` |
| SQ2 statistics | `python -m wf2_drift_validity.statistical_analysis` |
| SQ3 validity | `python -m wf2_drift_validity.sq3_validity` |
| SQ4 tables | `python wf4_baseline_q4/make_sq4_protocol.py` |
| Every number in the paper | `python paper/make_numbers.py` |
| Tests | `python -m pytest -q tests wf4_baseline_q4/tests` |

**Configurations and seeds.** Every stream is a JSON file in [`configs/protocol/`](configs/protocol). Two more
configs are in `configs/wf2/` and the SQ1 Elec2 configs are in `wf1_stability/configs/`. Experiments use seeds
0–9; seed 99 is reserved for the pilot and the oracle check. The model is deterministic, so a seed fixes the
stream. Each run folder `<outdir>/<config>/<variant>/seed_<s>/` holds `checkpoints.npz`/`.csv`, `per_rule.csv`,
`metrics.json` and `meta.json` (git commit, library versions, stream parameters, rule-event counts).

## 3. Baseline

The baseline is [pdecampossouza/UnimNeuron-EvolvingNF](https://github.com/pdecampossouza/UnimNeuron-EvolvingNF),
upstream commit `46332f7`. Our extensions are wrappers; the model is never edited.

- `ENF_UnimNeuron_Safe.py`, `ENF_UnimNeuron_PA.py`, `exp_ablation.py`, `models.py`, `operators.py` and
  `evolving_nf_advanced.py` are **byte-identical** to upstream. `tests/test_baseline_unchanged.py` checks this.
- `exp_sota_comparison.py` has one change: the import of `enfs_uni0_evolving`, a module missing from upstream, is
  wrapped in `try/except ImportError` so that the script runs (tag `baseline-v0`).
- [`docs/baseline_vs_upstream.diff`](docs/baseline_vs_upstream.diff) shows that change against the upstream
  commit.

Original experiments, unchanged:

```bash
python exp_sota_comparison.py
python exp_ablation.py
python wf4_baseline_q4/repro_agrawal_20k.py   # published Agrawal results at N = 20,000 (exits 0 if they match)
```

`models.py`, `operators.py` and `evolving_nf_advanced.py` come from upstream and are not used by our
experiments. `models.py` needs TensorFlow and is not covered by `requirements.txt`.

## 4. Where things are

**Code**

| Folder / file | Content |
|---|---|
| `relevance/` | Read-only relevance extraction, streams with ground truth, metrics, statistics |
| `run_relevance.py` | Prequential runner (predict, then learn) with relevance logging |
| `experiments/` | Learnability pilot and the 19 Nov exploratory scripts |
| `wf1_stability/`, `wf1_adaptation/` | SQ1 stability; Figure 3 (relevance vs predictive recovery) |
| `wf2_drift_validity/` | SQ2 drift sensitivity, SQ3 validity, oracle check, descriptive analyses |
| `wf3_relevance/` | R2 and R3 (recursive and per-rule relevance), H3 and H6 |
| `wf4_baseline_q4/` | Baseline reproduction, SQ4 ablation wrappers (FULL, SHUFFLED_W, NO_W), supplementary |
| `wf5_windows/` | Window comparisons and restabilization |
| `tests/` | Tests (`python -m pytest -q tests`; several also run as plain scripts) |
| `paper/` | Paper sections, `make_numbers.py`, `numbers.tex`, bibliographies, figures for Overleaf |

**Results.** The folders marked *paper* are the ones the paper uses. `paper/paper_numbers.md` lists every
number with its source file.

| Folder | Content | Used |
|---|---|---|
| `results_wf2/` | S1, S2, S4, S5, S5b, S6, window study, R5, oracle, SQ2/SQ3 statistics | paper |
| `results_wf1/` | S1 and S3 runs for SQ1 | paper |
| `results_relevance/wf1_elec2*` | Elec2 and its 30 shuffled copies, with and without `date` | paper |
| `results_relevance/mve`, `stationary_control`, `wf1_s3` | 19 Nov runs on the uniform-sum stream | exploratory (PROTOCOL §13) |
| `results_wf5/` | S3 runs for the window analysis | paper |
| `results_wf0/sq4_protocol_runs_v2.csv` | SQ4 rerun on S1–S3 | paper |
| `results_wf0/sq4_protocol_runs.csv`, `sq4_protocol_stats.csv` | First version of that rerun | superseded by v2 |
| `results_pilot/` | Learnability pilot (seed 99) | paper |
| `wf4_baseline_q4/results_protocol/` | SQ4 tables, baseline reproduction, trivial baselines | paper |
| `wf4_baseline_q4/results_protocol_per_rule/` | SQ4 with one permutation per rule | sensitivity |
| `wf4_baseline_q4/results/` | WF4's first benchmark on its own streams; Elec2 trivial baselines | exploratory; Elec2 row in paper |
| `wf3_relevance/evidence/`, `wf5_windows/results/`, `wf1_adaptation/` | Workflow tables and summaries | paper |
| `results_q2/` | 19 Nov window study on the uniform-sum stream | exploratory (PROTOCOL §13) |
| `results_exp/`, `results_exp2/` | Outputs published with the baseline | upstream |

## 5. Paper

The manuscript is assembled in Overleaf (IEEE conference template). The sections written in this repository
are in [`paper/sections/`](paper/sections). Every result number is a `\pn{key}` macro from `paper/numbers.tex`,
generated by `paper/make_numbers.py`. Figures for Overleaf are in `paper/figures/`; the bibliographies are
`paper/references_*.bib`, each with a verification table. Some sections exist only in Overleaf: the
Introduction, Baseline Model, Metrics and the SQ1 and Global/Local Results.

The complete paper source, as exported from Overleaf, is submitted separately
(FP-T17_Overleaf_Source.zip), together with the compiled paper. The Supplementary
Material cited in the paper (inconsistencies in the original baseline and the
reproduction of the reference results) is
[wf4_baseline_q4/supplementary.pdf](wf4_baseline_q4/supplementary.pdf),
compiled from wf4_baseline_q4/supplementary.tex.

## 6. Data

Synthetic streams are generated by `relevance/streams.py` from the configs. Elec2 comes from `river` (version
0.27.0, first 10,000 rows, `date` dropped). Its provenance and the Agrawal bounds are in [data/README.md](data/README.md).

## 7. Team, contributions and AI use

- Bruno Henriques, Diogo Padilha, João Pinho, Maria Inês and Luis Soeiro.
- Contributions per member and task: [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
- Generative AI use: [AI_USE.md](AI_USE.md).
- Team workflow: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, as the upstream baseline ([LICENSE](LICENSE)).