# Paper hand-off (Luis → Minês), 2 Dec 2026

Everything below is in `paper/` on branch `luis/wf0-close-experiments`. Every result number is a `\pn{key}`
from `numbers.tex`; `paper_numbers.md` lists each key with its value and source file. Test-compiled with
IEEEtran (all repository sections together: 8 pages, no undefined `\pn` key, one undefined reference:
`fig:recovery`, see fixes below).

## 1. Where each part goes in Overleaf (guide §13.2 structure)

| # | Guide section | File | Goes where | Labels it defines |
|---|---|---|---|---|
| 1 | Title, Abstract | `sections/luis_title_abstract_ai.tex` (top) | `\title{}` in the preamble; abstract + keywords right after `\maketitle` | — |
| 2 | Introduction | (Minês, Overleaf) | — | — |
| 3 | Background and Related Work | `sections/mines_related_work.tex` | "Topic-Specific Related Work" | — |
| 4 | Baseline Model | (Overleaf) | — | — |
| 5 | **Research Design** | `sections/luis_research_design.tex` | new section between Baseline Model and Experimental Setup | `sec:design`, `tab:design` |
| 6 | Experimental Setup → **Streams and Datasets** | `sections/luis_streams.tex` | first subsection of Experimental Setup (before Metrics) | `sec:streams`, `tab:streams` |
| 7 | Results → **SQ3** | `sections/luis_results_sq3.tex` | Results, after SQ2 and before SQ4 | `sec:res-sq3`, `tab:sq3` |
| 7 | Results → Summary of Hypotheses | `sections/mines_table2_hypotheses.tex` (Minês) | end of Results | `tab:hypotheses` |
| 8 | **Discussion** (main text) | `sections/luis_discussion.tex` | start of Discussion (accuracy gap, SQ4 split, stability, trade-offs, validity, unexpected findings) | `sec:discussion` |
| 8 | Discussion → Identifying versus Incorporating Relevance | `joao_discussion.tex` (João, `pinho/discussion`) | right after my main text | `sec:discussion-relevance-adaptation` |
| 8 | Discussion → **What the Relevance Weights Explain** | `sections/luis_interpretability.tex` | after João's subsection (it quantifies his mechanism; no repetition) | `sec:interpretability`, `tab:rule-example` |
| 8 | Discussion → **Negative Results** | `sections/luis_negative_results.tex` | after Interpretability, before Limitations (Limitations refers to `sec:negative`) | `sec:negative` |
| 8 | Discussion → Limitations | `sections/mines_limitations.tex` (Minês) | last subsection of Discussion | `sec:limitations` |
| 9 | **Conclusion** | `sections/luis_conclusion.tex` | whole Conclusion; **already integrates João's paragraph** (`joao_conclusion.tex`), so his file is not `\input` separately | `sec:conclusion` |
| — | **Use of Generative AI** | `sections/luis_title_abstract_ai.tex` (bottom) | unnumbered section right before the References | — |
| 11 | Supplementary | `wf4_baseline_q4/supplementary.tex` (Diogo) | appendix | — |


## 2. ⚠️ Before replacing `numbers.tex` in Overleaf

Your CONTRIBUTIONS entry says you added keys to `make_numbers.py` for Metrics/SQ1/Global-Local results (window
comparisons, R3/R4 stability, local first/last overlap, Elec2 τ-b). Those keys are **not in the repository**:
the only copy pushed was `wf1_stability/make_numbers.py`, now moved to `paper/make_numbers.py` (it has your
S1/S3 SQ1 keys). If you upload this `numbers.tex` as is, those sections will print `??key??`.
Please push your version of `make_numbers.py` (or send it to me) and I will merge it and regenerate.


## 3. Update, 3 Dec

- New Overleaf files: `paper/references_luis.bib` (Elec2 source, `harries1999splice`) and
  `paper/figures/figure3_recovery.pdf` (Bruno's Figure 3 now uses `figures/figure3_recovery.pdf`).
- Upload the regenerated `numbers.tex`: new keys `sq2-s1-acc-drop-pp`, `s1-gap-last5000-pp`, `s1-gap-last1000-pp`,
  `s1-acc-censored`, `s1-acc-rec-mean`, `s1-acc-rec-sd`, `fig3-r3-recovered`. The old keys are kept.
- All repository sections compile together with IEEEtran (9 pages, every citation resolves). The one undefined
  reference left is `sec:discussion-relevance-adaptation`, João's subsection on the unmerged `pinho/discussion` branch.
