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
| — | (input for Table 2) | `hypotheses_verdicts.md` | **not uploaded**: my verdicts and numbers for Table 2; already used by Minês | — |
| 8 | **Discussion** (main text) | `sections/luis_discussion.tex` | start of Discussion (accuracy gap, SQ4 split, stability, trade-offs, validity, unexpected findings) | `sec:discussion` |
| 8 | Discussion → Identifying versus Incorporating Relevance | `joao_discussion.tex` (João, `pinho/discussion`) | right after my main text | `sec:discussion-relevance-adaptation` |
| 8 | Discussion → **What the Relevance Weights Explain** | `sections/luis_interpretability.tex` | after João's subsection (it quantifies his mechanism; no repetition) | `sec:interpretability`, `tab:rule-example` |
| 8 | Discussion → **Negative Results** | `sections/luis_negative_results.tex` | after Interpretability, before Limitations (Limitations refers to `sec:negative`) | `sec:negative` |
| 8 | Discussion → Limitations | `sections/mines_limitations.tex` (Minês) | last subsection of Discussion | `sec:limitations` |
| 9 | **Conclusion** | `sections/luis_conclusion.tex` | whole Conclusion; **already integrates João's paragraph** (`joao_conclusion.tex`), so his file is not `\input` separately | `sec:conclusion` |
| — | **Use of Generative AI** | `sections/luis_title_abstract_ai.tex` (bottom) | unnumbered section right before the References | — |
| 11 | Supplementary | `wf4_baseline_q4/supplementary.tex` (Diogo) | appendix | — |

Preamble: `\input{numbers}` then `\input{macros}`, plus `\usepackage{booktabs,tabularx}`. `macros.tex` loads
`xspace`, so it must be in the preamble. The macros print exactly what the text already types (R1, S1,
`\texttt{open}`), so they are optional.

## 2. ⚠️ Before replacing `numbers.tex` in Overleaf

Your CONTRIBUTIONS entry says you added keys to `make_numbers.py` for Metrics/SQ1/Global-Local results (window
comparisons, R3/R4 stability, local first/last overlap, Elec2 τ-b). Those keys are **not in the repository**:
the only copy pushed was `wf1_stability/make_numbers.py`, now moved to `paper/make_numbers.py` (it has your
S1/S3 SQ1 keys). If you upload this `numbers.tex` as is, those sections will print `??key??`.
Please push your version of `make_numbers.py` (or send it to me) and I will merge it and regenerate.

What changed in the numbers since your Table 2 draft:
- **SQ4 is now Diogo's final rerun** (one derangement per run, `results_wf0/sq4_protocol_runs_v2.csv`):
  FULL − SHUFFLED_W = 3.57 / 3.35 / 7.03 pp (was 2.99 / 2.77 / 5.77, my per-rule rerun, now kept as a
  sensitivity analysis: `sq4-s*-shuf-loss-perrule`). Before/after on S1: 6.07 → 1.06 pp. S2 is split at 10,000
  in Diogo's rerun. Your Table 2 uses keys, so it updates by itself.
- SQ1: your S1/S3 keys are in (`sq1-s1-jac`, `sq1-s1-taub`, switch rates); `sq1-s3-taub` = 0.47.
- New keys for my sections: δ sweep (`sq2-delta*`), rule support and accuracy gap (`s1-*`), the exported rule
  (`ex-*`, `rx-*`), R2 forgetting and R3 coverage (`wf3-r2-*`, `wf3-r3-coverage`).

## 3. Fix list for the joint final review

**Template text left in** (search the Overleaf source for each):
- `\thanks{Identify applicable funding agency here` and any `\IEEEauthorblockA{\textit{dept. name of organization`
- "This document is a model and instructions", "Ease of Use", "Prepare Your Paper Before Styling",
  "Abbreviations and Acronyms", "Units", "Equations", "Some Common Mistakes", "Authors and Affiliations",
  "Identify the Headings", "Figures and Tables", "Acknowledgment" (if empty), the template's sample references
  (`b1`…`b13`: "G. Eason, B. Noble…", "J. Clerk Maxwell…") and the red "IEEE conference templates contain
  guidance text" warning at the end.
- Any `TODO`, `??`, `[to be fixed by the team]` (my `luis_streams.tex` had one; resolved).

**Broken references**:
- `fig:recovery` is defined by Bruno's `bruno_figure3_results.tex` (`pinho/discussion`): OK once his section is in.
  His `\includegraphics{../wf1_adaptation/figure3_recovery.pdf}` path must point to wherever the PDF is uploaded
  in Overleaf.
- `joao_baseline_architecture.tex` uses `\mathbb` → add `\usepackage{amssymb}` to the preamble (otherwise
  "Undefined control sequence").
- My Discussion refers to `sec:relevance-predictive-adaptation` (Bruno) and `sec:discussion-relevance-adaptation`
  (João).
- Labels my sections refer to and that must exist: `sec:streams`, `sec:res-sq3`, `sec:negative`,
  `sec:discussion`, `sec:interpretability`, `tab:hypotheses` (your Table 2), `tab:design`, `tab:sq3`,
  `tab:rule-example`, `tab:streams`.
- Citation keys: `harries1999splice` (Elec2) is mine. Required citations: the baseline paper is now cited
  (`souza2026unimneuron`, João). Still not cited in any repository section: the GitHub repository, Gama 2012,
  Babcock et al. 2002, Domingos & Hulten 2000 and MOA (Bifet et al. 2010). Note: Bruno's `gama2014survey` is the
  2014 concept-drift survey, not the required Gama 2012. Check that the Introduction cites the missing five.
- After the final upload: Overleaf log → no "Reference … undefined", no "Citation … undefined", no `??`.

**Figure and table numbering**:
- IEEE numbers tables in Roman (TABLE I…) and figures as Fig. 1…; the text must use `\ref`, never a typed
  "Table 2" / "Figure 3". Our working names (Table 1 = SQ summary, Table 2 = hypotheses, Figure 2a/2b/3)
  will not match the printed numbers. Search for "Table 1", "Table 2", "Figure 2", "Fig. 3" typed by hand.
- `table*`/`figure*` (full width) float to the top of the next page; check that each appears after its first
  mention and that Table "Research design" comes before the hypotheses table.
- Every table and figure is mentioned in the text at least once.

**Page count**: the guide gives **no page limit** (§13, §21). All repository sections together (mine, yours, and
João's and Bruno's from `pinho/discussion`, with Figure 3) compile to 12 pages, still without the Introduction,
Metrics, SQ1/SQ2/SQ4 results and Figures 1–2. Expect about 12–14
pages in total; if the team wants to cut, the candidates are the Research Design table (could become text) and
the streams table's last column.

## 4. Team decisions still open

1. **H1 verdict**: "Confirmed" (my `hypotheses_verdicts.md`: H1 is about stationary segments, which Elec2 is not)
   vs "Partly confirmed" (your Table 2). Table 2 in Overleaf is the one that counts — just pick one.
2. **RQ wording**: `luis_research_design.tex` uses the protocol's RQ (§1) in the guide's pattern, with the
   "reflects the features the model relies on" clause from our to-do draft. If the Introduction states the RQ
   too, keep one copy.
3. **R5 reading (João's Discussion vs my SQ3)**: João writes that R5 precision falls from 0.57 to 0.42 after the
   drift, so the classifier may not rely on the new features. My SQ3 section shows that this average mixes
   checkpoints where the model predicts one label for the whole window (R5 = 0 everywhere: 60.5% before, 81.5%
   after); at the other checkpoints R5 ranks x5–x7 first (precision 0.95, `sq3-r5-inf-prec-after`). João, please align
   that sentence with `sec:res-sq3`.
4. **AI-use statement**: two sentences describe everyone's process (review and local tests, references
   checked by hand) — each member confirms.
5. PROTOCOL §14 rows still "pending team approval", including the 2 Dec rows (SQ4 rerun choice, my descriptive
   analyses).
