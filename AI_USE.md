# Use of generative AI

Project Guide §12 asks for a brief statement of the tools used and the type of assistance received. The same
statement is in the paper (unnumbered section "Use of Generative AI", `paper/sections/luis_title_abstract_ai.tex`).
This file preserves the AI-use disclosures and validation notes recorded in the contribution log before
its AI-assistance clauses were consolidated here. [CONTRIBUTIONS.md](CONTRIBUTIONS.md) records each member's work.

## Statement

We used three generative AI assistants: **Claude** (Anthropic), **ChatGPT** (OpenAI) and **Codex** (OpenAI). They
helped to write and refactor analysis code and tests, to check statistical procedures, and to draft and shorten
text. The research question, the hypotheses and the protocol were written by the team before the confirmatory
runs, with AI assistance for drafting and checking their wording. Every member remains responsible for, and must
be able to explain, any submitted code, equation, experiment, figure, reference or methodological decision.

## How AI output was checked

- **Code:** AI-assisted code was reviewed and run locally by the member who committed it. The tests check that
  the relevance logging leaves the model's predictions unchanged (`tests/test_nonintrusive.py`) and that the
  saved runs are reproduced (`tests/test_regression_saved_results.py`). Each workflow also has its own tests in
  `tests/`.
- **Numbers:** every result number in the paper is generated from the committed result files by
  `paper/make_numbers.py`, so no number depends on text written by an assistant. `python reproduce.py --stage
  check --run` regenerates them.
- **References:** each bibliography in `paper/` has a verification table (`paper/references_*_verification.md`)
  that records the publisher or library record each entry was checked against.
- **Baseline:** the model files are byte-identical to the upstream commit (`tests/test_baseline_unchanged.py`),
  so no AI-generated change reached the model.

## Per member and task

| Date | Member | Task | Assistant recorded | Check recorded |
|---|---|---|---|---|
| 2026-11-09 | Bruno Henriques | Team workflow (branching, PR guidelines) | none named | — |
| 2026-11-19 | Maria Inês | Feature-relevance module, tests | Claude | code reviewed and tested locally |
| 2026-11-20 | Luis Soeiro | Kick-off: streams, variants, protocol draft, pilot | Claude | tested locally |
| 2026-11-22 | Bruno Henriques | WF2 SQ2 drift sensitivity | ChatGPT | reviewed and tested locally |
| 2026-11-22 | Maria Inês | WF1 SQ1 stability | Claude | code reviewed and tested locally |
| 2026-11-23 | Luis Soeiro | WF2 review and fixes (PR #6) | Claude | tested locally |
| 2026-11-23 | Luis Soeiro | WF2 SQ3 validity (PR #7) | Claude | tested locally |
| 2026-11-24 | João Pinho | WF3 recursive and rule-local relevance | Codex | reviewed and tested locally |
| 2026-11-24 | Maria Inês | WF5 window analysis | none named | — |
| 2026-11-25 | Bruno Henriques | WF5 review and improvements | ChatGPT and Codex | reviewed and tested locally |
| 2026-11-26 | Diogo Padilha | WF4 baseline reproduction, SQ4, incremental distances | Claude | reviewed and tested locally |
| 2026-11-30 | Bruno Henriques | WF1 relevance vs predictive adaptation, Figure 3 | none named | results inspected and tested locally |
| 2026-12-01 | Maria Inês | SQ1 rerun on the protocol streams | Claude | run and checked locally |
| 2026-12-01 | Maria Inês | Table 2 and Limitations | Claude | test-compiled with LaTeX |
| 2026-12-01 | Maria Inês | Related Work (feature relevance, stability) | Claude | references checked online |
| 2026-12-01 | Diogo Padilha | SQ4 rerun and baseline reproduction | Claude | — |
| 2026-12-02 | Maria Inês | Paper sections in Overleaf | Claude | compiled in Overleaf |
| 2026-12-02 | Bruno Henriques | Related Work (drift, recovery), Figure 3 subsection | none named | reviewed against the publications |
| 2026-12-02 | João Pinho | Paper sections: background, baseline architecture, R1–R5 definitions, related work, discussion, conclusion | none named | references verified; text checked against the code, protocol and saved results |
| 2026-12-03 | Luis Soeiro | Submission fixes (README, requirements, run script, paper numbers, protocol status, baseline restore) | Claude | tests and `paper/make_numbers.py` rerun on a clean clone |
| 2026-12-03 | Bruno Henriques | WF1 per-rule mechanism analysis, Figure 3 interpretation, WF3 reproducibility documentation and paper integration | ChatGPT | Results inspected across ten S1 `open` seeds; 40 WF3 runs analysed locally; 36 relevant tests passed; changes reviewed and rebased against `main` |
| 2026-12-07 | Maria Inês | Final paper assembly (merging members' sections, wording and number checks, BibTeX entries for the added references), `make_numbers.py` keys for the hand-typed numbers | Claude | numbers regenerated with `paper/make_numbers.py` (413, missing none); references checked against the source; paper and supplementary compiled in Overleaf |
| 2026-12-09 | Team (final phase) | Merging the sections drafted by different members, checking the paper's wording and numbers against the result files, BibTeX entries, slides and presentation script | not recorded | each BibTeX entry checked against its source; numbers regenerated with `paper/make_numbers.py`; text reviewed by the team |

"None named" means the original log entry did not mention an assistant. It does not record that none was used.
"Not recorded" identifies a missing assistant attribution; no tool is inferred.
