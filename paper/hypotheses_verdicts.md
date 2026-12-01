# H1–H6 verdicts for Table 2

Expected = the hypothesis as written in PROTOCOL.md §1 before the experiments. Observed numbers are keys in
`paper/paper_numbers.md` (use `\pn{key}` in LaTeX). "Team list" is the verdict
in our to-do list, for comparison.

| H | Expected | Observed | verdict | Team list |
|---|---|---|---|---|
| H1 stability | In stationary segments R1's top-k set is stable (Jaccard ≈ 1 at lags ≥ 200); the order of irrelevant features is noise (τ-b well below 1) | S3: Jaccard@200 = 1.000, τ-b = 0.36. Elec2: 0.702 vs 0.883 ± 0.024 for 30 shuffled copies, p = 0.032 | **Confirmed** on the stationary synthetic stream, both parts. Elec2 is not a stationary segment: its lower stability is the SQ1 finding (real change on top of noise) | partial |
| H2 drift sensitivity | After an abrupt swap R1 reaches precision 1 within 100–250 samples (window 200); the delay grows with the window | S1: 145 ± 16, 10/10. Window 50/100/200/500/1000 → 50/90/145/295/545, Page p = 6.6e-20. S2 (from the drift point): 190 ± 32, slower than abrupt, p = 0.016 | **Confirmed**, For Discussion: the delay is set by the window. The 100–250 range was derived from that mechanism. So H2 confirms how the estimator works, not how the model adapts | confirmed |
| H3 global vs local | R3 (per rule) is less stable than R1 | S3 `open`: R3 Jaccard 0.948 vs R1 1.000, R1 − R3 = 0.052, 10/10 seeds. `ref`: 0.999, 2/10 seeds | **Confirmed in `open` only.** In `ref` the frozen rule base gives local windows almost as stable as R1 | only in `open` |
| H4a validity, mean-shift | R1 ranks the relevant features first (precision 1, AUC 1) when relevance is a class-mean difference | S1, S2, S4: precision 1.00 in every seed; AUC 1.00 | **Confirmed** | — |
| H4b validity, failure case | R1 fails when relevance is not a class-mean difference (Agrawal F0, age) | S5 F0: 0.45 ± 0.05 (chance 0.11), F6: 0.71, 0/10 seeds at 1. Oracle (100k samples): F0 **is** detected (1.00), only because river draws integer ages; on 200-sample windows age is first in 40%. F1, F3, F5 (interactions) not detected even on 100k (0.50/0.33/0.67) | **Partly confirmed.** R1 does fail on Agrawal, but on F0 for a different reason than predicted: a noisy 200-sample window, not a statistic that cannot see age. The predicted mechanism (relevance the class means cannot show) appears on F1, F3, F5 | fails on Agrawal |
| H5 information content | With `open`, shuffling the weights lowers accuracy | Protocol S1/S2/S3: loss 2.99 / 2.77 / 5.77 pp, 10/10 seeds each, Holm p = 0.006. NO_W: 6.49 / 6.16 / 10.85 pp | **Confirmed.** For Discussion: on S1 the loss is 4.95 pp before the drift and 1.03 pp after (S2: 4.87 → 0.81; S3, no drift: 4.95 → 6.58). After a drift the stored weights stop helping, which matches H6 | after the rerun |
| H6 outdated explanations | After drift, the weights the rules use (R4) lag behind R1/R3 | S1 `open`: R1 145, R3 2,635 ± 261, R4 never recovered (10/10 censored at 10,000) . R4 precision after the drift 0.00 | **Confirmed.** The size of R4's delay is unknown (only "more than 10,000 samples") | confirmed |

Notes for the table and the text:
- I split H4 into two rows because its two halves have different verdicts. If Table 2 must keep six rows,
  write "H4: confirmed for mean-shift relevance; on Agrawal R1 fails, but on F0 through window noise rather
  than for the predicted reason".
- H4b depends on the S5 pair decision only in wording: F2 → F6 gives the same precision picture (F2: 0.48).
- H1's verdict will need a recheck once Minês reruns S1 with 10 seeds and the Gaussian S3 (the S3 numbers
  above are from WF1's current files).
- Deviations that touch these hypotheses are in PROTOCOL §14 (recovery from the drift point for H2, the
  window study for H2, the SQ4 rerun for H5).
