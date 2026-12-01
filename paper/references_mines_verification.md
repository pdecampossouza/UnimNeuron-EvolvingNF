# WF3 · Minês · verified references

Topic: feature relevance in data streams + ranking stability. 9 papers, grouped by mechanism.
Checked on 1 Dec 2026 against the publisher page or a library record (link in the last column).
BibTeX: `paper/references_mines.bib`. Text: `paper/sections/mines_related_work.tex`.

| Group (mechanism) | Key | Paper | Venue | Checked at |
|---|---|---|---|---|
| Relevance read from the model or the data | `haug2020fires` | Haug, Pawelczyk, Broelemann, Kasneci. Leveraging Model Inherent Variable Importance for Stable Online Feature Selection | KDD 2020 | https://arxiv.org/abs/2006.10398 (DOI 10.1145/3394486.3403200) |
| Relevance read from the model or the data | `cassidy2014orf` | Cassidy, Deviney. Calculating Feature Importance in Data Streams with Concept Drift Using Online Random Forest | IEEE Big Data 2014 | DOI 10.1109/BigData.2014.7004352 |
| Model-agnostic importance that follows the stream | `fumagalli2023ipfi` | Fumagalli, Muschalik, Hüllermeier, Hammer. Incremental Permutation Feature Importance (iPFI) | Machine Learning 112(12), 2023 | https://link.springer.com/article/10.1007/s10994-023-06385-y |
| Model-agnostic importance that follows the stream | `muschalik2022modelchange` | Muschalik, Fumagalli, Hammer, Hüllermeier. Agnostic Explanation of Model Change Based on Feature Importance | KI 36(3–4), 2022 | https://ris.uni-paderborn.de/record/48780 |
| Model-agnostic importance that follows the stream | `haug2022cdleeds` | Haug, Braun, Zürn, Kasneci. Change Detection for Local Explainability in Evolving Data Streams | CIKM 2022 | https://arxiv.org/abs/2209.02764 (DOI 10.1145/3511808.3557257) |
| Changes in importance as a drift signal | `duda2020rffi` | Duda, Przybyszewski, Wang. A Novel Drift Detection Algorithm Based on Features' Importance Analysis in a Data Streams Environment | JAISCR 10(4), 2020 | https://reference-global.com/article/10.2478/jaiscr-2020-0019 |
| Measuring stability | `kalousis2007stability` | Kalousis, Prados, Hilario. Stability of Feature Selection Algorithms: A Study on High-Dimensional Spaces | KAIS 12(1), 2007 | https://link.springer.com/doi/10.1007/s10115-006-0040-8 |
| Measuring stability | `nogueira2018stability` | Nogueira, Sechidis, Brown. On the Stability of Feature Selection Algorithms | JMLR 18(174), 2018 | https://jmlr.org/papers/v18/17-514.html |
| Measuring stability | `vigna2015weighted` | Vigna. A Weighted Correlation Index for Rankings with Ties | WWW 2015 | https://air.unimi.it/handle/2434/372429 |

**Left out:** Kuncheva (2007), "A stability index for feature selection". The paper exists, but two sources
give different page numbers (390–395 vs 421–427), and Nogueira et al. (2018) already cover it.

**Possible overlap with the others:**
- **Bruno** (concept + feature drift): Duda et al. uses importance as a drift detector. If Bruno also cites it, keep it in one place.
- **João** (interpretability of evolving fuzzy systems): Haug et al. 2022 (CDLEEDS) is about explanations becoming obsolete, which is close to H6. Check that he doesn't cite it too.
