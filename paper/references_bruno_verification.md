
# WF3 — Related Work: Reference Verification (Bruno Henriques)

**Date:** 2026-12-02  
**Scope:** Concept drift, predictive recovery, feature selection, and model adaptation.

This document records the six publications reviewed for Bruno Henriques's contribution to the Related Work section.

The references are stored in `paper/references_bruno.bib`, and the corresponding literature synthesis is in `paper/sections/bruno_related_work.tex`.

The papers were reviewed using their full texts, with attention to methodological contributions, experimental findings, limitations, and relevance to our research questions.

## 1. Reference verification

| Citation key | Publication | DOI | Full-text source |
|---|---|---|---|
| `gama2014survey` | Gama et al. (2014), *A Survey on Concept Drift Adaptation*, ACM Computing Surveys | [10.1145/2523813](https://doi.org/10.1145/2523813) | [Open manuscript](https://repositorio.inesctec.pt/server/api/core/bitstreams/7f101638-0b33-4863-9dd2-cf991f192c9f/content) |
| `shaker2015recovery` | Shaker and Hüllermeier (2015), *Recovery Analysis for Adaptive Learning from Non-Stationary Data Streams: Experimental Design and Case Study*, Neurocomputing | [10.1016/j.neucom.2014.09.076](https://doi.org/10.1016/j.neucom.2014.09.076) | [Author manuscript](https://cs.uni-paderborn.de/fileadmin-eim/informatik/fg/is/Publications/Recovery-draft.pdf) |
| `won2020minimizing` | Won et al. (2020), *Minimizing and Recovering from the Effect of Concept Drift via Feature Selection*, ECAI 2020 | [10.3233/FAIA200271](https://doi.org/10.3233/FAIA200271) | [Publisher PDF](https://journals.sagepub.com/doi/pdf/10.3233/FAIA200271) |
| `liu2017regional` | Liu et al. (2017), *Regional Concept Drift Detection and Density Synchronized Drift Adaptation*, IJCAI 2017 | [10.24963/ijcai.2017/317](https://doi.org/10.24963/ijcai.2017/317) | [Official IJCAI PDF](https://www.ijcai.org/Proceedings/2017/0317.pdf) |
| `guerrero2026anticipating` | Guerrero Cano et al. (2026), *Anticipating to Change: A Proactive Approach for Concept Drift Adaptation in Data Streams*, Machine Learning | [10.1007/s10994-025-06945-4](https://doi.org/10.1007/s10994-025-06945-4) | [Springer Open Access](https://link.springer.com/article/10.1007/s10994-025-06945-4) |
| `hochma2025fast` | Hochma and Last (2025), *Fast Online Feature Selection in Streaming Data*, Machine Learning | [10.1007/s10994-024-06712-x](https://doi.org/10.1007/s10994-024-06712-x) | [Springer Open Access](https://link.springer.com/article/10.1007/s10994-024-06712-x) |

## 2. Contributions and limitations

### Gama et al. (2014) — Concept drift foundations

**Contribution:** Establishes a broad taxonomy of concept drift and adaptation strategies, including real and virtual drift, change detection, memory management, and adaptive learning mechanisms.

**Relevance:** Provides the conceptual framework for discussing distributional change and the distinction between detecting drift and adapting to it.

**Limitation:** As a survey, it does not experimentally investigate recovery of feature relevance or model-internal weights in our specific architecture.

### Shaker and Hüllermeier (2015) — Predictive recovery

**Contribution:** Introduces an experimental framework for studying recovery after distributional changes, using reference concepts and measures of performance loss and recovery duration.

**Relevance:** Motivates evaluating recovery behavior rather than relying exclusively on aggregate predictive accuracy.

**Limitation:** Its recovery definition, thresholds, and experimental protocol differ from ours. Recovery times should not be treated as directly equivalent.

### Won et al. (2020) — Feature selection and drift recovery

**Contribution:** Investigates feature selection as a mechanism for mitigating concept drift and supporting predictive recovery, combining feature selection with reuse of labeled examples and active learning.

**Relevance:** Connects feature selection to predictive adaptation and demonstrates the importance of evaluating downstream classification behavior.

**Limitation:** Improvements vary by dataset and configuration. The paper does not establish that recovery of feature rankings guarantees recovery of predictive performance.

### Liu et al. (2017) — Regional drift adaptation

**Contribution:** Proposes Local Drift Degree and density-synchronized adaptation mechanisms to identify and respond to distributional changes affecting specific regions of the feature space.

**Relevance:** Motivates distinguishing global adaptation from changes affecting only certain input-space regions.

**Limitation:** Regional density changes are not equivalent to rule-local feature relevance in an evolving neuro-fuzzy system. Computational overhead is also relevant.

### Guerrero Cano et al. (2026) — Proactive adaptation

**Contribution:** Proposes proactive Hoeffding Tree variants that modify split thresholds, split features, subtrees, or shadow trees to anticipate evolving decision boundaries.

**Experimental evidence:** The strongest variants, PHT-M and PHT-MC, improve accuracy and reduce degradation episodes under controlled incremental drift. Advantages are substantially smaller on real-world datasets.

**Relevance:** Illustrates how updating predictor components can affect performance under drift.

**Limitation:** The methods depend on predictable distributional trends and do not directly evaluate feature relevance weights in neuro-fuzzy rules.

### Hochma and Last (2025) — Dynamic feature selection

**Contribution:** Introduces OFFESEL, an unsupervised online feature selection method based on normalized window-level feature statistics, evaluated across 17 datasets and four online classifiers.

**Experimental evidence:** OFFESEL achieves substantially lower feature-selection times than competing methods while generally maintaining comparable predictive accuracy. However, the full feature space produces higher accuracy in several dataset-classifier combinations.

**Relevance:** Helps distinguish feature scoring, feature selection, and downstream predictive performance.

**Limitation:** Ranking stability is evaluated on stationary datasets. The study does not directly measure the recovery of model-internal relevance weights after known drift points.

## 3. Relationship to our research

The six papers jointly support three important distinctions:

1. Detecting distributional changes is not equivalent to adapting a predictive model.
2. Updating feature relevance estimates is not necessarily equivalent to incorporating those changes into the model's internal parameters.
3. Recovery of feature relevance and recovery of predictive performance are separate empirical questions.

Our study investigates these distinctions by comparing global relevance (R1), rule-local relevance (R3), stored rule weights (R4), and predictive accuracy under a shared experimental protocol.

The reviewed papers provide methodological and conceptual precedents, but none should be presented as having demonstrated the exact R1/R3/R4 recovery behavior observed in our experiments.

## 4. Bibliography integration

The bibliography entries are maintained separately in:

`paper/references_bruno.bib`

The LaTeX section is maintained in:

`paper/sections/bruno_related_work.tex`

Both files are intended for integration with the corresponding contributions by Maria Inês and João.

Citation keys are unique relative to the nine entries in `paper/references_mines.bib`.

## 5. Verification notes

- Titles, author names, publication years, and DOI identifiers were checked against bibliographic records or the articles themselves.
- Full-text material was reviewed for the methodological descriptions, experimental conclusions, and limitations summarized above.
- Numerical claims should be taken from the respective articles rather than inferred from related publications.
- Where journal article identifiers differ from issue numbers, the DOI is retained as the unambiguous identifier.
- The relationship between these works and our UnimNeuron experiments is an interpretation made for our literature review, not a result claimed by the cited authors.

**Prepared by:** Bruno Henriques  
**Research and literature review:** Bruno Henriques, with ChatGPT assistance.  
**Final academic responsibility:** Project authors.
