# Reference verification — João

Checked on 2 December 2026. The seven references below are used for conceptual background and comparative related
work. They do not support
claims about the behaviour of the repository implementation or the results of our experiments.

| BibTeX key | Publication | Verified record | Claim used in the paper |
|---|---|---|---|
| `barua2011efs` | Baruah and Angelov (2011), *Evolving Fuzzy Systems for Data Streams: A Survey*, WIREs Data Mining and Knowledge Discovery 1(6), 461–476 | [Publisher DOI](https://doi.org/10.1002/widm.42) | Evolving fuzzy systems learn online and adjust structure and parameters as observations arrive. |
| `bordignon2014uninorm` | Bordignon and Gomide (2014), *Uninorm Based Evolving Neural Networks and Approximation Capabilities*, Neurocomputing 127, 13–20 | [Publisher DOI](https://doi.org/10.1016/j.neucom.2013.04.047) | Uninorm-based neurons combine fuzzy inference and trainable aggregation; the neutral element permits behaviour between conjunction and disjunction. |
| `souza2021enfsuni0` | de Campos Souza and Lughofer (2021), *An Evolving Neuro-Fuzzy System Based on Uni-Nullneurons with Advanced Interpretability Capabilities*, Neurocomputing 451, 231–251 | [Publisher DOI](https://doi.org/10.1016/j.neucom.2021.04.065) | ENFS-Uni0 learns evolving neuro-fuzzy rules online, supports different logical relationships in rule antecedents, and maintains information about rule changes and feature impact. |
| `souza2026unimneuron` | de Campos Souza (2026), *UnimNeuron: Automatic Connective Selection for Interpretable Neuro-Fuzzy Rules*, FUZZ-IEEE 2026, 1–8 | [Institutional record](http://hdl.handle.net/10362/204248) · [DOI](https://doi.org/10.1109/FUZZ69877.2026.11626369) | UnimNeuron selects an order-invariant antecedent connective from data and exposes AND, OR, or compensatory behaviour. |
| `lughofer2013interpretability` | Lughofer (2013), *On-Line Assurance of Interpretability Criteria in Evolving Fuzzy Systems—Achievements, New Concepts and Open Issues*, Information Sciences 251, 22–46 | [Publisher DOI](https://doi.org/10.1016/j.ins.2013.07.002) | Online interpretability requires more than complexity reduction and includes distinguishability, simplicity, consistency, coverage, completeness, feature/rule importance, and interpretable consequents. |
| `souza2021interpretable` | de Campos Souza, Lughofer, and Guimaraes (2021), *An Interpretable Evolving Fuzzy Neural Network Based on Self-Organized Direction-Aware Data Partitioning and Fuzzy Logic Neurons*, Applied Soft Computing 112, 107829 | [Publisher DOI](https://doi.org/10.1016/j.asoc.2021.107829) | A self-organising partition and fuzzy logic neurons produce an evolving architecture whose learned rules can be inspected. |
| `lughofer2023multiuser` | Lughofer and Pratama (2023), *Evolving Multi-User Fuzzy Classifier System with Advanced Explainability and Interpretability Aspects*, Information Fusion 91, 458–476 | [Institutional record](https://hdl.handle.net/11541.2/31588) · [DOI](https://doi.org/10.1016/j.inffus.2022.10.027) | Explanations use active rules; incremental feature weighting, forgetting, and fuzzy-set merging aim to keep rules compact and transparent. |

## Boundaries used when writing

- The Background introduces terminology and the progression of model families; it does not compare experimental
  performance across publications.
- The published UnimNeuron formulation and the repository implementation are not treated as automatically
  identical. The latter is described separately from source code in the Baseline Architecture section.
- None of these BibTeX keys occurs in the reference files prepared by Maria Inês or Bruno.
- Papers already used for feature relevance, explanation drift, ranking stability, and predictive recovery are not
  repeated here. The Related Work compares only evolving-system and rule-interpretability mechanisms.
