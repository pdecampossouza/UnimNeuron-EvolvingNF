# Architectural decisions and scientific boundary

The author confirmed on 13 December 2026 that Safe relevance refresh was part of the original intent, the original merging guards were too punitive, and the historical experimental pipeline must be available for direct comparison. The following implementation choices were made within that approval, and remain reviewable.

| Component | Approved restoration candidate | Reserved research |
|---|---|---|
| Candidate identity | Explicit ID, merge candidate before eviction | Mature-pair search, adaptive scheduling, semantic merging |
| Budget | Original cap and support ranking, same tie break | FIFO/LRU, protected admission, adaptive budgets, maturity, recency |
| Safe merging | Floor 2 rules; resident support >=2 and candidate >=1; original similarity and support-weighted formula; configurable | New merge objective, semantic guarantees, redesign of class-count sufficient statistics |
| PA | Atomic row alignment; unchanged activations, margin and update | No local/separate learner, no PA merge |
| Relevance | Existing global estimator every 50 observed labels copied into all surviving Safe rules | Rule-local or new relevance estimators, new smoothing/regularizers |
| Explanations | Truthful dynamic operator statement, numeric snapshots | New linguistic explanation and human interpretability metrics |
| Protocol | Paired causal prefix, corrected stream generators, historical comparison mode | No adaptive rescaling or new comparative method |

A successful candidate merge may transmit information without retaining a separate identity. Distinct unmatched candidates can still be immediately rejected when the base is full and their support is lowest. This is intentionally not solved by an additional admission or retention strategy. Geometric similarity alone does not guarantee semantic compatibility or prediction preservation; the existing histogram weighted-average formula is retained without claiming mass conservation. Thresholds and ordering can be reverted via explicit parameters (`merge_before_eviction=False, min_rules_for_merge=5, min_support_for_merge=10, min_candidate_support=10, refresh_existing_weights=False`) or the conservative class. The old and corrected model families remain independently comparable.

The student-led discoveries should be attributed with appropriate consent. The related new scientific methods remain separate. No student repository is modified; public identification of contributors requires their authorization.
