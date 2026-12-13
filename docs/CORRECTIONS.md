# Technical correction catalog

The findings were independently reported by student teams. Each entry distinguishes verified implementation behavior from an architectural or experimental-protocol decision. The corresponding historical source remains unchanged. See [validation](VALIDATION.md) for completed tests and [scope](ARCHITECTURAL_DECISIONS.md) for reserved research.

| ID | Original issue | Enhanced treatment | Evidence / status | Reporting groups |
| --- | --- | --- | --- | ---: |
| BUG-001 | Safe merging effectively blocked by candidate support and rule-count guards | Explicit candidate merge before eviction; rule floor 2, resident support 2, candidate support 1; original similarity/formula | Reproduced; tested caps 3, 5, 10, 20, unlimited; merges observed in controlled and real prefixes | 14 |
| BUG-002 | Eviction could cause merging of a different rule than intended | Candidate ID tracked and consumed once | Reproduced and regression-tested | 2 |
| BUG-003 | Safe accepted unused configuration kwargs | Reject unknown/inactive kwargs | Reproduced; strict API tested | 10 |
| BUG-004 | Historical Agrawal/RBF settings did not create intended drift | Agrawal 0→2 and positive RBF speed in causal factory | Source/configuration checked; River runtime pending | 8 |
| BUG-005 | PA deletion could misalign rules and rows of W | Atomic append/delete, bias preserved, strict dimensional check | Reproduced and forced nonterminal eviction tests passed | 4 |
| BUG-006 | Legacy textual export indicated fixed AND for a dynamic operator | Numeric dynamic explanation and rule snapshot | Tested for supported dynamic modes; legacy textual/LaTeX exporter unchanged | 1 |
| BUG-007 | Full-stream normalization used future information | Fit scaling on unscored initial prefix only; class vocabulary from prefix or known schema | Tested; historical diagnostic remains intentionally noncausal | 8 |
| BUG-008 | PA silently accepted inactive kwargs | Strict API; keep actual historical active C | Reproduced and tested | 3 |
| BUG-009 | Safe's changing feature relevance was not propagated to existing rules | Restore original global separability refresh to all live rules every 50 labels | Original intent confirmed; refresh timing, dominant-attribute change and ablation tested | 7 |
| BUG-010 | Historical runner imported unavailable module | New companion runner removes that unconditional import; optional eFS only on request | Dependency-light path tested; external eFS execution pending | 4 |
| BUG-011 | `random_state` accepted but not used by deterministic learner | Explicit compatibility warning/documented determinism | Source and characterization tested | 3 |
| BUG-012 | RBF seeds unspecified | Explicit model and sample seeds in successor | Configuration checked; River runtime pending | 4 |
| BUG-013 | PA `tau_merge` accepted but unused | Strict Enhanced PA API excludes it; no PA merge introduced | Reproduced and tested | 1 |

**Known limitation:** the original support ranking can still reject a structurally distinct new rule immediately when the rule budget is full. Candidate merging does not guarantee admission, semantic compatibility or preserved predictions. The restoration does not introduce alternative retention, maturity, adaptive budget, local relevance, semantic merge criteria or selective inference. The new merge thresholds are initial configurable engineering choices, not validated optima.

Counts reflect registered reports and corroborations, not independent validation; one BUG-001 report concerns possible self-removal rather than a direct merge test. The group-by-group attribution matrix and named acknowledgments are held separately for approval. No private assessment material is reproduced here.
