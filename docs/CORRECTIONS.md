# Technical correction catalog

The findings were independently reported by student teams. Each entry distinguishes verified implementation behavior from an architectural or experimental-protocol decision. The corresponding historical source remains unchanged. See [validation](VALIDATION.md) for completed tests and [scope](ARCHITECTURAL_DECISIONS.md) for reserved research.

| ID | Original issue | Enhanced treatment | Evidence / status | Reporting / corroborating teams | Count |
| --- | --- | --- | --- | --- | ---: |
| BUG-001 | Safe merging effectively blocked by candidate support and rule-count guards | Explicit candidate merge before eviction; rule floor 2, resident support 2, candidate support 1; original similarity/formula | Reproduced; tested caps 3, 5, 10, 20, unlimited; merges observed in controlled and real prefixes | T01, T06, T07, T08, T11, T12, T14, T16+T29, T17, T19, T20, T26, T27, T28 | 14 |
| BUG-002 | Eviction could cause merging of a different rule than intended | Candidate ID tracked and consumed once | Reproduced and regression-tested | T16+T29, T19 | 2 |
| BUG-003 | Safe accepted unused configuration kwargs | Reject unknown/inactive kwargs | Reproduced; strict API tested | T01, T08, T11, T13, T14, T16+T29, T17, T19, T20, T27 | 10 |
| BUG-004 | Historical Agrawal/RBF settings did not create intended drift | Agrawal 0→2 and positive RBF speed in causal factory | Source/configuration checked; River runtime pending | T06, T08, T11, T13, T14, T16+T29, T19, T20 | 8 |
| BUG-005 | PA deletion could misalign rules and rows of W | Atomic append/delete, bias preserved, strict dimensional check | Reproduced and forced nonterminal eviction tests passed | T05, T13, T18, T27 | 4 |
| BUG-006 | Legacy textual export indicated fixed AND for a dynamic operator | Numeric dynamic explanation and rule snapshot | Tested for supported dynamic modes; legacy textual/LaTeX exporter unchanged | T18 | 1 |
| BUG-007 | Full-stream normalization used future information | Fit scaling on unscored initial prefix only; class vocabulary from prefix or known schema | Tested; historical diagnostic remains intentionally noncausal | T06, T07, T12, T13, T14, T17, T19, T27 | 8 |
| BUG-008 | PA silently accepted inactive kwargs | Strict API; keep actual historical active C | Reproduced and tested | T01, T13, T27 | 3 |
| BUG-009 | Safe's changing feature relevance was not propagated to existing rules | Restore original global separability refresh to all live rules every 50 labels | Original intent confirmed; refresh timing, dominant-attribute change and ablation tested | T01, T08, T11, T13, T17, T19, T26 | 7 |
| BUG-010 | Historical runner imported unavailable module | New companion runner removes that unconditional import; optional eFS only on request | Dependency-light path tested; external eFS execution pending | T11, T14, T17, T27 | 4 |
| BUG-011 | `random_state` accepted but not used by deterministic learner | Explicit compatibility warning/documented determinism | Source and characterization tested | T09, T17, T20 | 3 |
| BUG-012 | RBF seeds unspecified | Explicit model and sample seeds in successor | Configuration checked; River runtime pending | T06, T11, T12, T20 | 4 |
| BUG-013 | PA `tau_merge` accepted but unused | Strict Enhanced PA API excludes it; no PA merge introduced | Reproduced and tested | T12 | 1 |

**Known limitation:** the original support ranking can still reject a structurally distinct new rule immediately when the rule budget is full. Candidate merging does not guarantee admission, semantic compatibility or preserved predictions. The restoration does not introduce alternative retention, maturity, adaptive budget, local relevance, semantic merge criteria or selective inference. The new merge thresholds are initial configurable engineering choices, not validated optima.

Counts reflect registered reports and corroborations, not independent validation. T16+T29 denotes a joint project; T26's BUG-001 contribution concerns possible self-removal rather than a direct merge test. The project team codes acknowledge the students who reported or corroborated each finding, not necessarily authorship of the corresponding implementation. For verified public student repositories and branch snapshots, see the [student research projects in the README](../README.md#-student-research-projects-and-public-repositories). All team credits in this catalog are retained regardless of public repository availability. Individual names and private assessment material are not reproduced here.
