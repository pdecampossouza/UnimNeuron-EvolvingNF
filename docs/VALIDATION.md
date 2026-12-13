# Validation report — restored merging and relevance

The author approved restoration of the historical merging and relevance mechanisms on 13 December 2026. A separate local candidate was made from the conservative core; all four historical files and previous research archives remain unchanged. Historical source remains unchanged; this is a review candidate, not an official release.

## Results

102 tests passed, 4 skipped (River not installed; three direct stream tests plus the earlier optional module). New tests: actual support-1 candidate merges into an explicitly identified eligible resident at caps 3, 5, 10, 20 and unlimited; no merge for ineligible geometry/support/floor; no budget violation; stable identity; weighted-center formula; refresh exactly after 50 labels (predict is pure); change of dominant attribute after the separation window adapts; exact conservative parity with both restorations switched off; no-W and operator restoration; no future label vocabulary in causal mode; PA does not acquire a new relevance estimator.

144 completed runs; 141,984 scored predictions counting repeated methods. 98 controlled comparisons, 21 real comparisons, 20 operator ablations, 5 explicitly leaky historical diagnostics. Controlled cap 5: 3 seeds x 2 scenarios; other caps: 1 seed x 2 scenarios. Full factorial of 210 planned controlled runs was not completed due to execution time limit; interrupted partial outputs are excluded. No tuning. Controlled samples: 600, warmup60. Real: 4096 chronological observations per dataset, first 512 used for training/calibration. Previously used development recuts, not independent evidence. Historical SOTA active settings tau=.62, PA C=.25. Library threshold .7 unchanged.

### Controlled cap 5 (accuracy, mean across 3 seeds)

| Scenario | Safe original | merge only | refresh only | both |
|---|---:|---:|---:|---:|
| Stationary | .5877 | .6907 | .8204 | .8370 |
| Recurring | .5722 | .5765 | .6463 | .6296 |

The mean merges were 248.67 per run in the full model, vs 0 at cap 5 in the original. Average immediate rejections decreased from 429.33 to 109.67, across the six paired streams, including warmup. Absorbed candidates are not counted as admitted separate identities. Mean live rules remain exactly five in scored data. At cap 3/10/20/unlimited (one seed, two streams) mean merges 206/167/145/145, compared with original 0/2/0/0 (cap10 original may merge unrelated older rules). Unlimited mean rule count 20.07 original vs 12 full; average accuracy .6454 vs .8278. Limited sensitivity, not a guarantee or optimal configuration. Refresh only was better than both on recurring cap5; do not infer universal superiority. Geometry is independent of labels in these streams, explaining identical structural event counts for stationary and recurring with same X.

### Real (balanced accuracy and total merges)

| Dataset | Safe original | merge only | refresh only | both | merges full | PA original | PA corrected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Electricity | .55743 | .55870 | .56871 | .57165 | 763 | .78915 | .78915 |
| Occupancy | .77973 | .77993 | .77529 | .78012 | 381 | .91854 | .91854 |
| Metro | .50056 | .50821 | .51127 | .51115 | 542 | .80802 | .80837 |

Original Safe has zero merges at cap5 in all three. Full Safe has exactly five average rules. Accuracy in Occupancy decreased from .74107 to .73968 even though balanced accuracy increased slightly; Metro refresh alone marginally better. These are small, descriptive effects; not a new paper's novelty or a significance claim. The original structural lockout remains possible for dissimilar candidates; no protection or new eviction strategy added. The original weighted histogram merging may distort semantics; student research on improved merging remains reserved.

## Status of 13 issues

| ID | Status |
|---|---|
| BUG-001 | Reachability restored for Safe via explicit candidate merge before eviction, relaxed guards; tested on all cap values. No universal fusion guarantee. |
| BUG-002 | Explicit candidate identity maintained; rejected candidate cannot trigger unrelated merge. |
| BUG-003 | Unknown/inactive Safe kwargs rejected; pipeline uses actual historical active settings. |
| BUG-004 | Corrected Agrawal 0→2 and positive RBF movement in new causal River factory; actual River run blocked. Historical diagnostic retains no intentional change. |
| BUG-005 | PA row alignment corrected/tested, including nonterminal removal and bias. |
| BUG-006 | Dynamic numeric export validated for FULL/NO_W; fixed-mode snapshots not misrepresented; historical textual/LaTeX exporter untouched. |
| BUG-007 | Causal prefix calibration tested, known/initial label vocabulary, same input hashes; historical diagnostic labeled leaky. |
| BUG-008 | Unknown/inactive PA kwargs rejected; active C unchanged. |
| BUG-009 | Author confirmed original intent; copy original global feature relevance to all existing Safe rules at each refresh; tested. No new PA estimator or local relevance algorithm. |
| BUG-010 | New companion pipeline avoids missing optional import; no actual external eFS run certified. |
| BUG-011 | Deterministic API documented; no artificial learner randomness. |
| BUG-012 | Explicit seeds in RBF successor; runtime verification pending River. |
| BUG-013 | PA tau_merge not accepted; no PA merge added. |

## Limitations and decisions

Default floor=2 and resident support=2 are initial configurable choices made by the implementer, not parameter values specified by author. The threshold is unchanged in the model and historical runner respectively. All geometry and consequent fusion formulae are historical; no formal semantic preservation guarantee. Full original River dataset suite and third-party SOTA baselines remain unexecuted because dependencies unavailable. External install, license review, public attribution and release approval pending. The completed numeric evidence is a local review, not a paper-ready benchmark. No private student data or independent extensions included in this package.
