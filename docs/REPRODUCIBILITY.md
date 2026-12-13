# Reproducibility

Historical sources: commit `46332f735edb0c327c000b9f531baef623a52271`. Git blob SHA-1: Safe `a2ab8eb3c36249eb6c3cdd1cbc92db25c9fad532`; PA `beff64f036e020215e59ffae4524d168524720e2`; SOTA `16c4fc444d770efc68b72bceb80c69a5a1c00850`; ablation `c8a04c2c98309c615a9669867afdabb2a3b3be9c`. All verified against the preserved core and prior reference.

Environment: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, pytest 9.0.2. Exact original dependency versions are not known. Installation of River 0.23.0 and evolvingfuzzysystems attempted; no River distribution was available from this runtime's configured package source. No independent clean-environment installation or eFS numerical execution is certified.

`validation/plan.md` is the plan declared before the numerical runs. A large combined run hit the execution time limit. No partial runs from it are included in the numerical summaries. Reduced final design: cap 5 for three seeds on both controlled scenarios; other caps for seed 291 only. This is an execution-budget decision, not a performance-based selection. Other real, ablation and historical runs completed. Exact completed commands:

```sh
python exp_sota_enhanced.py --datasets controlled_stationary controlled_recurring --seeds 291 292 293 --n 600 --prefix 60 --caps 5 --models Safe-original Safe-corrected Safe-merge-only Safe-refresh-only Safe-Enhanced PA-original PA-Enhanced --out results/controlled_cap5 --no-plots
python exp_sota_enhanced.py --datasets controlled_stationary controlled_recurring --seeds 291 --n 600 --prefix 60 --caps 3 10 20 unlimited --models Safe-original Safe-corrected Safe-merge-only Safe-refresh-only Safe-Enhanced PA-original PA-Enhanced --out results/controlled_other_caps --no-plots
# Repeat for Occupancy and Metro with corresponding output directory:
python exp_sota_enhanced.py --real-dir /path/to/archives --datasets Electricity --models Safe-original Safe-corrected Safe-merge-only Safe-refresh-only Safe-Enhanced PA-original PA-Enhanced --out results/real_electricity
python exp_ablation_enhanced.py --datasets controlled_recurring --seeds 294 --n 600 --prefix 60 --models Safe-original Safe-Enhanced PA-original PA-Enhanced --out results/ablation
python exp_sota_enhanced.py --datasets controlled_recurring --seeds 295 --n 600 --protocol historical --out results/historical --no-plots
```

The `config` field in each run is the as-run explicit configuration; the aggregate `effective_config` separately resolves the unchanged constructor defaults made explicit in the final runner. Verified prediction hashes, lengths, unscored prefixes, budget, accuracy and paired data hashes for all 144 completed runs. The local real archives and preprocessing manifests are identified by SHA-256; raw data not redistributed. The previously used real recuts are development validation, not external confirmation. Real temporal sections do not imply known drift points. Runtime includes instrumentation and is not a fair speed benchmark. No significance tests or superiority claims.
