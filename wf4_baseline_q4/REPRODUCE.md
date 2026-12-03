# Baseline Reproduction & E0 Equivalence Report (`baseline-v0`)

## 1. Environment & Snapshot
- **Git Tag:** `baseline-v0` (PR: `baseline: runnable`)
- **Dependency Lock:** `wf4_baseline_q4/requirements.txt` and `wf4_baseline_q4/env.txt` (`river==0.26.1`, `evolvingfuzzysystems==0.1.5`, `numpy`, `scipy`, `pandas`, `matplotlib`, `tqdm`, `pytest`)
- **OS / Environment:** Windows (Conda environment `AC2`)

## 2. Baseline Reference Execution vs. `results_exp/exp_stream_summary.tex`

Command (from the repository root; `river==0.26.1`, `evolvingfuzzysystems==0.1.5`):
```bash
python exp_sota_comparison.py                      # full published suite (complete mode)
python wf4_baseline_q4/repro_agrawal_20k.py        # Agrawal_synth and ConceptDrift_Agrawal at N = 20,000, exits 0 if both match
```
- Optional import `enfs_uni0_evolving` (`ENFSUni0Evolving`, line 112) is guarded with `try/except ImportError`, so the suite runs when the module is absent.
- Ours = `ENF_Unim_Safe` with the published configuration (`max_rules=5`, `tau_merge=0.62`; `safe_threshold`, `min_firing_for_update` and `drift_sensitivity` are ignored by the model) and the published offline whole-stream `min_max_scale`, same $N$ as the reference.
- Runtime of `repro_agrawal_20k.py`: about 22 s for both streams (Linux, single core). **[Replace with the time on your machine.]**

| Dataset | $N$ | Published `Acc_final` / `Acc_mean` / rules | Ours `Acc_final` / `Acc_mean` / rules | $\Delta$ final / mean (pp) | Status |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `Agrawal_synth` | 20,000 | 0.673 / 0.669 / 5 | 0.6728 / 0.6690 / 5 | 0.0 / 0.0 | reproduced |
| `ConceptDrift_Agrawal` | 20,000 | 0.672 / 0.673 / 5 | 0.6719 / 0.6732 / 5 | 0.0 / 0.0 | reproduced |
| `Elec2_real` | 10,000 | 0.591 / 0.603 / 5 | 0.5908 / n.a. / 5 | 0.0 / n.a. | `Acc_final` only (own run, `NoChange=0.8375`) |
| `Phishing_real` | 1,250 | 0.549 / 0.553 / 5 | 0.5488 / 0.5540 / 5 | 0.0 / +0.1 | within rounding |
| `Bananas_real` | 5,000 | 0.541 / 0.544 / 5 | 0.5400 / 0.5424 / 5 | -0.1 / -0.2 | close, not exact |
| `Sine_synth` | 40,000 | 0.560 / 0.563 / 5 | 0.5672 / 0.5704 / 5 | +0.7 / +0.7 | **not reproduced** (unexplained; river version of the published run not recorded) |
| `RandomRBFDrift_synth` | 20,000 | 0.503 / 0.502 / 5 | 0.5779 / 0.5803 / 5 | +7.5 / +7.8 | **not reproducible**: `RandomRBFDrift()` is built without a seed in `exp_sota_comparison.py` |
| `CreditCard_real` | 5,000 | 0.999 / 0.999 / 5 | not run | n.a. | needs a download |

Notes:
- Both Agrawal results equal the majority-class rate (0.673 and 0.672 to three decimals): the reproduction is exact, and the model is predicting the majority class (cause: the rule cap, see `supplementary.tex` row 2).
- The 0.672 quoted in the task list is `ConceptDrift_Agrawal`; the published `Agrawal_synth` value is 0.673.
- Times are not compared: the published times (2.3-76.3 s) and ours come from different machines.
- Rows other than Agrawal, ConceptDrift and Elec2 were run once, offline, with the functions of `exp_sota_comparison.py`; Elec2 and CreditCard need `river` to download data.

## 3. E0 Baseline Equivalence & Normalization Comparison
Verified directly in `wf4_baseline_q4/tests/test_wf4.py::test_e0_real_baseline_vs_causal` comparing `exp_sota_comparison.py::prequential_nf_generic` against `wf4_baseline_q4.run_wf4.evaluate_single_run()` on `Agrawal(classification_function=0, seed=42, N=1000)` with `max_rules=5` and core defaults:

| Setup | Scaling | `Acc_final` | `Rules_final` | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `exp_sota_comparison.py` (`prequential_nf_generic`) | Offline `min_max_scale` | `0.6040` | `5` | Reference baseline |
| `evaluate_single_run(..., use_causal_scaler=False)` | Offline `min_max_scale` | `0.6040` | `5` | Exact match (`y_pred` identical) |
| `evaluate_single_run(..., use_causal_scaler=True)` | `FastCausalMinMaxScaler` | `0.6020` | `5` | Zero future leakage (`-0.20` p.p. vs. offline) |

## 4. Measured Execution Runtimes & Reproduction Commands
- **Unit, wrapper & E0 suite (`pytest wf4_baseline_q4/tests -v`):** `~3s`
- **Timed demo (`python -m wf4_baseline_q4.run_wf4 --config configs/demo.json`):** `~3s` (generates `demo_r1_heatmap.png` and `demo_rule_growth.png`)
- **Targeted variant refresh (`--refresh-variants SHUFFLED_W FULL_REF NO_W_REF --workers 4`):** `~2–3 min` (`~8 min` single-threaded)
- **Post-drift Top-$k$ ranking recovery (`--drift-ranking --workers 4`):** `~2 min` across `S1–S4` (`10` seeds)
- **Full 500-run benchmark (`--full-sq4`, single-threaded):** `~38.6 min` (`2316s` total; `Elec2` accounts for `1407s`)
- **Statistical inference & Table 1 row (`python -m wf4_baseline_q4.stats_q4`):** `< 1s`