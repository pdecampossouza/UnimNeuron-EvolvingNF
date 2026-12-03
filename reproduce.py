#!/usr/bin/env python
"""Run the T17 pipeline in order: tests, analysis of the saved runs, the paper numbers, or every experiment.

    python reproduce.py                          # list every step of every stage (nothing is run)
    python reproduce.py --stage check --run      # tests + paper numbers from the committed results (minutes)
    python reproduce.py --stage analysis --run   # recompute tables and figures from the saved runs (no training)
    python reproduce.py --stage runs --run --jobs 8   # rerun every experiment (many hours), then run `analysis`

Stages
  check     tests that need no long runs, then paper/make_numbers.py. After it, `git status` must be clean:
            the committed paper/numbers.tex is regenerated exactly from the committed result files.
  analysis  every statistics, table and figure script, reading only saved runs. It rewrites committed outputs in
            place; `git diff` then shows anything that does not reproduce.
  runs      every experiment behind the paper, in the order of PROTOCOL.md. Results go to the committed folders
            (results_wf2/, results_wf1/, results_wf5/, results_relevance/, results_pilot/) or, for WF3, to
            results_wf3/ (not committed; its evidence tables are). The SQ4 rerun writes a new file,
            results_wf0/sq4_protocol_runs_rerun.csv, because the SQ4 runner skips rows that already exist in its
            output; compare it with results_wf0/sq4_protocol_runs_v2.csv.

Every command runs from the repository root with this Python interpreter. A failing step stops the stage.
Needs the packages in requirements.txt (river is needed for Elec2, Agrawal and any step that rebuilds them).
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

PROTOCOL_WF2 = ["s1_gauss_abrupt", "s2_gauss_gradual", "s4_sea_drift", "s5_agrawal_pair", "s5f0_agrawal_f0",
                "s6_gauss_copy"]
ELEC2_SQ1 = ["elec2", "elec2_nodate", "elec2_shuffled", "elec2_shuffled_nodate"]


def check_steps():
    return [
        ("Logging does not change the model; no label leakage", ["tests/test_nonintrusive.py"]),
        ("Saved runs are reproduced by the analysis and by a rerun", ["tests/test_regression_saved_results.py"]),
        ("Recovery and censoring metrics", ["tests/test_recovery_metrics.py"]),
        ("Baseline model file identical to upstream", ["tests/test_baseline_unchanged.py"]),
        ("Paper numbers from the committed result files", ["paper/make_numbers.py"]),
    ]


def analysis_steps():
    return [
        ("WF2: add new metrics to saved runs (existing ones must not change)", ["-m", "wf2_drift_validity.reanalyze"]),
        ("WF2: SQ2 statistics and the window study", ["-m", "wf2_drift_validity.statistical_analysis"]),
        ("WF2: SQ3 validity", ["-m", "wf2_drift_validity.sq3_validity"]),
        ("WF2: rule support and accuracy gap on S1 `open`", ["wf2_drift_validity/s1_rule_support.py"]),
        ("WF2: Figure 1", ["wf2_drift_validity/figure1.py"]),
        ("WF1: SQ1 tables (Elec2 with `date`)", ["wf1_stability/analyze_sq1.py"]),
        ("WF1: SQ1 tables (Elec2 without `date`, reported)", ["wf1_stability/analyze_sq1.py", "--suffix", "_nodate"]),
        ("WF1: Figure 2a", ["wf1_stability/figure2a_paper.py"]),
        ("WF1: Figure 3 and its summary", ["-m", "wf1_adaptation.figure3_recovery"]),
        ("WF5: window comparisons and restabilisation", ["wf5_windows/analyze_wf5.py"]),
        ("WF5: Figure 2b", ["wf5_windows/figure2b.py"]),
        ("SQ4: tables from the protocol rerun", ["wf4_baseline_q4/make_sq4_protocol.py"]),
        ("Paper numbers", ["paper/make_numbers.py"]),
    ]


def runs_steps(jobs):
    j = ["--jobs", str(jobs)]
    steps = [("Learnability pilot (seed 99)", ["experiments/pilot_learnability.py"]),
             ("Oracle check on 100,000 samples", ["-m", "wf2_drift_validity.oracle_check"]),
             ("Agrawal learnability check", ["-m", "wf2_drift_validity.pilot_agrawal"])]
    for c in PROTOCOL_WF2:
        steps.append((f"WF2 run: {c} (ref and open, seeds 0-9)",
                      ["run_relevance.py", "--config", f"configs/protocol/{c}.json", "--outdir", "results_wf2", *j]))
    steps += [
        ("WF2 run: R1 window study on S1", ["run_relevance.py", "--config", "configs/wf2/s1_window_study.json", *j]),
        ("WF2 run: Agrawal F2 -> F6 sensitivity pair", ["run_relevance.py", "--config", "configs/wf2/s5b_agrawal_f2_f6.json", *j]),
        ("WF2 run: R5 permutation importance on S1", ["run_relevance.py", "--config", "configs/protocol/s1_gauss_abrupt.json",
                                                      "--perm-importance", "--outdir", "results_wf2/r5", *j]),
        ("WF2 run: R5 permutation importance on S5", ["run_relevance.py", "--config", "configs/protocol/s5_agrawal_pair.json",
                                                      "--perm-importance", "--outdir", "results_wf2/r5", *j]),
        ("WF1 run: S1 for SQ1", ["run_relevance.py", "--config", "configs/protocol/s1_gauss_abrupt.json", "--variants", "ref",
                                 "--outdir", "results_wf1", *j]),
        ("WF1 run: S3 for SQ1", ["run_relevance.py", "--config", "configs/protocol/s3_gauss_stationary.json", "--variants", "ref",
                                 "--outdir", "results_wf1", *j]),
    ]
    for c in ELEC2_SQ1:
        steps.append((f"WF1 run: {c}", ["run_relevance.py", "--config", f"wf1_stability/configs/{c}.json", *j]))
    steps += [
        ("WF5 run: S3", ["run_relevance.py", "--config", "configs/protocol/s3_gauss_stationary.json", "--variants", "ref",
                         "--outdir", "results_wf5", *j]),
        ("WF3 run: S1 with local relevance", ["run_relevance.py", "--wf3", "--config", "configs/protocol/s1_gauss_abrupt.json", *j]),
        ("WF3 run: S3 with local relevance", ["run_relevance.py", "--wf3", "--config", "configs/protocol/s3_gauss_stationary.json", *j]),
        ("WF3: evidence tables", ["-m", "wf3_relevance.analyze", "--evidence-dir", "wf3_relevance/evidence"]),
        ("SQ4 run: FULL / SHUFFLED_W / NO_W on S1-S3 (paper)",
         ["wf4_baseline_q4/rerun_sq4_protocol.py", "--out", "results_wf0/sq4_protocol_runs_rerun.csv", "--workers", str(jobs)]),
        ("SQ4 run: one permutation per rule (sensitivity)", ["wf4_baseline_q4/sq4_protocol.py", *j]),
        ("Baseline reproduction: Agrawal and ConceptDrift at N = 20,000", ["wf4_baseline_q4/repro_agrawal_20k.py"]),
        ("Descriptive: R1 recovery for delta 0.1-0.5", ["wf2_drift_validity/r1_delta_sweep.py"]),
        ("Descriptive: S6 copy-noise sweep", ["-m", "wf2_drift_validity.s6_noise_sweep"]),
        ("Descriptive: one rule before and after the drift", ["wf2_drift_validity/export_rule_example.py"]),
    ]
    return steps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["check", "analysis", "runs"], action="append",
                    help="stage to list or run (repeatable; default: all three, listed only)")
    ap.add_argument("--run", action="store_true", help="execute the steps (without it they are only listed)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes for the experiment runs")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)        # keep step headers in order with the steps' own output

    stages = args.stage or ["check", "analysis", "runs"]
    plan = {"check": check_steps(), "analysis": analysis_steps(), "runs": runs_steps(args.jobs)}
    for stage in stages:
        print(f"\n=== {stage}")
        for i, (what, cmd) in enumerate(plan[stage], 1):
            line = "python " + " ".join(cmd)
            print(f"[{i:2d}] {what}\n     {line}")
            if not args.run:
                continue
            t0 = time.time()
            rc = subprocess.call([PY, *cmd], cwd=ROOT)
            if rc != 0:
                sys.exit(f"step {i} of stage '{stage}' failed (exit code {rc}): {line}")
            print(f"     done in {time.time() - t0:.0f} s")
            if cmd[-1] == "wf1_adaptation.figure3_recovery":     # keep the paper's copy in step
                shutil.copyfile(ROOT / "wf1_adaptation/figure3_recovery.pdf", ROOT / "paper/figures/figure3_recovery.pdf")
    if not args.run:
        print("\nNothing was run. Add --run to execute the listed steps.")


if __name__ == "__main__":
    main()
