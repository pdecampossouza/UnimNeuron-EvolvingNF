#!/usr/bin/env python
"""Figure 2a for the paper (IEEE one-column width, Times-like font, no title inside the plot).
Same data and smoothing as analyze_sq1.py (Elec2 without `date`, the reported version).

Run from the repo root, after analyze_sq1.py:
    python wf1_stability/figure2a_paper.py
Writes wf1_stability/fig2a_sq1_stability.pdf (for Overleaf: figures/) and .png (preview).
"""
import sys, warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from analyze_sq1 import CONDITIONS, PRIMARY_LAG, SMOOTH_CK, load          # noqa: E402
from relevance.stability import metric_fns, lagged_series, rolling_nanmean  # noqa: E402

import matplotlib                                                            # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42})
STYLE = {"S1": dict(color="#1f5fa8", ls="--", lw=1.1, z=4), "S3": dict(color="#e07b00", ls="-", lw=1.1, z=3),
         "Elec2": dict(color="#2a9d3c", ls="-", lw=1.0, z=2), "Elec2 shuffled": dict(color="#c0392b", ls="-", lw=1.0, z=1)}


def main():
    folders = {lab: (f + "_nodate" if lab.startswith("Elec2") else f) for lab, f in CONDITIONS.items()}
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    for lab, folder in folders.items():
        c = load(folder)
        if c is None:
            sys.exit(f"missing results for {lab}: run the notebook / analyze_sq1.py first")
        cfg = c["cfg"]; every, k, flush = cfg["checkpoint_every"], cfg["analysis"]["topk"], cfg["analysis"]["warmup_flush"]
        M = np.vstack([rolling_nanmean(lagged_series(r["G"], metric_fns(k)["jaccard"], PRIMARY_LAG // every,
                                                     valid=r["t"] >= flush), SMOOTH_CK) for r in c["runs"]])
        x = c["runs"][0]["t"]; st = STYLE[lab]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); mean, sd = np.nanmean(M, 0), np.nanstd(M, 0)
        n = len(c["runs"])
        ax.plot(x, mean, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"],
                label=f"{lab} ({n} run{'s' if n > 1 else ''})")
        if n > 1:
            ax.fill_between(x, mean - sd, mean + sd, color=st["color"], alpha=0.15, lw=0, zorder=st["z"] - 0.5)
    ax.axvline(10000, color="0.35", ls=":", lw=0.8)
    ax.text(10200, 0.40, "S1 drift", fontsize=7, color="0.35")
    ax.set_xlabel("samples"); ax.set_ylabel("top-3 Jaccard, lag 200")
    ax.set_xlim(0, 20000); ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 5000, 10000, 15000, 20000]); ax.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=False, ncol=2, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "fig2a_sq1_stability.pdf"); fig.savefig(HERE / "fig2a_sq1_stability.png", dpi=300)
    print("wrote", HERE / "fig2a_sq1_stability.pdf")


if __name__ == "__main__":
    main()
