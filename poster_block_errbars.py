"""poster_block_errbars.py

NEW COPIES (*_errbars) of the alpha / low-beta / theta block plots: same as sem2b (exact reference
colors, all subjects faint, bold group-mean line) but the between-subjects SEM is shown as ERROR BARS
(+/-1 SEM whiskers at each block point) instead of a shaded band. PNG (300 dpi) + PDF. NON-DESTRUCTIVE.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import poster_block_plots_rev as PB

PB.EASY_C = "#BADCFF"          # exact reference colours
PB.HARD_C = "#FFDDBA"
OUT = PB.OUT


def make(disp, task, feature, region, stem):
    recs = PB.load(disp, feature)
    subs = sorted(sn for sn, _ in recs)
    blocks = sorted({int(b) for _, bm in recs for b in bm.index})
    mat = pd.DataFrame({sn: bm for sn, bm in recs}).reindex(blocks)
    group = mat.mean(axis=1)
    sem = mat.std(axis=1, ddof=1) / np.sqrt(mat.notna().sum(axis=1))      # between-subjects SEM

    fig, ax = plt.subplots(figsize=(11.0, 7.0))
    fig.subplots_adjust(top=0.84, right=0.97, left=0.155, bottom=0.135)
    PB.decorate(ax, region)

    color = {sn: PB.SUBJECT_COLORS[i % len(PB.SUBJECT_COLORS)] for i, sn in enumerate(subs)}
    for sn, bm in recs:
        ax.plot(bm.index, bm.to_numpy(), color=color[sn], lw=1.4, alpha=0.45,
                marker="o", ms=4, zorder=2)
    ax.errorbar(group.index.to_numpy(), group.to_numpy(), yerr=sem.to_numpy(),
                fmt="-o", color="black", lw=3.6, ms=8, ecolor="black",
                elinewidth=2.0, capsize=6, capthick=2.0, zorder=5)

    hard = group.reindex([2, 3, 6, 7]).mean()
    easy = group.reindex([1, 4, 5, 8]).mean()
    verb = "decreases" if (hard - easy) < 0 else "increases"
    fig.text(0.5, 0.955, f"{region} power {verb} under cognitive load ({task})",
             ha="center", fontsize=18, fontweight="bold")
    fig.text(0.5, 0.905, f"error bars = ±1 SEM between subjects "
             f"(SD across the {len(subs)} subjects ÷ √{len(subs)} per block)",
             ha="center", fontsize=11.5, color="0.30", style="italic")

    fig.savefig(OUT / f"{stem}_errbars.png", dpi=300)
    fig.savefig(OUT / f"{stem}_errbars.pdf")
    plt.close(fig)
    print(f"saved {stem}_errbars")


def main():
    for disp, task, feat, region, stem in PB.FEATURES:
        make(disp, task, feat, region, stem)


if __name__ == "__main__":
    main()
