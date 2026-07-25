"""poster_block_sem3.py

NEW COPIES (*_sem3) of the alpha / low-beta / theta SEM block plots, with the error band defined
explicitly as the BETWEEN-SUBJECTS SEM computed from BLOCK values (NOT trials):

    for each block:
        block_value[subject] = that subject's mean over the block's trials   (one number per subject)
        SEM(block) = SD_across_subjects( block_value ) / sqrt(N_subjects)     (ddof = 1)
    shaded band = group mean  ±  SEM(block)

All subjects shown (faint) + bold group mean. Reuses load/decorate/colors from poster_block_plots_rev.
Writes *_sem3.png/.pdf; the previous *_sem and *_sem2 copies are kept. NON-DESTRUCTIVE.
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

OUT = PB.OUT


def make(disp, task, feature, region, stem):
    recs = PB.load(disp, feature)                 # [(subject, per-block-mean Series), ...]
    subs = sorted(sn for sn, _ in recs)
    blocks = sorted({int(b) for _, bm in recs for b in bm.index})
    mat = pd.DataFrame({sn: bm for sn, bm in recs}).reindex(blocks)   # rows=block, cols=subject = BLOCK VALUES
    n = mat.notna().sum(axis=1)
    group = mat.mean(axis=1)                                          # mean across subjects per block
    sem = mat.std(axis=1, ddof=1) / np.sqrt(n)                        # BETWEEN-subjects SEM from block values

    fig, ax = plt.subplots(figsize=(11.0, 7.0))
    fig.subplots_adjust(top=0.84, right=0.97, left=0.155, bottom=0.135)
    PB.decorate(ax, region)

    color = {sn: PB.SUBJECT_COLORS[i % len(PB.SUBJECT_COLORS)] for i, sn in enumerate(subs)}
    for sn, bm in recs:
        ax.plot(bm.index, bm.to_numpy(), color=color[sn], lw=1.4, alpha=0.45,
                marker="o", ms=4, zorder=2)
    ax.fill_between(group.index, (group - sem).to_numpy(), (group + sem).to_numpy(),
                    color="0.15", alpha=0.32, lw=0, zorder=4)
    ax.plot(group.index, group.to_numpy(), color="black", lw=3.8, marker="o", ms=8, zorder=5)

    hard = group.reindex([2, 3, 6, 7]).mean()
    easy = group.reindex([1, 4, 5, 8]).mean()
    verb = "decreases" if (hard - easy) < 0 else "increases"
    fig.text(0.5, 0.955, f"{region} power {verb} under cognitive load ({task})",
             ha="center", fontsize=18, fontweight="bold")
    fig.text(0.5, 0.905, f"shaded band = ±1 SEM BETWEEN subjects "
             f"(SD across the {len(subs)} subjects' block-mean values ÷ √{len(subs)}; not trial-level)",
             ha="center", fontsize=11, color="0.30", style="italic")

    fig.savefig(OUT / f"{stem}_sem3.png", dpi=300)
    fig.savefig(OUT / f"{stem}_sem3.pdf")
    plt.close(fig)
    print(f"saved {stem}_sem3  | per-block between-subject SEM (dB): "
          f"{[round(float(x), 3) for x in sem.reindex(blocks).to_numpy()]}")


def main():
    for disp, task, feat, region, stem in PB.FEATURES:
        make(disp, task, feat, region, stem)


if __name__ == "__main__":
    main()
