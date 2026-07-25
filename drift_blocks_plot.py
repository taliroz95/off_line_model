"""drift_blocks_plot.py

Companion to drift_dots_plot.py (section 47), organized BY FEATURE instead of by task, and
showing PER-BLOCK values (each subject's block means) instead of per-trial dots.

One figure per feature (27: the 5 workload EEG aggregates + 22 physio; single-channel EEG
powers excluded). Each figure has 4 subplots (color / n-back / rotation / switch). In each
subplot, x = block (1-8), and each subject (ses-a, 12 subjects) is a coloured line of its
per-block means; Easy/High blocks are shaded. This isolates the drift shape (block resolution)
and lets you compare one feature across the four tasks. -> 27 PNGs.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import drift_dots_plot as DD   # reuse load_task, feature lists, colours, block order

OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
TASK_LABEL = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}


def main():
    data = {task: DD.load_task(disp) for task, disp, _ in DD.TASKS}
    subjects = sorted({s for recs in data.values() for s, _ in recs},
                      key=lambda x: int(x.split("-")[1]))
    cmap = plt.get_cmap("tab20")
    color = {s: cmap(i % 20) for i, s in enumerate(subjects)}
    print(f"{len(subjects)} subjects; {len(DD.FEATURES)} features")

    for feat in DD.FEATURES:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for (task, disp, _), ax in zip(DD.TASKS, axes.ravel()):
            for b in range(8):   # block b+1 spans [b+0.5, b+1.5]
                ax.axvspan(b + 0.5, b + 1.5, lw=0, zorder=0,
                           color=DD.EASY_C if DD.BLOCK_ORDER8[b] == "easy" else DD.HARD_C)
            ax.axhline(0, color="0.5", lw=0.7, ls="--", zorder=1)
            for subj, df in data[task]:
                bm = df.groupby("block")[feat].mean().dropna()
                if len(bm):
                    ax.plot(bm.index, bm.to_numpy(), color=color[subj], lw=1.5, alpha=0.9,
                            marker="o", ms=4, zorder=2)
            ax.set_title(TASK_LABEL[task], fontsize=11)
            ax.set_xlim(0.5, 8.5); ax.set_xticks(range(1, 9))
            ax.tick_params(labelsize=8)
            ax.set_xlabel("block", fontsize=9)
        handles = [Line2D([0], [0], color=color[s], lw=2, marker="o", ms=4, label=s) for s in subjects]
        handles += [Patch(color=DD.EASY_C, label="Easy block"), Patch(color=DD.HARD_C, label="High block")]
        fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False,
                   bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f"{feat}\nper-block means by subject (ses-a); line = drift shape; "
                     "shading = Easy/High blocks", fontsize=12)
        fig.tight_layout(rect=[0, 0.06, 1, 0.93])
        out_png = OUT / f"_drift_blocks_{feat}.png"
        fig.savefig(out_png, dpi=130)
        plt.close(fig)
    print("saved 27 figures -> _drift_blocks_<feature>.png")


if __name__ == "__main__":
    main()
