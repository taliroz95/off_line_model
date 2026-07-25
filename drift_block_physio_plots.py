"""drift_block_physio_plots.py

Re-create the section-47 (per-trial dots) and section-48 (per-block) drift plots, but with the
PHYSIOLOGICAL features taken from the WHOLE-BLOCK extraction (features_physio_block_25062026) instead
of the 8 s windows. The 5 workload EEG features stay at 8 s (block-level physio only). Because the
block physio is one constant value per block, in the dots plot it appears as a flat segment per block
(its block value), which is exactly the whole-block drift.

NON-DESTRUCTIVE: writes NEW files (_drift_dots_blockphysio_<task>.png x4,
_drift_blocks_blockphysio_<feature>.png x27); the originals (_drift_dots_*, _drift_blocks_*) are kept.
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
import drift_dots_plot as DD

OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
# OVERRIDE the physio source to the whole-block features (EEG stays 8 s).
DD.PHYSIO_DIR = DD.ROOT / "features_physio_block_25062026"
TASK_LABEL = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
PHYSSET = set(DD.PHYSIO)


def subjects_and_colors():
    subs = sorted({s for _, disp, _ in DD.TASKS for s, _ in DD.load_task(disp)},
                  key=lambda x: int(x.split("-")[1]))
    cmap = plt.get_cmap("tab20")
    return subs, {s: cmap(i % 20) for i, s in enumerate(subs)}


def dots(subjects, color):
    for task, disp, tpb in DD.TASKS:
        recs = DD.load_task(disp)
        if not recs:
            continue
        fig, axes = plt.subplots(5, 6, figsize=(22, 15), sharex=True)
        axes = axes.ravel()
        xmax = max(len(df) for _, df in recs)
        for fi, feat in enumerate(DD.FEATURES):
            ax = axes[fi]
            for b in range(8):
                ax.axvspan(b * tpb, (b + 1) * tpb,
                           color=DD.EASY_C if DD.BLOCK_ORDER8[b] == "easy" else DD.HARD_C, lw=0, zorder=0)
            ax.axhline(0, color="0.5", lw=0.7, ls="--", zorder=1)
            for subj, df in recs:
                v = df[feat].to_numpy(float)
                ax.scatter(df["trial"], v, s=5, color=color[subj], alpha=0.30, lw=0, zorder=2)
                bm = df.groupby("block").agg(x=("trial", "mean"), y=(feat, "mean")).dropna()
                if len(bm) >= 2:
                    ax.plot(bm["x"], bm["y"], color=color[subj], lw=1.4, alpha=0.9, marker="o", ms=3, zorder=3)
            tag = "  [WHOLE-BLOCK]" if feat in PHYSSET else "  [8 s]"
            ax.set_title(feat + tag, fontsize=8)
            ax.tick_params(labelsize=6); ax.set_xlim(0, xmax)
        for j in range(len(DD.FEATURES), len(axes)):
            axes[j].axis("off")
        handles = [Line2D([0], [0], color=color[s], lw=2, marker="o", ms=4, label=s) for s in subjects]
        handles += [Patch(color=DD.EASY_C, label="Easy block"), Patch(color=DD.HARD_C, label="High block")]
        axes[len(DD.FEATURES)].legend(handles=handles, loc="center", fontsize=8, ncol=2, frameon=False,
                                      title="subject (ses-a)")
        fig.suptitle(f"{task} - per-trial features by subject (ses-a)  |  PHYSIOLOGY = WHOLE-BLOCK values "
                     "(EEG workload stays 8 s)\ndots = trials; line = per-subject block means; "
                     "shading = Easy/High blocks", fontsize=13)
        fig.supxlabel("trial index within the recording", fontsize=11)
        fig.tight_layout(rect=[0, 0.01, 1, 0.95])
        fig.savefig(OUT / f"_drift_dots_blockphysio_{task}.png", dpi=130)
        plt.close(fig)
        print(f"  saved _drift_dots_blockphysio_{task}.png")


def blocks(subjects, color):
    data = {task: DD.load_task(disp) for task, disp, _ in DD.TASKS}
    for feat in DD.FEATURES:
        is_phys = feat in PHYSSET
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for (task, disp, _), ax in zip(DD.TASKS, axes.ravel()):
            for b in range(8):
                ax.axvspan(b + 0.5, b + 1.5, lw=0, zorder=0,
                           color=DD.EASY_C if DD.BLOCK_ORDER8[b] == "easy" else DD.HARD_C)
            ax.axhline(0, color="0.5", lw=0.7, ls="--", zorder=1)
            for subj, df in data[task]:
                bm = df.groupby("block")[feat].mean().dropna()
                if len(bm):
                    ax.plot(bm.index, bm.to_numpy(), color=color[subj], lw=1.5, alpha=0.9,
                            marker="o", ms=4, zorder=2)
            ax.set_title(TASK_LABEL[task], fontsize=11)
            ax.set_xlim(0.5, 8.5); ax.set_xticks(range(1, 9)); ax.tick_params(labelsize=8)
            ax.set_xlabel("block", fontsize=9)
        handles = [Line2D([0], [0], color=color[s], lw=2, marker="o", ms=4, label=s) for s in subjects]
        handles += [Patch(color=DD.EASY_C, label="Easy block"), Patch(color=DD.HARD_C, label="High block")]
        fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False,
                   bbox_to_anchor=(0.5, -0.02))
        src = "WHOLE-BLOCK value" if is_phys else "block mean of 8 s windows"
        fig.suptitle(f"{feat}  ({src})\nper-block by subject (ses-a); shading = Easy/High blocks",
                     fontsize=12)
        fig.tight_layout(rect=[0, 0.06, 1, 0.93])
        fig.savefig(OUT / f"_drift_blocks_blockphysio_{feat}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    print(f"  saved {len(DD.FEATURES)} _drift_blocks_blockphysio_<feature>.png")


def main():
    subjects, color = subjects_and_colors()
    print(f"{len(subjects)} subjects; physio source = {DD.PHYSIO_DIR.name}")
    dots(subjects, color)
    blocks(subjects, color)


if __name__ == "__main__":
    main()
