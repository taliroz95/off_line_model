"""drift_blocks_clean_plot.py

Outlier-removed version of drift_blocks_plot.py (section 48). For each feature, subjects whose
pooled ses-a values are statistical outliers (modified z-score |z|>3.5 on the per-subject level
OR spread, Iglewicz-Hoaglin) are dropped from that feature's figure, so the remaining subjects'
drift shapes are not squashed by extreme/corrupted-channel subjects. Legend fixed (saved with
bbox_inches='tight'). Writes _drift_blocks_clean_<feature>.png + _outlier_map.json.
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import drift_dots_plot as DD

OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
TASK_LABEL = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
Z = 3.5   # modified-z outlier threshold


def modz(x):
    x = np.asarray(x, float); m = np.nanmedian(x); mad = np.nanmedian(np.abs(x - m))
    return np.zeros_like(x) if mad == 0 else 0.6745 * (x - m) / mad


def main():
    data = {t: DD.load_task(disp) for t, disp, _ in DD.TASKS}
    subjects = sorted({s for recs in data.values() for s, _ in recs},
                      key=lambda x: int(x.split("-")[1]))
    cmap = plt.get_cmap("tab20")
    color = {s: cmap(i % 20) for i, s in enumerate(subjects)}

    # per-feature pooled (across tasks) per-subject level & spread -> outlier set
    def pooled(subj, feat):
        v = []
        for t, _, _ in DD.TASKS:
            for s, df in data[t]:
                if s == subj and feat in df:
                    v.append(pd.to_numeric(df[feat], errors="coerce").to_numpy(float))
        v = np.concatenate(v) if v else np.array([np.nan]); v = v[np.isfinite(v)]
        return (np.median(v), np.std(v)) if v.size else (np.nan, np.nan)

    outliers = {}
    for feat in DD.FEATURES:
        med = np.array([pooled(s, feat)[0] for s in subjects])
        sd = np.array([pooled(s, feat)[1] for s in subjects])
        zL, zS = modz(med), modz(sd)
        outliers[feat] = sorted(subjects[i] for i in range(len(subjects))
                                if abs(zL[i]) > Z or abs(zS[i]) > Z)
    (OUT / "_outlier_map.json").write_text(json.dumps(outliers, indent=2), encoding="utf-8")
    print("removed per feature:")
    for f, o in outliers.items():
        if o:
            print(f"  {f}: {o}")

    for feat in DD.FEATURES:
        drop = set(outliers[feat])
        kept = [s for s in subjects if s not in drop]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for (task, disp, _), ax in zip(DD.TASKS, axes.ravel()):
            for b in range(8):
                ax.axvspan(b + 0.5, b + 1.5, lw=0, zorder=0,
                           color=DD.EASY_C if DD.BLOCK_ORDER8[b] == "easy" else DD.HARD_C)
            ax.axhline(0, color="0.5", lw=0.7, ls="--", zorder=1)
            for subj, df in data[task]:
                if subj in drop:
                    continue
                bm = df.groupby("block")[feat].mean().dropna()
                if len(bm):
                    ax.plot(bm.index, bm.to_numpy(), color=color[subj], lw=1.5, alpha=0.9,
                            marker="o", ms=4, zorder=2)
            ax.set_title(TASK_LABEL[task], fontsize=11)
            ax.set_xlim(0.5, 8.5); ax.set_xticks(range(1, 9)); ax.tick_params(labelsize=8)
            ax.set_xlabel("block", fontsize=9)
        handles = [Line2D([0], [0], color=color[s], lw=2, marker="o", ms=4, label=s) for s in kept]
        handles += [Patch(color=DD.EASY_C, label="Easy block"), Patch(color=DD.HARD_C, label="High block")]
        leg = fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False,
                         bbox_to_anchor=(0.5, 0.0))
        rem = f"  (removed: {', '.join(drop)})" if drop else "  (no outliers removed)"
        fig.suptitle(f"{feat} - OUTLIERS REMOVED\nper-block means by subject (ses-a); "
                     f"shading = Easy/High blocks.{rem}", fontsize=11)
        fig.tight_layout(rect=[0, 0.10, 1, 0.92])
        out_png = OUT / f"_drift_blocks_clean_{feat}.png"
        fig.savefig(out_png, dpi=130, bbox_inches="tight", bbox_extra_artists=[leg])
        plt.close(fig)
    print("\nsaved 27 clean figures -> _drift_blocks_clean_<feature>.png")


if __name__ == "__main__":
    main()
