"""per_session_decision_plots.py

Per-(subject, SESSION) per-trial plots of a single EEG workload feature, with a DECISION LINE.

Three features, each in its best-decoding task:
  frontal-theta  (workload_frontal_theta_power)   -> SWITCH
  low-beta       (workload_low_beta_power, FC)     -> N-BACK
  posterior-alpha(workload_posterior_alpha_power)  -> N-BACK

One SEPARATE figure per session (not stacked). Each figure: per-trial feature value (dots) + per-block
mean (red) + Easy/High shading + the DECISION LINE = the boundary of a single-feature linear SVM (C=1)
fit on THAT recording's own trials (in-sample), drawn as a horizontal line in the feature's units, with
its in-sample balanced accuracy and which side is predicted High.

NON-DESTRUCTIVE: writes _<feat>_<task>_sub-XX_ses-Y.png; previous combined plots are kept.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EASY_C, HARD_C = "#cfe8f3", "#fbe3d6"

FEATURES = [
    ("switch", "switch", "workload_frontal_theta_power", "frontal-theta power (dB vs rest)", "_frontaltheta_switch"),
    ("nback", "n-back", "workload_low_beta_power", "fronto-central low-beta power (dB vs rest)", "_lowbeta_nback"),
    ("nback", "n-back", "workload_posterior_alpha_power", "posterior-alpha power (dB vs rest)", "_alpha_nback"),
]


def subject_numbers(disp):
    nums = set()
    for p in EEG_DIR.glob(f"{disp}_*_eeg.csv"):
        m = re.match(rf"{disp}_(\d+)[ab]_eeg\.csv", p.name)
        if m:
            nums.add(int(m.group(1)))
    return sorted(nums)


def decision_threshold(x, y):
    """Single-feature linear SVM (C=1) on this recording; return (raw_threshold, high_above, in_sample_bacc)."""
    m = np.isfinite(x)
    if m.sum() < 4 or len(np.unique(y[m])) < 2:
        return None
    xf, yf = x[m], y[m]
    sc = StandardScaler().fit(xf.reshape(-1, 1))
    z = sc.transform(xf.reshape(-1, 1))
    clf = SVC(kernel="linear", C=1.0).fit(z, yf)
    w = float(clf.coef_[0, 0]); b = float(clf.intercept_[0])
    if w == 0:
        return None
    z0 = -b / w
    x0 = float(sc.mean_[0] + z0 * sc.scale_[0])         # boundary back in raw feature units
    bacc = balanced_accuracy_score(yf, clf.predict(z))
    return x0, (w > 0), float(bacc)                      # w>0 -> higher feature predicted High


def run(disp, task_label, feature, feat_label, prefix):
    nums = subject_numbers(disp)
    print(f"\n{task_label} / {feature}: {len(nums)} subjects")
    n = 0
    for sn in nums:
        for sess in ("a", "b"):
            f = EEG_DIR / f"{disp}_{sn:02d}{sess}_eeg.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            v = pd.to_numeric(df[feature], errors="coerce").to_numpy(float)
            y = df["y"].to_numpy(int)
            blk = df["block"].to_numpy(int)
            cond = df["condition"].astype(str).to_numpy()
            trial = np.arange(len(df))

            fig, ax = plt.subplots(figsize=(12, 4.2))
            for b in np.unique(blk):
                idx = np.where(blk == b)[0]
                c = EASY_C if cond[idx[0]].lower() == "easy" else HARD_C
                ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=c, lw=0, zorder=0)
            ax.axhline(0, color="0.5", lw=0.7, ls="--", zorder=1)
            ax.plot(trial, v, lw=0.6, color="0.45", alpha=0.5, zorder=2)
            ax.scatter(trial, v, s=10, color="#1f77b4", alpha=0.85, lw=0, zorder=3)
            bx = pd.DataFrame({"b": blk, "t": trial}).groupby("b")["t"].mean()
            bm = pd.DataFrame({"b": blk, "v": v}).groupby("b")["v"].mean()
            ax.plot(bx.to_numpy(), bm.to_numpy(), color="crimson", lw=2, marker="o", ms=4, zorder=4)

            dt = decision_threshold(v, y)
            if dt is not None:
                x0, high_above, bacc = dt
                ax.axhline(x0, color="black", lw=1.9, ls="-", zorder=5)
                side = "High above / Easy below" if high_above else "High below / Easy above"
                ax.text(0.005, 0.97, f"decision line @ {x0:.2f} dB\n{side}\nin-sample bal.acc = {bacc:.2f}",
                        transform=ax.transAxes, va="top", ha="left", fontsize=8,
                        bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=0.85), zorder=6)

            ax.set_xlabel("trial index within the recording", fontsize=10)
            ax.set_ylabel(feat_label, fontsize=9)
            ax.set_title(f"{feat_label} per trial - {task_label} - sub-{sn:02d} ses-{sess} "
                         f"({len(df)} trials)", fontsize=11)
            handles = [Patch(color=EASY_C, label="Easy block"), Patch(color=HARD_C, label="High block"),
                       Line2D([0], [0], color="#1f77b4", marker="o", ls="", ms=6, label="trial value"),
                       Line2D([0], [0], color="crimson", lw=2, marker="o", ms=4, label="block mean"),
                       Line2D([0], [0], color="black", lw=1.9, label="decision line (SVM)")]
            ax.legend(handles=handles, fontsize=7, ncol=5, loc="upper right", frameon=False)
            fig.tight_layout()
            fig.savefig(OUT / f"{prefix}_sub-{sn:02d}_ses-{sess}.png", dpi=130)
            plt.close(fig)
            n += 1
    print(f"  saved {n} figures for {prefix}")


def main():
    for disp, task_label, feature, feat_label, prefix in FEATURES:
        run(disp, task_label, feature, feat_label, prefix)


if __name__ == "__main__":
    main()
