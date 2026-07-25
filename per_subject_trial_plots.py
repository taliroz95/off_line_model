"""per_subject_trial_plots.py

Per-PARTICIPANT, per-TRIAL plots of a single EEG workload feature, one figure per subject (both
sessions stacked as panels), Easy/High blocks shaded, per-block mean overlaid.

  (2) low-beta (workload_low_beta_power, fronto-central) for the N-BACK task.
  (3) frontal-theta (workload_frontal_theta_power) for the SWITCH task - the task where frontal theta
      decodes best cross-subject (single-feature LOSO: switch 0.529/0.542 trial/block, the best of the
      four tasks; see decode_lowbeta_loso_pertask.py).

NON-DESTRUCTIVE: writes _lowbeta_nback_sub-XXX.png and _frontaltheta_switch_sub-XXX.png.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EASY_C, HARD_C = "#cfe8f3", "#fbe3d6"


def subject_numbers(disp):
    nums = set()
    for p in EEG_DIR.glob(f"{disp}_*_eeg.csv"):
        m = re.match(rf"{disp}_(\d+)[ab]_eeg\.csv", p.name)
        if m:
            nums.add(int(m.group(1)))
    return sorted(nums)


def plot_panel(ax, df, feature, feat_label):
    v = pd.to_numeric(df[feature], errors="coerce").to_numpy(float)
    blk = df["block"].to_numpy(int)
    cond = df["condition"].astype(str).to_numpy()
    trial = np.arange(len(df))
    for b in np.unique(blk):
        idx = np.where(blk == b)[0]
        c = EASY_C if cond[idx[0]].lower() == "easy" else HARD_C
        ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=c, lw=0, zorder=0)
    ax.axhline(0, color="0.5", lw=0.7, ls="--", zorder=1)
    ax.plot(trial, v, lw=0.6, color="0.45", alpha=0.5, zorder=2)
    ax.scatter(trial, v, s=9, color="#1f77b4", alpha=0.85, lw=0, zorder=3)
    bx = pd.DataFrame({"b": blk, "t": trial}).groupby("b")["t"].mean()
    bm = pd.DataFrame({"b": blk, "v": v}).groupby("b")["v"].mean()
    ax.plot(bx.to_numpy(), bm.to_numpy(), color="crimson", lw=2, marker="o", ms=4, zorder=4)
    ax.set_ylabel(feat_label, fontsize=9)
    ax.tick_params(labelsize=8)


def run(disp, task_label, feature, feat_label, out_prefix):
    nums = subject_numbers(disp)
    print(f"\n{task_label}: {len(nums)} subjects -> {feat_label}")
    for sn in nums:
        sessions = [s for s in ("a", "b") if (EEG_DIR / f"{disp}_{sn:02d}{s}_eeg.csv").exists()]
        if not sessions:
            continue
        fig, axes = plt.subplots(len(sessions), 1, figsize=(12, 3.3 * len(sessions)), squeeze=False)
        for ax, sess in zip(axes[:, 0], sessions):
            df = pd.read_csv(EEG_DIR / f"{disp}_{sn:02d}{sess}_eeg.csv")
            plot_panel(ax, df, feature, feat_label)
            ax.set_title(f"sub-{sn:02d}  ses-{sess}  ({len(df)} trials)", fontsize=10)
        axes[-1, 0].set_xlabel("trial index within the recording", fontsize=10)
        handles = [Patch(color=EASY_C, label="Easy block"), Patch(color=HARD_C, label="High block"),
                   plt.Line2D([0], [0], color="#1f77b4", marker="o", ls="", ms=6, label="trial value"),
                   plt.Line2D([0], [0], color="crimson", lw=2, marker="o", ms=4, label="block mean")]
        fig.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=4,
                   bbox_to_anchor=(0.99, 1.0))
        fig.suptitle(f"{feat_label} per trial - {task_label} - sub-{sn:02d}", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(OUT / f"{out_prefix}_sub-{sn:02d}.png", dpi=130)
        plt.close(fig)
        print(f"  saved {out_prefix}_sub-{sn:02d}.png  (sessions: {sessions})")


def main():
    # (2) low-beta, n-back
    run("nback", "n-back", "workload_low_beta_power", "fronto-central low-beta power (dB vs rest)",
        "_lowbeta_nback")
    # (3) frontal theta, switch (best-decoding task for frontal theta)
    run("switch", "switch", "workload_frontal_theta_power", "frontal-theta power (dB vs rest)",
        "_frontaltheta_switch")


if __name__ == "__main__":
    main()
