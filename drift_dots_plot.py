"""drift_dots_plot.py

Per-task scatter of every baseline-corrected feature EXCEPT the 186 single-channel EEG
powers (so: the 5 workload EEG aggregates + the 22 physio features = 27 panels per task).
Each panel: one dot per trial, coloured by subject (ses-a, 12 subjects), with that subject's
per-block mean drawn as a connected line (the drift shape), and the Easy/High block structure
shaded in the background. Visualizes inter-subject offset, the within-session drift per feature,
and how the drift shape differs across subjects. One figure per task -> 4 PNGs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
PHYSIO_DIR = ROOT / "features_physio_25062026"
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
META = ["subject", "session", "task", "label", "block", "condition", "y"]

TASKS = [("color", "colors", 16), ("nback", "nback", 40),
         ("rotation", "rotation", 12), ("switch", "switch", 40)]   # (task, display, trials/block modal)
BLOCK_ORDER8 = ["easy", "hard", "hard", "easy", "easy", "hard", "hard", "easy"]

WORKLOAD = ["workload_frontal_theta_power", "workload_posterior_alpha_power",
            "workload_low_beta_power", "workload_theta_alpha_ratio", "workload_engagement_index"]
PHYSIO = ["ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR", "ecg_HRV_RMSSD", "ecg_HRV_pNN50",
          "resp_rate_per_min", "resp_respiration_amplitude", "resp_rate_std",
          "gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL", "gsr_SCR_count", "gsr_mean_SCR_amplitude",
          "gsr_mean_SCR_latency", "gsr_SCR_area", "gsr_SCR_area_AUC",
          "eog_blink_count", "eog_blink_rate", "eog_blink_mean_amplitude", "eog_heog_std", "eog_heog_range"]
FEATURES = WORKLOAD + PHYSIO   # 27

EASY_C, HARD_C = "#cfe8f3", "#fbe3d6"


def load_task(disp):
    """ses-a recordings for one task: list of (subject, trial_df with the 27 features + block)."""
    out = []
    for ef in sorted(EEG_DIR.glob(f"{disp}_*a_eeg.csv")):
        lab = ef.name[:-len("_eeg.csv")]
        pf = PHYSIO_DIR / f"{lab}_physio.csv"
        if not pf.exists():
            continue
        e = pd.read_csv(ef); p = pd.read_csv(pf)
        n = min(len(e), len(p))
        df = pd.DataFrame({"block": e["block"].to_numpy()[:n]})
        for c in WORKLOAD:
            df[c] = pd.to_numeric(e[c], errors="coerce").to_numpy()[:n] if c in e else np.nan
        for c in PHYSIO:
            df[c] = pd.to_numeric(p[c], errors="coerce").to_numpy()[:n] if c in p else np.nan
        df["trial"] = np.arange(n)
        out.append((str(e["subject"].iloc[0]), df))
    return out


def main():
    subjects = sorted({s for _, disp, _ in TASKS
                       for s, _ in load_task(disp)}, key=lambda x: int(x.split("-")[1]))
    cmap = plt.get_cmap("tab20")
    color = {s: cmap(i % 20) for i, s in enumerate(subjects)}
    print(f"{len(subjects)} subjects: {subjects}")

    saved = []
    for task, disp, tpb in TASKS:
        recs = load_task(disp)
        if not recs:
            print(f"  no data for {task}"); continue
        ncols, nrows = 6, 5
        fig, axes = plt.subplots(nrows, ncols, figsize=(22, 15), sharex=True)
        axes = axes.ravel()
        xmax = max(len(df) for _, df in recs)

        for fi, feat in enumerate(FEATURES):
            ax = axes[fi]
            # Easy/High block shading (modal 8-block design; early-subject color has 6 blocks)
            for b in range(8):
                ax.axvspan(b * tpb, (b + 1) * tpb,
                           color=EASY_C if BLOCK_ORDER8[b] == "easy" else HARD_C, lw=0, zorder=0)
            ax.axhline(0, color="0.5", lw=0.7, ls="--", zorder=1)
            for subj, df in recs:
                v = df[feat].to_numpy(float)
                ax.scatter(df["trial"], v, s=5, color=color[subj], alpha=0.30,
                           lw=0, zorder=2)
                # per-subject block-mean line (drift shape), using the subject's own blocks
                bm = df.groupby("block").agg(x=("trial", "mean"), y=(feat, "mean")).dropna()
                if len(bm) >= 2:
                    ax.plot(bm["x"], bm["y"], color=color[subj], lw=1.4, alpha=0.9,
                            marker="o", ms=3, zorder=3)
            ax.set_title(feat, fontsize=8)
            ax.tick_params(labelsize=6)
            ax.set_xlim(0, xmax)
        # legend in a spare cell
        for j in range(len(FEATURES), len(axes)):
            axes[j].axis("off")
        leg_ax = axes[len(FEATURES)]
        handles = [Line2D([0], [0], color=color[s], lw=2, marker="o", ms=4,
                          label=s) for s in subjects]
        handles += [Patch(color=EASY_C, label="Easy block"), Patch(color=HARD_C, label="High block")]
        leg_ax.legend(handles=handles, loc="center", fontsize=8, ncol=2, frameon=False,
                      title="subject (ses-a)")
        fig.suptitle(f"{task} - baseline-corrected features per trial, by subject (ses-a)\n"
                     "dots = trials; line = per-subject block means (drift shape); "
                     "shading = Easy/High blocks", fontsize=13)
        fig.supxlabel("trial index within the recording", fontsize=11)
        fig.tight_layout(rect=[0, 0.01, 1, 0.96])
        out_png = OUT / f"_drift_dots_{task}.png"
        fig.savefig(out_png, dpi=130)
        plt.close(fig)
        saved.append(out_png.name)
        print(f"  saved {out_png.name}  ({len(recs)} subjects)")
    print("\nsaved:", saved)


if __name__ == "__main__":
    main()
