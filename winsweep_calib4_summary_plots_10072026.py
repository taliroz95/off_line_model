"""winsweep_calib4_summary_plots_10072026.py  -  summary figures for the 15 s CALIBRATION experiment:
  A) overall balanced accuracy, regime x 5 feature sets (grouped bars, chance 0.50).
  B) calibration effect: generalization regimes (FULL set), calib4 vs the original NO-calibration 15 s
     result (_winsweep_results_10072026), showing how much the target's first-4-block calibration adds.
-> _winsweep_calib4_report_10072026/ . NON-DESTRUCTIVE."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
CAL = HERE / "_winsweep_calib4_results_10072026"
ORIG = HERE / "_winsweep_results_10072026"
OUT = HERE / "_winsweep_calib4_report_10072026"; OUT.mkdir(exist_ok=True)
SIZE = "w15"
FEATS = ["eeg", "physio", "eog", "eeg_physio", "full"]
FLAB = {"eeg": "EEG", "physio": "Physio", "eog": "EOG", "eeg_physio": "EEG+Physio", "full": "All"}
FCOL = {"eeg": "#4C72B0", "physio": "#55A868", "eog": "#8172B3", "eeg_physio": "#DD8452", "full": "#C44E52"}
REG_LABEL = {"within": "within", "xsession": "x-session", "pairwise": "pairwise\n(diff-subj)",
             "loso": "LOSO", "loto_cross": "LOTO-cross", "loto_within": "LOTO-within",
             "xsubj_xtask": "x-subj\n+x-task"}
REGS = list(REG_LABEL)


def load(folder, sub):
    p = folder / f"{SIZE}_{sub}.json"
    return json.load(open(p)) if p.exists() else {}


def overall(res, reg):
    d = res.get(reg)
    if not d:
        return np.nan
    if reg == "pairwise":
        return d.get("overall_diff_subject", np.nan)
    if reg in ("loso", "loto_cross"):
        return d.get("all", {}).get("overall", np.nan)
    return d.get("overall", np.nan)


def plot_grouped():
    data = {sub: [overall(load(CAL, sub), r) for r in REGS] for sub in FEATS}
    x = np.arange(len(REGS)); w = 0.16
    fig, ax = plt.subplots(figsize=(15, 6.5))
    for i, sub in enumerate(FEATS):
        ax.bar(x + (i - 2) * w, data[sub], w, label=FLAB[sub], color=FCOL[sub])
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance")
    ax.set_xticks(x); ax.set_xticklabels([REG_LABEL[r] for r in REGS], fontsize=10)
    ax.set_ylabel("overall balanced accuracy"); ax.set_ylim(0.40, 0.72)
    ax.set_title("CALIBRATION @ 15 s  -  overall balanced accuracy by regime and feature set\n"
                 "(target's first 4 blocks calibrate generalization; test on blocks 5-8; within unchanged)",
                 fontsize=12, fontweight="bold")
    ax.legend(ncol=6, fontsize=9, loc="upper right")
    for i, sub in enumerate(FEATS):
        for xi, v in zip(x + (i - 2) * w, data[sub]):
            if np.isfinite(v):
                ax.text(xi, v + 0.004, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
    fig.tight_layout(); fig.savefig(OUT / "A_overall_by_regime_featureset.png", dpi=140); plt.close(fig)


def plot_calib_effect():
    gen = ["xsession", "pairwise", "loso", "loto_cross", "loto_within", "xsubj_xtask"]
    cal = [overall(load(CAL, "full"), r) for r in gen]
    org = [overall(load(ORIG, "full"), r) for r in gen]
    x = np.arange(len(gen)); w = 0.38
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - w / 2, org, w, label="no calibration (15 s)", color="#B0B0B0")
    ax.bar(x + w / 2, cal, w, label="+ first-4-block calibration", color="#C44E52")
    ax.axhline(0.5, color="k", ls="--", lw=1)
    for xi, o, c in zip(x, org, cal):
        if np.isfinite(o):
            ax.text(xi - w / 2, o + 0.004, f"{o:.3f}", ha="center", va="bottom", fontsize=8)
        if np.isfinite(c):
            ax.text(xi + w / 2, c + 0.004, f"{c:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        if np.isfinite(o) and np.isfinite(c):
            ax.text(xi, max(o, c) + 0.02, f"{c - o:+.3f}", ha="center", va="bottom", fontsize=8.5,
                    color=("#1a7d1a" if c >= o else "#b00"))
    ax.set_xticks(x); ax.set_xticklabels([REG_LABEL[r].replace("\n", " ") for r in gen], fontsize=10)
    ax.set_ylabel("overall balanced accuracy (FULL feature set)"); ax.set_ylim(0.40, 0.72)
    ax.set_title("Calibration effect @ 15 s (FULL set): target's first 4 blocks added to training + seed z-norm\n"
                 "generalization regimes only (within is unchanged); delta = calibration gain",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "B_calibration_effect_full.png", dpi=140); plt.close(fig)


def main():
    plot_grouped()
    plot_calib_effect()
    print("saved A_overall_by_regime_featureset.png, B_calibration_effect_full.png to", OUT.name)


if __name__ == "__main__":
    main()
