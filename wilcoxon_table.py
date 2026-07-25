"""wilcoxon_table.py

For each canonical EEG workload feature, test whether it differs between Easy and High blocks with a
PAIRED Wilcoxon signed-rank test on the per-subject (High-mean minus Easy-mean) difference:
  - per task: 12 ses-a subjects -> 12 paired differences -> Wilcoxon p
  - over all tasks: pool the 12 subjects x 4 tasks = 48 paired differences -> Wilcoxon p
Also reports the overall mean High-minus-Easy (direction). Read-only.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
TASKS = [("color", "colors"), ("nback", "nback"), ("rotation", "rotation"), ("switch", "switch")]

FEATS = [
    ("frontal-midline theta (dB)",        lambda df: df["workload_frontal_theta_power"]),
    ("posterior alpha (dB)",              lambda df: df["workload_posterior_alpha_power"]),
    ("fronto-central low-beta (dB)",      lambda df: df["workload_low_beta_power"]),
    ("theta/alpha ratio - LINEAR",        lambda df: df["workload_theta_alpha_ratio"]),
    ("theta/alpha ratio - LOG (thdB-aldB)", lambda df: df["workload_frontal_theta_power"]
                                                       - df["workload_posterior_alpha_power"]),
    ("engagement index (Pope)",           lambda df: df["workload_engagement_index"]),
]


def subj_diffs(disp, getter):
    """Per-subject (mean over High trials - mean over Easy trials) for one task."""
    diffs = []
    for p in sorted(EEG_DIR.glob(f"{disp}_*a_eeg.csv")):
        if not re.match(rf"{disp}_\d+a_eeg\.csv", p.name):
            continue
        df = pd.read_csv(p)
        y = df["y"].to_numpy(int)
        f = pd.to_numeric(getter(df), errors="coerce").to_numpy(float)
        hi = f[(y == 1) & np.isfinite(f)]
        lo = f[(y == 0) & np.isfinite(f)]
        if hi.size and lo.size:
            diffs.append(hi.mean() - lo.mean())
    return np.array(diffs, float)


def pwilcox(d):
    d = d[np.isfinite(d)]
    if d.size < 4 or np.allclose(d, 0):
        return np.nan
    try:
        return float(wilcoxon(d)[1])
    except Exception:
        return np.nan


def fmt(p):
    if not np.isfinite(p):
        return "  n/a"
    s = f"{p:.3f}" if p >= 0.001 else "<.001"
    return s + ("*" if p < 0.05 else " ")


def main():
    print(f"{'='*108}")
    print("Wilcoxon signed-rank p (paired, per-subject High-minus-Easy); * = p<0.05.  Last col = overall "
          "High-Easy dir.")
    print(f"{'='*108}")
    print(f"{'EEG feature':<38}{'color':>9}{'n-back':>9}{'rotation':>9}{'switch':>9}"
          f"{'ALL(48)':>9}{'  dir(ALL)':>12}")
    for name, getter in FEATS:
        cells, pooled = [], []
        for task, disp in TASKS:
            d = subj_diffs(disp, getter)
            cells.append(pwilcox(d))
            pooled.extend(d.tolist())
        pooled = np.array(pooled, float)
        p_all = pwilcox(pooled)
        mean_all = np.nanmean(pooled)
        dirn = f"{mean_all:+.3f}"
        print(f"{name:<38}{fmt(cells[0]):>9}{fmt(cells[1]):>9}{fmt(cells[2]):>9}{fmt(cells[3]):>9}"
              f"{fmt(p_all):>9}{dirn:>12}")
    print(f"{'='*108}")
    print("n = 12 ses-a subjects per task (paired); ALL = pooled 12 subjects x 4 tasks = 48 paired diffs.")


if __name__ == "__main__":
    main()
