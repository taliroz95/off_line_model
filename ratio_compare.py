"""ratio_compare.py

Per task, compare how well three versions of the theta/alpha ratio separate Easy vs High TRIALS:
  LIN      = workload_theta_alpha_ratio            (linear ratio of linear powers; current feature)
  LOGDIFF  = theta_dB - alpha_dB                    (the ratio expressed in LOG space = log of the ratio)
  LOGDIV   = theta_dB / alpha_dB                    (literal "ratio of the log powers"; ill-posed)
where theta_dB = workload_frontal_theta_power, alpha_dB = workload_posterior_alpha_power.

Separation is measured WITHIN each ses-a recording (so between-subject offsets don't contaminate it):
  AUC      = P(High-trial value > Easy-trial value)         (rank-based; invariant to monotonic transforms)
  Cohen d  = (mean_High - mean_Easy) / pooled within-recording SD
averaged over the 12 ses-a subjects per task. Read-only.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
TASKS = [("color", "colors"), ("nback", "nback"), ("rotation", "rotation"), ("switch", "switch")]


def cohen_d(x, y):
    a, b = x[y == 1], x[y == 0]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def metrics(feat, y):
    m = np.isfinite(feat)
    if m.sum() < 8 or len(np.unique(y[m])) < 2:
        return np.nan, np.nan
    f, yy = feat[m], y[m]
    try:
        auc = roc_auc_score(yy, f)
    except Exception:
        auc = np.nan
    return auc, cohen_d(f, yy)


def main():
    print(f"{'='*92}")
    print("theta/alpha ratio: which version separates Easy vs High trials best (within-subject, ses-a)")
    print(f"{'='*92}")
    print(f"{'task':<9}{'version':<10}{'mean AUC':>10}{'|AUC-.5|':>10}{'mean d':>9}{'mean|d|':>9}"
          f"{'dir +':>7}")
    for task, disp in TASKS:
        rows = {"LIN": [], "LOGDIFF": [], "LOGDIV": []}
        for p in sorted(EEG_DIR.glob(f"{disp}_*a_eeg.csv")):
            if not re.match(rf"{disp}_\d+a_eeg\.csv", p.name):
                continue
            df = pd.read_csv(p)
            y = df["y"].to_numpy(int)
            lin = pd.to_numeric(df["workload_theta_alpha_ratio"], errors="coerce").to_numpy(float)
            th = pd.to_numeric(df["workload_frontal_theta_power"], errors="coerce").to_numpy(float)
            al = pd.to_numeric(df["workload_posterior_alpha_power"], errors="coerce").to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                logdiv = np.where(np.abs(al) > 1e-9, th / al, np.nan)
            for name, feat in [("LIN", lin), ("LOGDIFF", th - al), ("LOGDIV", logdiv)]:
                rows[name].append(metrics(feat, y))
        for name in ("LIN", "LOGDIFF", "LOGDIV"):
            arr = np.array(rows[name], float)
            aucs, ds = arr[:, 0], arr[:, 1]
            aucs, ds = aucs[np.isfinite(aucs)], ds[np.isfinite(ds)]
            mauc = np.mean(aucs); md = np.mean(ds)
            npos = int(np.sum(ds > 0))
            print(f"{task if name=='LIN' else '':<9}{name:<10}{mauc:>10.3f}{abs(mauc-0.5):>10.3f}"
                  f"{md:>+9.3f}{np.mean(np.abs(ds)):>9.3f}{f'{npos}/{len(ds)}':>7}")
        print("-" * 92)


if __name__ == "__main__":
    main()
