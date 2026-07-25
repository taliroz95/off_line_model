"""drift_trend.py

Direction/strength of the within-session DRIFT for the three example features, controlling for the
Easy/High load effect. For each recording: OLS  value ~ 1 + block_index + condition(y), and the
block_index coefficient = drift slope (dB per block, load-removed). Aggregated over all recordings of
each feature's task (12 subjects x 2 sessions), plus the mean recording-centred block trajectory
(shape). Read-only.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
SETS = [("switch", "frontal-theta", "workload_frontal_theta_power"),
        ("nback", "low-beta", "workload_low_beta_power"),
        ("nback", "posterior-alpha", "workload_posterior_alpha_power")]


def recs(disp):
    out = []
    for p in sorted(EEG_DIR.glob(f"{disp}_*_eeg.csv")):
        if re.match(rf"{disp}_\d+[ab]_eeg\.csv", p.name):
            out.append(p)
    return out


def drift_slope(df, feat):
    v = pd.to_numeric(df[feat], errors="coerce").to_numpy(float)
    b = df["block"].to_numpy(float)
    y = df["y"].to_numpy(float)
    m = np.isfinite(v)
    if m.sum() < 10 or len(np.unique(b[m])) < 3:
        return np.nan
    X = np.column_stack([np.ones(m.sum()), b[m], y[m]])   # intercept, block, condition
    coef, *_ = np.linalg.lstsq(X, v[m], rcond=None)
    return coef[1]   # dB per block, controlling for load


def centred_traj(df, feat):
    v = pd.to_numeric(df[feat], errors="coerce").to_numpy(float)
    b = df["block"].to_numpy(int)
    bm = pd.Series(v).groupby(b).mean()
    return bm - bm.mean()   # remove recording offset, keep shape


def main():
    for disp, name, feat in SETS:
        slopes, trajs = [], {}
        for p in recs(disp):
            df = pd.read_csv(p)
            s = drift_slope(df, feat)
            if np.isfinite(s):
                slopes.append(s)
            ct = centred_traj(df, feat)
            for blk, val in ct.items():
                trajs.setdefault(int(blk), []).append(val)
        slopes = np.array(slopes)
        mean = slopes.mean(); se = slopes.std(ddof=1) / np.sqrt(len(slopes))
        t = mean / se if se > 0 else np.nan
        pos = int(np.sum(slopes > 0)); n = len(slopes)
        total = mean * 7   # blocks 1->8 span = 7 steps
        direction = "UP (rises over session)" if mean > 0 else "DOWN (falls over session)"
        print(f"\n{'='*72}\n{name.upper()}  /  {disp}   (n={n} recordings)\n{'='*72}")
        print(f"  drift slope (load-removed): {mean:+.3f} dB/block  (SE {se:.3f}, t={t:+.2f})")
        print(f"  total drift across session (7 blocks): {total:+.2f} dB  ->  {direction}")
        print(f"  sign consistency: {pos}/{n} recordings drift positive ({100*pos/n:.0f}%)")
        bl = sorted(trajs)
        traj_mean = [np.mean(trajs[b]) for b in bl]
        print("  mean recording-centred block trajectory (dB, offset removed):")
        print("    block:  " + "  ".join(f"{b:>5}" for b in bl))
        print("    value:  " + "  ".join(f"{x:+.2f}" for x in traj_mean))


if __name__ == "__main__":
    main()
