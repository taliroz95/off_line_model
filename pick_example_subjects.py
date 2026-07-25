"""pick_example_subjects.py

From the last per-session decision plots (frontal-theta/switch, low-beta/n-back, alpha/n-back),
score each recording for two illustration goals:

  Q1 BEST CLASSIFICATION : in-sample single-feature linear-SVM balanced accuracy (how cleanly the
                           feature separates Easy/High within that recording). Higher = better.
  Q2 DRIFT -> HARD-as-EASY: under a FIXED group threshold (single-feature SVM fit on ALL OTHER
                           recordings of that task), how many HARD blocks drift onto the EASY side,
                           combined with the within-session drift strength (|slope| of block means
                           vs block index). High = the drift visibly carries Hard blocks into Easy.

Read-only.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
SETS = [("switch", "frontal_theta", "workload_frontal_theta_power"),
        ("nback", "low_beta", "workload_low_beta_power"),
        ("nback", "alpha", "workload_posterior_alpha_power")]


def recs_for(disp):
    out = []
    for p in sorted(EEG_DIR.glob(f"{disp}_*_eeg.csv")):
        m = re.match(rf"{disp}_(\d+)([ab])_eeg\.csv", p.name)
        if m:
            out.append((int(m.group(1)), m.group(2), p))
    return out


def insample_bacc(x, y):
    m = np.isfinite(x)
    if m.sum() < 4 or len(np.unique(y[m])) < 2:
        return np.nan
    z = StandardScaler().fit_transform(x[m].reshape(-1, 1))
    clf = SVC(kernel="linear", C=1.0).fit(z, y[m])
    return balanced_accuracy_score(y[m], clf.predict(z))


def block_means(df, feat):
    v = pd.to_numeric(df[feat], errors="coerce").to_numpy(float)
    blk = df["block"].to_numpy(int)
    cond = df["condition"].astype(str).str.lower().to_numpy()
    bm = pd.DataFrame({"b": blk, "v": v, "c": cond}).groupby("b").agg(v=("v", "mean"), c=("c", "first"))
    return bm


def main():
    for disp, fname, feat in SETS:
        recs = recs_for(disp)
        # pooled group means -> fixed threshold + direction
        pooled_e, pooled_h = [], []
        per = {}
        for sn, ses, p in recs:
            df = pd.read_csv(p)
            v = pd.to_numeric(df[feat], errors="coerce").to_numpy(float)
            y = df["y"].to_numpy(int)
            bm = block_means(df, feat)
            per[(sn, ses)] = (v, y, bm)
            pooled_e += bm.loc[bm["c"] == "easy", "v"].tolist()
            pooled_h += bm.loc[bm["c"] == "hard", "v"].tolist()
        me, mh = np.nanmean(pooled_e), np.nanmean(pooled_h)
        T = (me + mh) / 2.0
        high_above = mh > me   # is High on the upper side?

        rows = []
        for (sn, ses), (v, y, bm) in per.items():
            bacc = insample_bacc(v, y)
            hb = bm[bm["c"] == "hard"]["v"].to_numpy()
            # Hard block on the EASY side of the fixed threshold T:
            hard_as_easy = int(np.sum(hb < T)) if high_above else int(np.sum(hb > T))
            # within-session drift = |slope of block means vs block index| and range
            idx = bm.index.to_numpy(float); vals = bm["v"].to_numpy(float)
            mok = np.isfinite(vals)
            slope = np.polyfit(idx[mok], vals[mok], 1)[0] if mok.sum() > 2 else np.nan
            rng = np.nanmax(vals) - np.nanmin(vals)
            rows.append(dict(sub=f"sub-{sn:02d}", ses=f"ses-{ses}", bacc=bacc,
                             hard_as_easy=hard_as_easy, n_hard=len(hb),
                             drift_slope=abs(slope), drift_range=rng))
        R = pd.DataFrame(rows)
        print(f"\n{'='*78}\n{fname.upper()}  /  {disp}   (fixed group threshold T={T:.2f} dB, "
              f"High {'above' if high_above else 'below'})\n{'='*78}")
        print("  Q1 best classification (top 5 by in-sample bal.acc):")
        for _, r in R.sort_values('bacc', ascending=False).head(5).iterrows():
            print(f"    {r['sub']} {r['ses']}  bacc={r['bacc']:.3f}  drift_slope={r['drift_slope']:.3f}")
        print("  Q2 drift -> Hard-as-Easy (top 5 by #Hard-on-Easy-side, then drift slope):")
        for _, r in R.sort_values(['hard_as_easy', 'drift_slope'], ascending=False).head(5).iterrows():
            print(f"    {r['sub']} {r['ses']}  hard_as_easy={r['hard_as_easy']}/{r['n_hard']}  "
                  f"drift_slope={r['drift_slope']:.3f}  drift_range={r['drift_range']:.2f}  bacc={r['bacc']:.3f}")


if __name__ == "__main__":
    main()
