"""svetatest_complexity_hilbert.py

Bounded head-to-head test of Sveta's claim that COMPLEXITY and HILBERT features are her
strongest, on THIS dataset. NON-DESTRUCTIVE (new script; reads FIFs + existing eeg CSVs; writes
only _svetatest_* artifacts). No originals touched.

New features (computed per 8 s trial window on the REGION-MEAN signal, so they line up with the
region-mean 'posterior alpha' the user already uses):
  posterior region (Pz P3 P4 POz Oz O1 O2):
     sampen_post           - sample entropy (m=2, r=0.2*SD), on the region-mean, ds to 75 Hz
     fd_post               - Higuchi fractal dimension (kmax=10)
     hilb_alpha_mean_post  - Hilbert 8-13 Hz envelope mean power (dB)  [~= alpha power; sanity]
     hilb_alpha_slope_post - within-trial slope of that dB power (dB/s) [genuine dynamics]
  frontal-midline region (Fz FCz Cz):
     sampen_front, fd_front
References (loaded from the user's real features_eeg_25062026, baseline-corrected dB):
     workload_posterior_alpha_power  (the user's best marker)
     workload_frontal_theta_power

Windows/blocks/labels come from extract_eeg_25062026 (identical to the real pipeline). Decoding =
within-subject block-CV (StratifiedGroupKFold, whole blocks held out), linear SVM, balanced acc,
per task + overall, RAW and with the section-54 LEAK-FREE per-fold detrend. Single feature each,
plus an L1-SVM over the 6 new features. n-back is the focus task.

Usage: python svetatest_complexity_hilbert.py [smoke]
"""
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from scipy.spatial.distance import pdist
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import balanced_accuracy_score

import mne

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EEG_DIR = E.OUTPUT_ROOT / "features_eeg_25062026"
DS = 300           # spectral/analysis rate (same as the pipeline)
ENT_DS = 75        # downsample the region-mean to this before entropy (speed + de-oversampling)
POST = E.WORKLOAD_POSTERIOR_ALPHA_CHANNELS
FRONT = E.WORKLOAD_FRONTAL_THETA_CHANNELS
RS = 42
NSPL = 4
TASKS = ["color", "nback", "rotation", "switch"]

NEW_COLS = ["sampen_post", "fd_post", "hilb_alpha_mean_post", "hilb_alpha_slope_post",
            "sampen_front", "fd_front"]
COMBO = ["sampen_post", "fd_post", "hilb_alpha_slope_post", "sampen_front", "fd_front"]  # Sveta-family, drop the ~alpha mean
REF = {"alpha_post (yours)": "workload_posterior_alpha_power",
       "theta_front (yours)": "workload_frontal_theta_power"}


# ---------- complexity ----------
def sampen(x, m=2, r=None):
    x = np.asarray(x, float)
    n = len(x)
    if r is None:
        r = 0.2 * np.std(x)
    if r <= 0 or n < m + 2:
        return np.nan

    def count(mm):
        templ = np.array([x[i:i + mm] for i in range(n - mm + 1)])
        d = pdist(templ, metric="chebyshev")
        return int(np.sum(d <= r))
    b = count(m)
    a = count(m + 1)
    if b == 0 or a == 0:
        return np.nan
    return float(-np.log(a / b))


def higuchi_fd(x, kmax=10):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 * kmax:
        return np.nan
    lk = []
    for k in range(1, kmax + 1):
        lm = []
        for mstart in range(k):
            idx = np.arange(mstart, n, k)
            if len(idx) < 2:
                continue
            length = np.sum(np.abs(np.diff(x[idx]))) * (n - 1) / ((len(idx) - 1) * k)
            lm.append(length)
        if lm:
            lk.append(np.mean(lm))
    lk = np.array(lk)
    if len(lk) < 2 or np.any(lk <= 0):
        return np.nan
    kk = np.arange(1, len(lk) + 1)
    slope = np.polyfit(np.log(1.0 / kk), np.log(lk), 1)[0]
    return float(slope)


def hilbert_alpha(sig, fs):
    """mean dB power and within-window dB/s slope of the 8-13 Hz Hilbert envelope."""
    sig = np.asarray(sig, float) - np.mean(sig)
    wn = np.array([8.0, 13.0]) / (fs / 2.0)
    b, a = butter(4, wn, btype="bandpass")
    xf = filtfilt(b, a, sig)
    pw = np.abs(hilbert(xf)) ** 2
    pdb = 10 * np.log10(pw + 1e-20)
    t = np.arange(len(pdb)) / fs
    t = t - t.mean()
    slope = float((t @ pdb) / (t @ t)) if (t @ t) > 0 else np.nan
    return float(np.mean(pdb)), slope


def region_signal(data, chs, names):
    idx = [chs.index(c) for c in E._match_channels_case_insensitive(chs, names)]
    if not idx:
        return None
    return data[idx].mean(0)


def ds_to(sig, fs, target):
    step = max(1, int(round(fs / target)))
    return sig[::step]


# ---------- extraction ----------
def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    label = E.make_file_label(subject, session, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    chs = raw.ch_names
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    data = raw.get_data() * 1e6

    rows = []
    for _, r in tdf.iterrows():
        rec = {c: np.nan for c in NEW_COLS}
        if r["valid_window"]:
            s, e = int(r["window_start_sample"]), int(r["window_end_sample"])
            postm = region_signal(data[:, s:e], chs, POST)
            frontm = region_signal(data[:, s:e], chs, FRONT)
            if postm is not None and len(postm) > 32:
                rec["sampen_post"] = sampen(ds_to(postm, fs, ENT_DS))
                rec["fd_post"] = higuchi_fd(postm)
                m, sl = hilbert_alpha(postm, fs)
                rec["hilb_alpha_mean_post"], rec["hilb_alpha_slope_post"] = m, sl
            if frontm is not None and len(frontm) > 32:
                rec["sampen_front"] = sampen(ds_to(frontm, fs, ENT_DS))
                rec["fd_front"] = higuchi_fd(frontm)
        rows.append(rec)

    feat = pd.DataFrame(rows, columns=NEW_COLS)
    meta = pd.DataFrame({"subject": tdf["subject"].to_numpy(), "session": tdf["session"].to_numpy(),
                         "task": tdf["task"].to_numpy(), "label": label,
                         "block": tdf["block"].to_numpy(), "y": tdf["y"].to_numpy()})
    out = pd.concat([meta, feat], axis=1)

    # attach the user's real reference features, aligned by row
    ecsv = EEG_DIR / f"{label}_eeg.csv"
    if ecsv.exists():
        ed = pd.read_csv(ecsv)
        n = min(len(out), len(ed))
        out = out.iloc[:n].reset_index(drop=True)
        for name, col in REF.items():
            out[col] = ed[col].to_numpy(float)[:n]
    return out


# ---------- leak-free detrend (section 54) ----------
def fit_slopes(X, block):
    bc = block.astype(float) - block.mean()
    sl = np.zeros(X.shape[1])
    if (bc ** 2).sum() > 0:
        for j in range(X.shape[1]):
            col = X[:, j]
            mm = np.isfinite(col)
            if mm.sum() > 2 and (bc[mm] ** 2).sum() > 0:
                sl[j] = (bc[mm] * (col[mm] - col[mm].mean())).sum() / (bc[mm] ** 2).sum()
    return sl, block.mean()


def apply_slopes(X, block, sl, bm):
    return X - sl[None, :] * (block.astype(float) - bm)[:, None]


def prep(Xtr, Xte):
    Xtr, Xte = Xtr.astype(float).copy(), Xte.astype(float).copy()
    means = np.nanmean(Xtr, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    for j in range(Xtr.shape[1]):
        Xtr[~np.isfinite(Xtr[:, j]), j] = means[j]
        Xte[~np.isfinite(Xte[:, j]), j] = means[j]
    keep = np.nanstd(Xtr, axis=0) >= 1e-8
    if not keep.any():
        return None, None
    sc = StandardScaler().fit(Xtr[:, keep])
    return sc.transform(Xtr[:, keep]), sc.transform(Xte[:, keep])


def score(make, Xtr, ytr, Xte, yte):
    Xtrn, Xten = prep(Xtr, Xte)
    if Xtrn is None or len(np.unique(ytr)) < 2:
        return np.nan
    try:
        clf = make()
        clf.fit(Xtrn, ytr)
        return balanced_accuracy_score(yte, clf.predict(Xten))
    except Exception:
        return np.nan


def svc1():
    return SVC(kernel="linear", C=1.0, random_state=RS)


def l1():
    return LinearSVC(penalty="l1", dual=False, C=1.0, random_state=RS, max_iter=8000)


def within(recs, cols, make, detrend):
    accs = []
    for d in recs:
        X = d[cols].to_numpy(float)
        y = d["y"].to_numpy(int)
        b = d["block"].to_numpy(int)
        if len(np.unique(y)) < 2:
            continue
        ns = min(NSPL, np.unique(b[y == 0]).size, np.unique(b[y == 1]).size)
        if ns < 2:
            continue
        skf = StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=RS)
        fa = []
        for tr, te in skf.split(X, y, b):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            Xtr, Xte = X[tr], X[te]
            if detrend:
                sl, bm = fit_slopes(Xtr, b[tr])
                Xtr = apply_slopes(Xtr, b[tr], sl, bm)
                Xte = apply_slopes(Xte, b[te], sl, bm)
            a = score(make, Xtr, y[tr], Xte, y[te])
            if np.isfinite(a):
                fa.append(a)
        if fa:
            accs.append(np.mean(fa))
    return float(np.mean(accs)) if accs else np.nan


def main():
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if smoke:
        fifs = fifs[:2]
    print(f"{'SMOKE ' if smoke else ''}extracting complexity/Hilbert over {len(fifs)} recordings")

    recs = []
    for i, fif in enumerate(fifs, 1):
        try:
            recs.append(process(fif))
        except Exception as exc:
            print(f"  WARN {fif.name}: {exc}")
        if i % 12 == 0:
            print(f"  ... {i}/{len(fifs)}")
    allrows = pd.concat(recs, ignore_index=True)
    allrows.to_csv(HERE / "_svetatest_features.csv", index=False)
    print(f"saved _svetatest_features.csv ({len(allrows)} rows)")

    # sanity: is Hilbert-alpha-mean ~ the user's posterior alpha? (median within-recording Pearson r)
    rs = []
    for _, g in allrows.groupby("label"):
        a = g["hilb_alpha_mean_post"].to_numpy(float)
        c = g.get("workload_posterior_alpha_power")
        if c is None:
            continue
        c = c.to_numpy(float)
        mm = np.isfinite(a) & np.isfinite(c)
        if mm.sum() > 5 and np.std(a[mm]) > 0 and np.std(c[mm]) > 0:
            rs.append(np.corrcoef(a[mm], c[mm])[0, 1])
    med_r = float(np.median(rs)) if rs else np.nan
    print(f"median within-recording r(hilbert_alpha_mean, your_posterior_alpha) = {med_r:.3f}")

    if smoke:
        print("smoke ok; columns:", list(allrows.columns))
        return

    # per-recording frames
    per = [g.reset_index(drop=True) for _, g in allrows.groupby("label")]
    feats = [("alpha_post (yours)", ["workload_posterior_alpha_power"], svc1),
             ("theta_front (yours)", ["workload_frontal_theta_power"], svc1),
             ("sampen_post", ["sampen_post"], svc1),
             ("fd_post", ["fd_post"], svc1),
             ("hilb_alpha_mean_post", ["hilb_alpha_mean_post"], svc1),
             ("hilb_alpha_slope_post", ["hilb_alpha_slope_post"], svc1),
             ("sampen_front", ["sampen_front"], svc1),
             ("fd_front", ["fd_front"], svc1),
             ("COMBO Sveta-family (L1-SVM)", COMBO, l1)]

    results = {}
    for tname in TASKS + ["ALL"]:
        sub = per if tname == "ALL" else [g for g in per if g["task"].iloc[0] == tname]
        results[tname] = {}
        for fname, cols, make in feats:
            results[tname][fname] = {
                "raw": within(sub, cols, make, detrend=False),
                "detr": within(sub, cols, make, detrend=True)}
    results["_median_r_hilbertmean_vs_youralpha"] = med_r
    (HERE / "_svetatest_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # print
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) and np.isfinite(v) else "  -  "
    print("\n" + "=" * 92)
    print("WITHIN-SUBJECT block-CV balanced accuracy (leak-free per-fold detrend; chance 0.50)")
    print("=" * 92)
    header = f"{'feature':<30}" + "".join(f"{t:>11}" for t in TASKS + ["ALL"])
    print(header)
    print("-" * 92)
    for fname, _, _ in feats:
        line = f"{fname:<30}" + "".join(f"{fmt(results[t][fname]['detr']):>11}" for t in TASKS + ["ALL"])
        print(line)
    print("\n(RAW, no detrend — ALL-task column)")
    for fname, _, _ in feats:
        print(f"  {fname:<30} {fmt(results['ALL'][fname]['raw'])}")
    print(f"\nmedian within-rec r(hilbert_alpha_mean, your posterior alpha) = {med_r:.3f}")
    print("saved _svetatest_results.json")


if __name__ == "__main__":
    main()
