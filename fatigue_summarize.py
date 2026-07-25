"""fatigue_summarize.py

Consolidates every load-vs-fatigue result (posterior alpha, frontal-midline theta, fronto-central
low-beta) into one JSON for the section-61 appender, recomputing from the SAVED per-trial CSVs (no
FIF pass). Adds the new THETA-FOR-SWITCH-ONLY check (load gap raw/detrend + within-subject decoding).

Inputs (all already on disk):
  features_eeg_25062026/*_eeg.csv  -> alpha/theta/lowbeta power, block, y
  _svetatest_features.csv          -> sampen_post/fd_post/sampen_front/fd_front (row-aligned)
  _fatigue_subband_trials.csv      -> low_alpha_db / up_alpha_db (row-aligned)
  _fatigue_iaf_trials.csv          -> iaf_cog (row-aligned)
NON-DESTRUCTIVE -> _fatigue_all_results.json
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EEG_DIR = E.OUTPUT_ROOT / "features_eeg_25062026"
ALPHA, THETA, LOWBETA = ("workload_posterior_alpha_power", "workload_frontal_theta_power",
                         "workload_low_beta_power")
COMPLEX = ["sampen_post", "fd_post", "sampen_front", "fd_front"]
RS, NSPL = 42, 4


def build_master():
    sv = pd.read_csv(HERE / "_svetatest_features.csv")
    sb = pd.read_csv(HERE / "_fatigue_subband_trials.csv")
    ia = pd.read_csv(HERE / "_fatigue_iaf_trials.csv")
    sv_by = {l: g.reset_index(drop=True) for l, g in sv.groupby("label")}
    out = []
    for f in sorted(EEG_DIR.glob("*_eeg.csv")):
        lab = f.name[:-len("_eeg.csv")]
        ed = pd.read_csv(f, usecols=lambda c: c in
                         {"subject", "session", "task", "block", "y", ALPHA, THETA, LOWBETA})
        ed = ed.reset_index(drop=True); ed["label"] = lab
        n = len(ed)
        sd = sv_by.get(lab)
        if sd is not None:
            n = min(n, len(sd))
        # subband + iaf trials for this recording (same order)
        sbi = sb[(sb.subject == ed.subject.iloc[0]) & (sb.session == ed.session.iloc[0]) &
                 (sb.task == ed.task.iloc[0])].reset_index(drop=True)
        iai = ia[(ia.subject == ed.subject.iloc[0]) & (ia.session == ed.session.iloc[0]) &
                 (ia.task == ed.task.iloc[0])].reset_index(drop=True)
        n = min(n, len(sbi), len(iai))
        m = ed.iloc[:n].copy()
        if sd is not None:
            for c in COMPLEX:
                m[c] = sd[c].to_numpy()[:n]
        m["low_alpha_db"] = sbi["low_alpha_db"].to_numpy()[:n]
        m["up_alpha_db"] = sbi["up_alpha_db"].to_numpy()[:n]
        m["iaf_cog"] = iai["iaf_cog"].to_numpy()[:n]
        out.append(m)
    return pd.concat(out, ignore_index=True)


def gap_stats(diff):
    diff = diff.dropna()
    m = float(diff.mean()); sem = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    try:
        p = float(wilcoxon(diff)[1])
    except Exception:
        p = float("nan")
    return {"gap": round(m, 3), "sem": round(sem, 3), "p": round(p, 4),
            "n": int(len(diff)), "n_neg": int((diff < 0).sum()), "n_pos": int((diff > 0).sum())}


def raw_gap(df, col):
    g = df.dropna(subset=[col]).groupby(["subject", "y"])[col].mean().unstack("y")
    return gap_stats(g[1] - g[0])


def detrend_col(d, col):
    b = d["block"].to_numpy(float); y = d[col].to_numpy(float); m = np.isfinite(y)
    if m.sum() > 2 and np.var(b[m]) > 0:
        bc = b - b.mean()
        sl = (bc[m] * (y[m] - y[m].mean())).sum() / (bc[m] ** 2).sum()
        return y - sl * (b - b.mean())
    return y


def resid_gap(df, col, xcols):
    if not xcols:
        return raw_gap(df, col)
    frames = []
    for _, g in df.groupby("label"):
        d = g.dropna(subset=[col] + xcols)
        if len(d) < len(xcols) + 3 or d["y"].nunique() < 2:
            continue
        X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in xcols])
        beta, *_ = np.linalg.lstsq(X, d[col].to_numpy(float), rcond=None)
        r = d[["subject", "y"]].copy(); r["r"] = d[col].to_numpy(float) - X @ beta
        frames.append(r)
    allr = pd.concat(frames, ignore_index=True)
    g = allr.groupby(["subject", "y"])["r"].mean().unstack("y")
    return gap_stats(g[1] - g[0])


def block_profile(df, col):
    d = df.dropna(subset=[col])
    cond = d.groupby("block")["y"].agg(lambda s: int(round(s.mean()))).to_dict()
    blocks = sorted(cond)
    sb = d.groupby(["subject", "block"])[col].mean().reset_index()
    prof = {}
    for b in blocks:
        v = sb.loc[sb.block == b, col]
        prof[b] = {"cond": cond[b], "mean": round(float(v.mean()), 3),
                   "sem": round(float(v.std(ddof=1) / np.sqrt(v.notna().sum())), 3)}
    def sl(bs):
        return round(float(np.polyfit(bs, [prof[b]["mean"] for b in bs], 1)[0]), 3)
    easy = [b for b in blocks if cond[b] == 0]; high = [b for b in blocks if cond[b] == 1]
    return {"profile": prof, "overall_slope": sl(blocks), "easy_slope": sl(easy),
            "high_slope": sl(high)}


def within_single(df, col, task=None, detrend=True):
    sub = df if task is None else df[df.task == task]
    accs = []
    for _, d in sub.groupby("label"):
        d = d.dropna(subset=[col])
        X = d[col].to_numpy(float).reshape(-1, 1); y = d["y"].to_numpy(int); b = d["block"].to_numpy(int)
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
            Xtr, Xte = X[tr].copy(), X[te].copy()
            if detrend:
                btr = b[tr].astype(float); bc = btr - btr.mean()
                if (bc ** 2).sum() > 0:
                    slp = (bc * (Xtr[:, 0] - Xtr[:, 0].mean())).sum() / (bc ** 2).sum()
                    Xtr[:, 0] -= slp * (btr - btr.mean())
                    Xte[:, 0] -= slp * (b[te].astype(float) - btr.mean())
            sc = StandardScaler().fit(Xtr)
            clf = SVC(kernel="linear", C=1.0, random_state=RS).fit(sc.transform(Xtr), y[tr])
            fa.append(balanced_accuracy_score(y[te], clf.predict(sc.transform(Xte))))
        if fa:
            accs.append(np.mean(fa))
    return round(float(np.mean(accs)), 3) if accs else None


def iaf_summary(df):
    d = df.dropna(subset=["iaf_cog"])
    cond = d.groupby("block")["y"].agg(lambda s: int(round(s.mean()))).to_dict()
    blocks = sorted(cond)
    sb = d.groupby(["subject", "block"])["iaf_cog"].mean().reset_index()
    prof = {b: {"cond": cond[b], "mean": round(float(sb.loc[sb.block == b, "iaf_cog"].mean()), 3),
                "sem": round(float(sb.loc[sb.block == b, "iaf_cog"].std(ddof=1) /
                                   np.sqrt(sb.loc[sb.block == b, "iaf_cog"].notna().sum())), 3)}
            for b in blocks}
    slope = round(float(np.polyfit(blocks, [prof[b]["mean"] for b in blocks], 1)[0]), 4)
    return {"profile": prof, "slope": slope,
            "easy": round(float(d.loc[d.y == 0, "iaf_cog"].mean()), 3),
            "high": round(float(d.loc[d.y == 1, "iaf_cog"].mean()), 3)}


def main():
    df = build_master()
    print(f"master rows={len(df)} recordings={df['label'].nunique()} subjects={df['subject'].nunique()}")
    R = {}
    R["alpha_drift"] = block_profile(df, ALPHA)
    R["theta_drift"] = block_profile(df, THETA)
    R["lowbeta_drift"] = block_profile(df, LOWBETA)
    R["iaf"] = iaf_summary(df)
    R["subband"] = {
        "lower": {**raw_gap(df, "low_alpha_db"), "drift": block_profile(df, "low_alpha_db")["overall_slope"]},
        "upper": {**raw_gap(df, "up_alpha_db"), "drift": block_profile(df, "up_alpha_db")["overall_slope"]}}
    R["residual"] = {}
    for nm, col in [("alpha", ALPHA), ("theta", THETA), ("lowbeta", LOWBETA)]:
        R["residual"][nm] = {
            "raw": resid_gap(df, col, []),
            "detrend": resid_gap(df, col, ["block"]),
            "time_complexity": resid_gap(df, col, ["block"] + COMPLEX)}
    # theta for switch only
    sw = df[df.task == "switch"]
    R["theta_switch"] = {
        "gap_raw": raw_gap(sw, THETA),
        "gap_detrend": resid_gap(sw, THETA, ["block"]),
        "drift_slope": block_profile(sw, THETA)["overall_slope"],
        "acc_raw": within_single(df, THETA, task="switch", detrend=False),
        "acc_detrend": within_single(df, THETA, task="switch", detrend=True),
        "acc_alltasks_detrend": within_single(df, THETA, task=None, detrend=True)}
    (HERE / "_fatigue_all_results.json").write_text(json.dumps(R, indent=2), encoding="utf-8")

    # quick console verification
    print("\nalpha gap:", R["residual"]["alpha"]["detrend"])
    print("theta gap:", R["residual"]["theta"]["detrend"])
    print("lowbeta gap:", R["residual"]["lowbeta"]["detrend"])
    print("subband lower/upper:", R["subband"]["lower"]["gap"], R["subband"]["upper"]["gap"])
    print("iaf slope:", R["iaf"]["slope"])
    print("THETA-SWITCH:", R["theta_switch"])
    print("saved _fatigue_all_results.json")


if __name__ == "__main__":
    main()
