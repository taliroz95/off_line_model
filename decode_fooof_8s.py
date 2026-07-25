"""decode_fooof_8s.py

8 s (trial-level) Easy/High decoding on the FOOOF-per-window features, all four generalization regimes,
with LEAK-FREE detrending. Two arms per regime:
  FULL  = L1-regularized linear SVM (LinearSVC penalty='l1') on all features (LASSO-style sparse SVM)
  SINGLE= the single best feature alone (linear SVM C=1), reported with its name
Compared on two feature sets:
  FOOOF = the 5 FOOOF-per-8s features (3 periodic regional + global aperiodic exponent & offset)
  RAW   = the 5 canonical raw workload features (frontal theta, posterior alpha, fronto-central low-beta,
          theta/alpha ratio, engagement index)  -- reference, to see whether FOOOF helps.

Leak-free detrend: within-subject block-CV fits each feature's slope-vs-block on the TRAINING blocks of
the fold only and applies it to train+test; the cross regimes detrend each recording by its OWN
block-position trend (label-free, per-recording) before pooling. Balanced accuracy, chance 0.50.
NON-DESTRUCTIVE. Imports within_subject_blockcv only for constants (does not modify it).
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import within_subject_blockcv as W

ROOT = W.OUTPUT_ROOT
FOOOF_DIR = ROOT / "features_fooof_25062026"
EEG_DIR = ROOT / "features_eeg_25062026"
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RS, NSPL = W.RANDOM_STATE, W.N_SPLITS
TASKS = ["color", "nback", "rotation", "switch"]

FOOOF_COLS = ["fooof_periodic_theta_frontal", "fooof_periodic_alpha_posterior",
              "fooof_periodic_lowbeta_fc", "fooof_aperiodic_exponent", "fooof_aperiodic_offset"]
RAW_COLS = ["workload_frontal_theta_power", "workload_posterior_alpha_power",
            "workload_low_beta_power", "workload_theta_alpha_ratio", "workload_engagement_index"]
SHORT = {"fooof_periodic_theta_frontal": "p-theta", "fooof_periodic_alpha_posterior": "p-alpha",
         "fooof_periodic_lowbeta_fc": "p-lowbeta", "fooof_aperiodic_exponent": "ap-exponent",
         "fooof_aperiodic_offset": "ap-offset", "workload_frontal_theta_power": "theta",
         "workload_posterior_alpha_power": "alpha", "workload_low_beta_power": "lowbeta",
         "workload_theta_alpha_ratio": "th/al", "workload_engagement_index": "engage"}


def load_all():
    recs = []
    for f in sorted(FOOOF_DIR.glob("*_fooof.csv")):
        lab = f.name[:-len("_fooof.csv")]
        e = EEG_DIR / f"{lab}_eeg.csv"
        if not e.exists():
            continue
        fd = pd.read_csv(f); ed = pd.read_csv(e)
        n = min(len(fd), len(ed))
        recs.append({
            "label": lab, "subject": str(fd["subject"].iloc[0]), "session": str(fd["session"].iloc[0]),
            "task": str(fd["task"].iloc[0]), "y": fd["y"].to_numpy(int)[:n],
            "block": fd["block"].to_numpy(int)[:n],
            "fooof": fd[FOOOF_COLS].to_numpy(float)[:n], "raw": ed[RAW_COLS].to_numpy(float)[:n]})
    return recs


# ---- leak-free detrend ----
def fit_slopes(X, block):
    bc = block.astype(float) - block.mean()
    sl = np.zeros(X.shape[1]); denom = (bc ** 2).sum()
    if denom > 0:
        for j in range(X.shape[1]):
            col = X[:, j]; m = np.isfinite(col)
            if m.sum() > 2 and (bc[m] ** 2).sum() > 0:
                sl[j] = (bc[m] * (col[m] - col[m].mean())).sum() / (bc[m] ** 2).sum()
    return sl, block.mean()


def apply_slopes(X, block, sl, bm):
    return X - sl[None, :] * (block.astype(float) - bm)[:, None]


def prep(Xtr, Xte):
    Xtr = Xtr.astype(float).copy(); Xte = Xte.astype(float).copy()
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


def l1svm():
    return LinearSVC(penalty="l1", dual=False, C=1.0, random_state=RS, max_iter=8000)


def svc1():
    return SVC(kernel="linear", C=1.0, random_state=RS)


def score(model, Xtr, ytr, Xte, yte):
    Xtrn, Xten = prep(Xtr, Xte)
    if Xtrn is None or len(np.unique(ytr)) < 2:
        return np.nan
    try:
        clf = model(); clf.fit(Xtrn, ytr)
        return balanced_accuracy_score(yte, clf.predict(Xten))
    except Exception:
        return np.nan


# ---- regimes ----
def within(recs, key, cols, model):
    accs = []
    for d in recs:
        X = d[key][:, cols]; y = d["y"]; b = d["block"]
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
            sl, bm = fit_slopes(X[tr], b[tr])
            a = score(model, apply_slopes(X[tr], b[tr], sl, bm), y[tr],
                      apply_slopes(X[te], b[te], sl, bm), y[te])
            if np.isfinite(a):
                fa.append(a)
        if fa:
            accs.append(np.mean(fa))
    return float(np.mean(accs)) if accs else np.nan


def detr(d, key, cols):
    X = d[key][:, cols]; sl, bm = fit_slopes(X, d["block"]); return apply_slopes(X, d["block"], sl, bm)


def cross(train, test, key, cols, model):
    Xtr = np.vstack([detr(d, key, cols) for d in train]); ytr = np.concatenate([d["y"] for d in train])
    return score(model, Xtr, ytr, detr(test, key, cols), test["y"])


def loso(idx, key, cols, model):
    subs = sorted({s for s, t in idx}, key=W.subject_number); acc = []
    for task in TASKS:
        ss = [s for s in subs if (s, task) in idx]
        for held in ss:
            a = cross([idx[(s, task)] for s in ss if s != held], idx[(held, task)], key, cols, model)
            if np.isfinite(a):
                acc.append(a)
    return float(np.mean(acc)) if acc else np.nan


def loto(idx, key, cols, model):
    subs = sorted({s for s, t in idx}, key=W.subject_number); acc = []
    for s in subs:
        ts = [t for t in TASKS if (s, t) in idx]
        for held in ts:
            a = cross([idx[(s, t)] for t in ts if t != held], idx[(s, held)], key, cols, model)
            if np.isfinite(a):
                acc.append(a)
    return float(np.mean(acc)) if acc else np.nan


def xsession(bs, key, cols, model):
    pairs = {}
    for (s, t, ses), d in bs.items():
        pairs.setdefault((s, t), {})[ses] = d
    acc = []
    for (s, t), by in pairs.items():
        if "ses-a" in by and "ses-b" in by:
            for a, b in (("ses-a", "ses-b"), ("ses-b", "ses-a")):
                v = cross([by[a]], by[b], key, cols, model)
                if np.isfinite(v):
                    acc.append(v)
    return float(np.mean(acc)) if acc else np.nan


def run_regime(name, fn, recs, idx, bs, key, cols_all, model_full):
    arg = recs if name == "within" else (bs if name == "xsession" else idx)
    full = fn(arg, key, list(range(len(cols_all))), model_full) if name == "within" else \
        fn(arg, key, list(range(len(cols_all))), model_full)
    singles = {}
    for j, c in enumerate(cols_all):
        singles[SHORT[c]] = fn(arg, key, [j], svc1)
    best = max(singles, key=lambda k: (singles[k] if np.isfinite(singles[k]) else -1))
    return full, best, singles[best], singles


def main():
    recs = load_all()
    print(f"loaded {len(recs)} recordings (FOOOF + raw)")
    idx = {(d["subject"], d["task"]): d for d in recs if d["session"] == "ses-a"}
    bs = {(d["subject"], d["task"], d["session"]): d for d in recs}
    regimes = [("within", within), ("loso", loso), ("loto", loto), ("xsession", xsession)]
    sets = [("FOOOF", "fooof", FOOOF_COLS), ("RAW", "raw", RAW_COLS)]

    results = {}
    print(f"\n{'='*100}")
    print(f"{'regime':<10}", end="")
    for sname, _, _ in sets:
        print(f"{sname+' full(L1)':>16}{sname+' best-single':>20}", end="")
    print()
    print("=" * 100)
    for rname, fn in regimes:
        print(f"{rname:<10}", end="")
        results[rname] = {}
        for sname, key, cols in sets:
            full, bestname, bestacc, singles = run_regime(rname, fn, recs, idx, bs, key, cols, l1svm)
            results[rname][sname] = {"full_L1": full, "best_single": bestname,
                                     "best_single_acc": bestacc, "singles": singles}
            print(f"{full:>16.3f}{f'{bestacc:.3f} ({bestname})':>20}", end="")
        print()
    print("=" * 100)
    # detail: single-feature accuracies
    for rname, _ in regimes:
        print(f"\n[{rname}] single-feature balanced acc:")
        for sname, _, _ in sets:
            s = results[rname][sname]["singles"]
            print(f"   {sname:<6} " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))
    (OUT / "_fooof_decode_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nsaved {OUT/'_fooof_decode_results.json'}")


if __name__ == "__main__":
    main()
