"""detrend_within_leakfree.py (standalone; does not modify any existing script)

Honest within-subject test: re-implements the block-CV loop but fits the detrend on
the TRAIN blocks of each fold only (then applies to the held-out blocks), so the
detrend cannot peek at the test blocks. Compares to the original (no-detrend) and to
the leaky 'detrend whole recording then CV' version.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import within_subject_blockcv as W
import generalization_23062026 as G
W.FEATURE_SET = "both"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"
ORDER = 1


def _detrend_fit_apply(Xtr, ttr, Xte, tte, order=ORDER):
    tmean = ttr.mean()
    Atr = np.vander(ttr - tmean, N=order + 1, increasing=True)
    Ate = np.vander(tte - tmean, N=order + 1, increasing=True)
    Xtr = Xtr.copy(); Xte = Xte.copy()
    for j in range(Xtr.shape[1]):
        f = Xtr[:, j]; ok = np.isfinite(f)
        if ok.sum() <= order + 1:
            continue
        beta, *_ = np.linalg.lstsq(Atr[ok], f[ok], rcond=None)   # FIT ON TRAIN ONLY
        Xtr[:, j] = Xtr[:, j] - (Atr @ beta - beta[0])
        Xte[:, j] = Xte[:, j] - (Ate @ beta - beta[0])           # apply train slope to test
    return Xtr, Xte


def within_cv(d, detrend=False):
    feat = W.feature_frame(d); cols = list(feat.columns)
    X = feat.to_numpy(float); y = np.asarray(d["y"], int); block = np.asarray(d["block"], int)
    t = block.astype(float)
    if len(np.unique(y)) < 2:
        return np.nan
    ne = np.unique(block[y == 0]).size; nh = np.unique(block[y == 1]).size
    n_splits = min(W.N_SPLITS, ne, nh)
    if n_splits < 2:
        return np.nan
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=W.RANDOM_STATE)
    accs = []
    for tr, te in skf.split(X, y, block):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        Xtr, Xte = X[tr], X[te]
        if detrend:
            Xtr, Xte = _detrend_fit_apply(Xtr, t[tr], Xte, t[te])
        Xtrn, Xten = W._prepare(Xtr, Xte, cols, W.LOWVAR_THRESHOLD)
        if Xtrn is None:
            continue
        clf = SVC(kernel="linear", C=1.0, random_state=W.RANDOM_STATE).fit(Xtrn, y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(Xten)))
    return float(np.mean(accs)) if accs else np.nan


def main():
    recs = G.load_all()
    orig = [within_cv(d, detrend=False) for d in recs]
    detr = [within_cv(d, detrend=True) for d in recs]
    orig = float(np.nanmean([v for v in orig if np.isfinite(v)]))
    detr = float(np.nanmean([v for v in detr if np.isfinite(v)]))
    print(f"{len(recs)} recordings, detrend order={ORDER}")
    print(f"WITHIN-SUBJECT block-CV (linear):")
    print(f"  original (no detrend)            : {orig:.3f}")
    print(f"  detrend fit on TRAIN blocks only : {detr:.3f}   ({detr-orig:+.3f})")
    print(f"  (for reference, the LEAKY 'detrend whole recording then CV' gave 0.756)")


if __name__ == "__main__":
    main()
