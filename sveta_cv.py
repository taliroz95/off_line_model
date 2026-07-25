"""sveta_cv.py

Faithful replica of Sveta's evaluation: within-recording BLOCK-PAIR holdout CV with a nested
LASSO feature selection (cap 60 by |beta|, prescreen ~500 by Welch-t + corr) and a C-tuned linear
SVM (grid C=[0.01,0.1,1,10], inner 5-fold), balanced accuracy. Mirrors colors_train_a.m +
feature_select.m + nested_select_models.m + fit_pipeline_final.m.

Numerically close, not bit-identical (sklearn LassoCV/SVC vs MATLAB lasso/fitcsvm). NON-DESTRUCTIVE.
"""
import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
import warnings
warnings.filterwarnings("ignore")

GRID_C = [0.01, 0.1, 1.0, 10.0]
CAP = 60
RS = 2


def _feature_select(X, y):
    """returns indices (into X columns) selected by her LASSO pipeline."""
    p = X.shape[1]
    idx_full = np.arange(p)
    # drop NaN columns
    nan_col = np.any(~np.isfinite(X), axis=0)
    keep = ~nan_col
    X = X[:, keep]; idx_full = idx_full[keep]
    # drop low-variance
    lowvar = np.std(X, axis=0, ddof=1) < 0.01
    X = X[:, ~lowvar]; idx_full = idx_full[~lowvar]
    if X.shape[1] == 0:
        return np.array([], int)
    n, p = X.shape
    # prescreen to ~500 by zscore(|welch t|)+zscore(|corr|)
    Kpre = min(p, max(500, min(600, 5 * n)))
    if p > Kpre:
        yb = y.astype(bool)
        X0, X1 = X[~yb], X[yb]
        with np.errstate(all="ignore"):
            t = (X1.mean(0) - X0.mean(0)) / np.sqrt(X1.var(0, ddof=1) / len(X1) +
                                                    X0.var(0, ddof=1) / len(X0) + 1e-20)
            ymean = y.mean(); ystd = y.std() + 1e-20
            r = ((X - X.mean(0)) * (y - ymean)[:, None]).mean(0) / (np.std(X, 0) * ystd + 1e-20)
        def z(a):
            a = np.abs(a); a[~np.isfinite(a)] = 0
            return (a - a.mean()) / (a.std() + 1e-20)
        score = z(t) + z(r)
        order = np.argsort(-score)[:Kpre]
        X = X[:, order]; idx_full = idx_full[order]
    # LASSO with 5-fold CV, min-MSE
    try:
        Xs = StandardScaler().fit_transform(X)
        las = LassoCV(cv=5, random_state=RS, n_alphas=50, max_iter=3000).fit(Xs, y.astype(float))
        b = las.coef_
        sel = np.flatnonzero(b != 0)
        if len(sel) == 0:                                   # fallback: top-|corr|
            rr = np.abs(np.corrcoef(np.c_[X, y].T)[-1, :-1])
            sel = np.argsort(-rr)[:CAP]
        elif len(sel) > CAP:
            sel = sel[np.argsort(-np.abs(b[sel]))[:CAP]]
    except Exception:
        return idx_full
    return idx_full[sel]


def _inner_bestC(Xtr, ytr):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    best_c, best_s = 1.0, -np.inf
    for C in GRID_C:
        scores = []
        for tr, va in skf.split(Xtr, ytr):
            if len(np.unique(ytr[tr])) < 2:
                continue
            idx = _feature_select(Xtr[tr], ytr[tr])
            if len(idx) == 0:
                continue
            sc = StandardScaler().fit(Xtr[tr][:, idx])
            clf = SVC(kernel="linear", C=C, random_state=RS)
            clf.fit(sc.transform(Xtr[tr][:, idx]), ytr[tr])
            scores.append(balanced_accuracy_score(ytr[va], clf.predict(sc.transform(Xtr[va][:, idx]))))
        s = np.mean(scores) if scores else -np.inf
        if s > best_s:
            best_s, best_c = s, C
    return best_c


def block_pair_cv(X, y, block):
    """her outer loop: pair (easy_block_i, hard_block_i); returns mean balanced acc + per-fold list."""
    X = np.asarray(X, float); y = np.asarray(y, int); block = np.asarray(block, int)
    easy_b = np.sort(np.unique(block[y == 0]))
    hard_b = np.sort(np.unique(block[y == 1]))
    n_iter = min(len(easy_b), len(hard_b))
    if n_iter < 2:
        return np.nan, []
    accs = []
    for i in range(n_iter):
        test_blocks = {easy_b[i], hard_b[i]}
        te = np.isin(block, list(test_blocks))
        tr = ~te
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        # z-score fit on outer-train (all features)
        sc0 = StandardScaler().fit(X[tr])
        XtrN = sc0.transform(X[tr]); XteN = sc0.transform(X[te])
        XtrN = np.nan_to_num(XtrN); XteN = np.nan_to_num(XteN)
        C = _inner_bestC(XtrN, y[tr])
        idx = _feature_select(XtrN, y[tr])
        if len(idx) == 0:
            continue
        sc = StandardScaler().fit(XtrN[:, idx])
        clf = SVC(kernel="linear", C=C, random_state=RS)
        clf.fit(sc.transform(XtrN[:, idx]), y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(sc.transform(XteN[:, idx]))))
    return (float(np.mean(accs)) if accs else np.nan), accs
