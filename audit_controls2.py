"""audit_controls2.py

Settle whether the big detrended within-subject jump (EEG 0.527->0.755, physio-block 0.594->0.810)
is REAL signal unmasked by drift removal, or LEAKAGE from the global (whole-recording) detrend that
uses test-fold blocks to fit the trend.

Four conditions x {eeg, physio_8s, physio_block}, within-subject block-CV, linear, balanced acc,
mean over 96 recordings:
  G-real   : GLOBAL detrend (fit on all blocks), REAL labels        -> should match audit_controls #4
  G-perm   : GLOBAL detrend, PERMUTED labels (null)                 -> if >0.5, global detrend leaks
  LF-real  : LEAK-FREE detrend (slope fit on TRAIN blocks only), REAL labels
  LF-perm  : LEAK-FREE detrend, PERMUTED labels (null)              -> should be ~0.50

Decision: if LF-real stays high (~0.7-0.8) and LF-perm ~0.50, the gain is REAL (drift was masking the
signal). If LF-real collapses toward 0.5 (while G-real stayed high), the global detrend was leaking.
NON-DESTRUCTIVE.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import within_subject_blockcv as W

EEG_DIR = W.OUTPUT_ROOT / "features_eeg_25062026"
P8 = W.OUTPUT_ROOT / "features_physio_25062026"
PBLK = W.OUTPUT_ROOT / "features_physio_block_25062026"
META = W.META_COLS


def labels_all():
    return sorted(p.name[: -len("_eeg.csv")] for p in EEG_DIR.glob("*_eeg.csv"))


def load_csv(d, lab, suf):
    p = d / f"{lab}_{suf}.csv"
    return pd.read_csv(p) if p.exists() else None


def feat_only(df):
    return df.drop(columns=[c for c in META if c in df.columns])


def global_detrend(X, block):
    bc = block.astype(float) - block.mean()
    if (bc ** 2).sum() <= 0:
        return X
    Xd = X.copy()
    for f in range(X.shape[1]):
        col = X[:, f]; m = np.isfinite(col)
        if m.sum() > 2:
            slope = (bc[m] * (col[m] - col[m].mean())).sum() / (bc[m] ** 2).sum()
            Xd[m, f] = col[m] - slope * bc[m]
    return Xd


def fit_slopes(Xtr, btr):
    bc = btr.astype(float) - btr.mean()
    denom = (bc ** 2).sum()
    slopes = np.zeros(Xtr.shape[1])
    if denom <= 0:
        return slopes, btr.mean()
    for f in range(Xtr.shape[1]):
        col = Xtr[:, f]; m = np.isfinite(col)
        if m.sum() > 2:
            d2 = (bc[m] ** 2).sum()
            if d2 > 0:
                slopes[f] = (bc[m] * (col[m] - col[m].mean())).sum() / d2
    return slopes, btr.mean()


def apply_slopes(X, block, slopes, bmean):
    return X - slopes[None, :] * (block.astype(float) - bmean)[:, None]


def permute_y_by_block(y, block, rng):
    blocks = np.unique(block)
    lab = np.array([y[block == b][0] for b in blocks])
    rng.shuffle(lab)
    mp = {b: lab[i] for i, b in enumerate(blocks)}
    return np.array([mp[b] for b in block], int)


def block_cv(X, y, block, mode):
    """mode: 'global' (X already globally detrended) or 'leakfree' (detrend per fold on train)."""
    X = np.asarray(X, float); y = np.asarray(y, int); block = np.asarray(block, int)
    if len(np.unique(y)) < 2:
        return np.nan
    be = np.unique(block[y == 0]).size; bh = np.unique(block[y == 1]).size
    ns = min(W.N_SPLITS, be, bh)
    if ns < 2:
        return np.nan
    skf = StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=W.RANDOM_STATE)
    accs = []
    for tr, te in skf.split(X, y, block):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        Xtr_raw, Xte_raw = X[tr], X[te]
        if mode == "leakfree":
            slopes, bmean = fit_slopes(Xtr_raw, block[tr])
            Xtr_raw = apply_slopes(Xtr_raw, block[tr], slopes, bmean)
            Xte_raw = apply_slopes(Xte_raw, block[te], slopes, bmean)
        Xtr, Xte = W._prepare(Xtr_raw, Xte_raw, list(range(X.shape[1])), W.LOWVAR_THRESHOLD)
        if Xtr is None:
            continue
        clf = SVC(kernel="linear", C=1.0, random_state=W.RANDOM_STATE).fit(Xtr, y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(Xte)))
    return float(np.mean(accs)) if accs else np.nan


def main():
    labs = labels_all()
    store = {}
    for lab in labs:
        e = load_csv(EEG_DIR, lab, "eeg"); p8 = load_csv(P8, lab, "physio"); pb = load_csv(PBLK, lab, "physio")
        if e is None or p8 is None or pb is None:
            continue
        store[lab] = {"eeg": feat_only(e).to_numpy(float), "p8": feat_only(p8).to_numpy(float),
                      "pblk": feat_only(pb).to_numpy(float),
                      "y": e["y"].to_numpy(int), "block": e["block"].to_numpy(int)}
    sets = ["eeg", "p8", "pblk"]
    print(f"{'='*78}\nGLOBAL vs LEAK-FREE detrend, real vs permuted  ({len(store)} recs)\n{'='*78}")
    print(f"  {'condition':<22}" + "".join(f"{k:>10}" for k in sets))

    def mean_over(fn):
        vals = [fn(s) for s in store.values()]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals))

    # G-real
    gr = {k: mean_over(lambda s, k=k: block_cv(global_detrend(s[k], s["block"]), s["y"], s["block"], "global")) for k in sets}
    print(f"  {'G-real (global)':<22}" + "".join(f"{gr[k]:>10.3f}" for k in sets))
    # G-perm
    R = 10
    gp = {}
    for k in sets:
        vv = []
        for rep in range(R):
            rng = np.random.default_rng(200 + rep)
            vv.append(mean_over(lambda s, k=k, rng=rng: block_cv(global_detrend(s[k], s["block"]),
                                                                 permute_y_by_block(s["y"], s["block"], rng), s["block"], "global")))
        gp[k] = float(np.mean(vv))
    print(f"  {'G-perm (null)':<22}" + "".join(f"{gp[k]:>10.3f}" for k in sets))

    # LF-real
    lr = {k: mean_over(lambda s, k=k: block_cv(s[k], s["y"], s["block"], "leakfree")) for k in sets}
    print(f"  {'LF-real (leakfree)':<22}" + "".join(f"{lr[k]:>10.3f}" for k in sets))
    # LF-perm
    lp = {}
    for k in sets:
        vv = []
        for rep in range(R):
            rng = np.random.default_rng(300 + rep)
            vv.append(mean_over(lambda s, k=k, rng=rng: block_cv(s[k], permute_y_by_block(s["y"], s["block"], rng), s["block"], "leakfree")))
        lp[k] = float(np.mean(vv))
    print(f"  {'LF-perm (null)':<22}" + "".join(f"{lp[k]:>10.3f}" for k in sets))

    print(f"\n  gaps (real - own null):")
    print(f"  {'  global':<22}" + "".join(f"{gr[k]-gp[k]:>+10.3f}" for k in sets))
    print(f"  {'  leakfree':<22}" + "".join(f"{lr[k]-lp[k]:>+10.3f}" for k in sets))


if __name__ == "__main__":
    main()
