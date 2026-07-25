"""audit_controls.py

Decisive diagnostics for the "physio > EEG and everything near chance even within-subject" worry.

PART A - data integrity:
  * EEG / physio_8s / physio_block CSV shapes, all-NaN columns, near-zero-variance columns.
  * EEG-vs-physio (block, y, condition) alignment per recording (must be identical).
  * per-recording block/label counts.

PART B - control experiments (within-subject block-CV, linear SVM, balanced acc, mean over 96 recs,
  EXACT same CV as within_subject_blockcv.within_subject_block_cv):
  1. REAL labels         -> reproduce 0.527 / 0.558 / 0.594
  2. PERMUTED labels     -> shuffle block->label within each recording (null; expect ~0.50)
  3. BLOCK-POSITION only -> single feature = block index (the pure time/drift confound magnitude)
  4. DRIFT-DETRENDED      -> section-37 per-recording linear detrend vs block position, then REAL labels
The gap (real - permuted), the position-only score, and the detrended score together tell us how much
of the within-subject result is genuine load vs a within-session drift / temporal-adjacency confound.
NON-DESTRUCTIVE; reads existing feature CSVs only.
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


# ----- exact replica of within_subject_block_cv (linear only) with pluggable X, y -----
def block_cv(X, y, block, n_splits_cap=W.N_SPLITS):
    X = np.asarray(X, float); y = np.asarray(y, int); block = np.asarray(block, int)
    if len(np.unique(y)) < 2:
        return np.nan
    be = np.unique(block[y == 0]).size
    bh = np.unique(block[y == 1]).size
    ns = min(n_splits_cap, be, bh)
    if ns < 2:
        return np.nan
    skf = StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=W.RANDOM_STATE)
    accs = []
    for tr, te in skf.split(X, y, block):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        Xtr, Xte = W._prepare(X[tr], X[te], list(range(X.shape[1])), W.LOWVAR_THRESHOLD)
        if Xtr is None:
            continue
        clf = SVC(kernel="linear", C=1.0, random_state=W.RANDOM_STATE).fit(Xtr, y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(Xte)))
    return float(np.mean(accs)) if accs else np.nan


def detrend(X, block):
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


def permute_y_by_block(y, block, rng):
    """Shuffle the block->label assignment (keep per-class block counts); reassign per trial."""
    blocks = np.unique(block)
    lab = np.array([y[block == b][0] for b in blocks])
    rng.shuffle(lab)
    mp = {b: lab[i] for i, b in enumerate(blocks)}
    return np.array([mp[b] for b in block], int)


def main():
    labs = labels_all()
    print(f"{'='*84}\nPART A - DATA INTEGRITY  ({len(labs)} recordings)\n{'='*84}")
    align_bad = []
    eeg_nan_cols = []; phys_nan_cols = []
    blk_const_ok = True
    for lab in labs:
        e = load_csv(EEG_DIR, lab, "eeg"); p8 = load_csv(P8, lab, "physio"); pb = load_csv(PBLK, lab, "physio")
        if e is None or p8 is None or pb is None:
            print(f"  MISSING csv for {lab}"); continue
        # alignment: block,y,condition identical across EEG and the two physio sets
        for other, nm in [(p8, "p8"), (pb, "pblk")]:
            if len(other) != len(e) or not (other["block"].equals(e["block"]) and other["y"].equals(e["y"])):
                align_bad.append((lab, nm))
        # all-NaN feature columns
        ef = feat_only(e); pf = feat_only(p8)
        eeg_nan_cols.append(int(ef.isna().all().sum()))
        phys_nan_cols.append(int(pf.isna().all().sum()))
        # block-broadcast constant check on block set
        pbf = feat_only(pb)
        nun = pbf.groupby(pb["block"]).nunique(dropna=False).max().max()
        if nun is not None and nun > 1:
            blk_const_ok = False
    print(f"  EEG-vs-physio (block,y) alignment mismatches: {len(align_bad)}  {align_bad[:6]}")
    print(f"  all-NaN EEG feature columns  : mean {np.mean(eeg_nan_cols):.1f}/191  max {max(eeg_nan_cols)}")
    print(f"  all-NaN physio feature cols  : mean {np.mean(phys_nan_cols):.1f}/22   max {max(phys_nan_cols)}")
    print(f"  block-broadcast constant within block (block set): {'OK' if blk_const_ok else 'VIOLATED'}")

    # per-recording label/block counts (sample)
    e = load_csv(EEG_DIR, labs[0], "eeg")
    print(f"  sample {labs[0]}: n_trials={len(e)}, blocks={sorted(e['block'].unique())}, "
          f"y-counts={dict(pd.Series(e['y']).value_counts())}")

    print(f"\n{'='*84}\nPART B - CONTROL EXPERIMENTS  (within-subject block-CV, linear, balanced acc)\n{'='*84}")
    # preload feature matrices per recording for each set
    store = {}
    for lab in labs:
        e = load_csv(EEG_DIR, lab, "eeg"); p8 = load_csv(P8, lab, "physio"); pb = load_csv(PBLK, lab, "physio")
        if e is None or p8 is None or pb is None:
            continue
        y = e["y"].to_numpy(int); blk = e["block"].to_numpy(int)
        store[lab] = {
            "eeg": feat_only(e).to_numpy(float),
            "p8": feat_only(p8).to_numpy(float),
            "pblk": feat_only(pb).to_numpy(float),
            "y": y, "block": blk,
        }

    def mean_over(score_fn):
        vals = [score_fn(s) for s in store.values()]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)), len(vals)

    sets = ["eeg", "p8", "pblk"]
    print(f"\n  {'experiment':<26}" + "".join(f"{k:>10}" for k in sets))

    # 1. REAL
    row = {}
    for k in sets:
        row[k] = mean_over(lambda s, k=k: block_cv(s[k], s["y"], s["block"]))[0]
    print(f"  {'1. REAL labels':<26}" + "".join(f"{row[k]:>10.3f}" for k in sets))

    # 2. PERMUTED (R reps)
    R = 10
    permrow = {}
    for k in sets:
        accs = []
        for rep in range(R):
            rng = np.random.default_rng(100 + rep)
            v, _ = mean_over(lambda s, k=k, rng=rng: block_cv(s[k], permute_y_by_block(s["y"], s["block"], rng), s["block"]))
            accs.append(v)
        permrow[k] = float(np.mean(accs))
    print(f"  {f'2. PERMUTED (mean of {R})':<26}" + "".join(f"{permrow[k]:>10.3f}" for k in sets))
    print(f"  {'   gap (real - perm)':<26}" + "".join(f"{row[k]-permrow[k]:>+10.3f}" for k in sets))

    # 3. BLOCK-POSITION ONLY (single feature = block index), label-aware via real y
    posv, _ = mean_over(lambda s: block_cv(s["block"].astype(float)[:, None], s["y"], s["block"]))
    print(f"  {'3. BLOCK-POSITION only':<26}{posv:>10.3f}   (single time/drift feature, real labels)")

    # 4. DRIFT-DETRENDED (section-37), real labels
    detrow = {}
    for k in sets:
        detrow[k] = mean_over(lambda s, k=k: block_cv(detrend(s[k], s["block"]), s["y"], s["block"]))[0]
    print(f"  {'4. DETRENDED (sec-37)':<26}" + "".join(f"{detrow[k]:>10.3f}" for k in sets))
    print(f"  {'   change (detr - real)':<26}" + "".join(f"{detrow[k]-row[k]:>+10.3f}" for k in sets))


if __name__ == "__main__":
    main()
