"""time_on_task_eeg.py

Redirect probe: is there a CROSS-SUBJECT-CONSISTENT EEG signature of time-on-task
(early vs late in the session) during sustained cognitive load?

The block/state drift that ruins load decoding is large (22.6% of feature
variance). Here we test whether it is a SHARED neural signal: train on other
subjects to predict whether an EEG block came from the EARLY or LATE half of the
session, and test on a held-out subject. EEG features only.

Note: in the 8-block design each half has 2 easy + 2 hard blocks, so early/late
is NOT confounded with the load condition.
"""
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import within_subject_blockcv as W

TASK_ORDER = ["color", "nback", "rotation", "switch"]


def load_index():
    labels = [p.name[:-len("_eeg.csv")] for p in sorted(W.EEG_DIR.glob("*a_eeg.csv"))]
    index = {}
    for label in labels:
        try:
            d = W.load_recording_by_label(label)
        except Exception:
            continue
        if d["session"] == "ses-a":
            index[(d["subject"], d["task"])] = d
    return index


def block_means(d):
    """Return (block_mean_eeg_df, early/late labels, block ids)."""
    eeg = d["eeg_df"].copy()
    eeg["__b"] = np.asarray(d["block"], dtype=int)
    bm = eeg.groupby("__b").mean(numeric_only=True)
    blocks = bm.index.to_numpy()
    med = np.median(blocks)
    late = (blocks > med).astype(int)          # 0 = early half, 1 = late half
    return bm, late, blocks


def run_loso(index, task):
    recs = {s: index[(s, task)] for (s, t) in index if t == task}
    subs = sorted(recs, key=W.subject_number)
    bms = {s: block_means(recs[s]) for s in subs}
    lin, rbf = [], []
    for held in subs:
        others = [s for s in subs if s != held]
        common = set(bms[others[0]][0].columns)
        for s in others[1:] + [held]:
            common &= set(bms[s][0].columns)
        common = [c for c in bms[others[0]][0].columns if c in common]
        if not common:
            continue
        X_tr = np.vstack([bms[s][0][common].to_numpy(float) for s in others])
        y_tr = np.concatenate([bms[s][1] for s in others])
        X_te = bms[held][0][common].to_numpy(float)
        y_te = bms[held][1]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue
        Xtr, Xte = W._prepare(X_tr, X_te, common, W.LOWVAR_THRESHOLD)
        if Xtr is None:
            continue
        for kernel, store in [("linear", lin), ("rbf", rbf)]:
            kw = {"C": 1.0} if kernel == "linear" else {"C": 1.0, "gamma": "scale"}
            clf = SVC(kernel=kernel, random_state=W.RANDOM_STATE, **kw)
            clf.fit(Xtr, y_tr)
            store.append(balanced_accuracy_score(y_te, clf.predict(Xte)))
    return lin, rbf


def main():
    print(f"{'='*64}\nCROSS-SUBJECT TIME-ON-TASK EEG SIGNATURE (early vs late half)\n{'='*64}")
    index = load_index()
    all_lin, all_rbf = [], []
    print(f"  {'task':<9} {'lin':>6} {'rbf':>6}  folds")
    for task in TASK_ORDER:
        lin, rbf = run_loso(index, task)
        if lin:
            all_lin += lin; all_rbf += rbf
            print(f"  {task:<9} {np.mean(lin):>6.3f} {np.mean(rbf):>6.3f}  {len(lin)}")
    print(f"  {'-'*30}")
    print(f"  {'TOTAL':<9} {np.mean(all_lin):>6.3f} {np.mean(all_rbf):>6.3f}  {len(all_lin)}")
    print(f"\n  chance = 0.50. Well above -> a SHARED, cross-subject EEG time-on-task signature.")


if __name__ == "__main__":
    main()
