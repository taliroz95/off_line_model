"""per_subject_norm_test.py

Does PER-SUBJECT (per-recording) normalization fix cross-subject / cross-task
decoding? The current pipeline only POOLED-normalizes, which leaves each
subject's baseline offset intact. Here each recording's features are z-scored
using that recording's OWN mean/std (unsupervised, no labels) before pooling -
this is the cheap proxy for resting-baseline correction.

Compared with the pooled-only baselines: cross-subject ~0.50, cross-task ~0.52.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import within_subject_blockcv as W       # FEATURE_SET = "both"

TASK_ORDER = ["color", "nback", "rotation", "switch"]


def load_index():
    index = {}
    for p in sorted(W.EEG_DIR.glob("*a_eeg.csv")):
        label = p.name[:-len("_eeg.csv")]
        try:
            d = W.load_recording_by_label(label)
        except Exception:
            continue
        if d["session"] == "ses-a":
            index[(d["subject"], d["task"])] = d
    return index


def znorm(f):
    a = f.to_numpy(float)
    mu = np.nanmean(a, axis=0); sd = np.nanstd(a, axis=0)
    sd = np.where((sd == 0) | ~np.isfinite(sd), 1.0, sd)
    return pd.DataFrame((a - mu) / sd, columns=f.columns)


def frames_for(d, level):
    f = znorm(W.feature_frame(d))
    y = np.asarray(d["y"], int)
    if level == "trial":
        return f, y
    f = f.copy(); b = np.asarray(d["block"], int); f["__b"] = b
    bm = f.groupby("__b").mean(numeric_only=True)
    yb = pd.Series(y).groupby(b).first().loc[bm.index].to_numpy()
    return bm, yb


def cross_gen(train, test, level):
    tr = [frames_for(d, level) for d in train]
    te = frames_for(test, level)
    common = set(tr[0][0].columns)
    for f, _ in tr[1:]:
        common &= set(f.columns)
    common &= set(te[0].columns)
    common = [c for c in tr[0][0].columns if c in common]
    if not common:
        return None
    Xtr = np.vstack([f[common].to_numpy(float) for f, _ in tr])
    ytr = np.concatenate([y for _, y in tr])
    Xte = te[0][common].to_numpy(float); yte = te[1]
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None
    Xtrn, Xten = W._prepare(Xtr, Xte, common, W.LOWVAR_THRESHOLD)
    if Xtrn is None:
        return None
    out = {}
    for k, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
        clf = SVC(kernel=k, random_state=W.RANDOM_STATE, **kw); clf.fit(Xtrn, ytr)
        out[k] = balanced_accuracy_score(yte, clf.predict(Xten))
    return out


def loso(index, level):
    subs = sorted({s for s, t in index}, key=W.subject_number)
    L, R = [], []
    for task in TASK_ORDER:
        ss = [s for s in subs if (s, task) in index]
        for held in ss:
            r = cross_gen([index[(s, task)] for s in ss if s != held], index[(held, task)], level)
            if r:
                L.append(r["linear"]); R.append(r["rbf"])
    return np.mean(L), np.mean(R)


def loto(index, level):
    subs = sorted({s for s, t in index}, key=W.subject_number)
    L, R = [], []
    for s in subs:
        ts = [t for t in TASK_ORDER if (s, t) in index]
        for held in ts:
            r = cross_gen([index[(s, t)] for t in ts if t != held], index[(s, held)], level)
            if r:
                L.append(r["linear"]); R.append(r["rbf"])
    return np.mean(L), np.mean(R)


def main():
    print(f"{'='*64}\nPER-SUBJECT NORMALIZATION before cross-decoding (lin / rbf)\n{'='*64}")
    index = load_index()
    for level in ("trial", "block"):
        sl = loso(index, level); tl = loto(index, level)
        print(f"  {level:6} cross-subject {sl[0]:.3f}/{sl[1]:.3f}   cross-task {tl[0]:.3f}/{tl[1]:.3f}")
    print("\n  pooled-only baselines: cross-subject ~0.50, cross-task ~0.52")


if __name__ == "__main__":
    main()
