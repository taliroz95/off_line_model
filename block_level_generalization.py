"""block_level_generalization.py

The robust load signals (GSR SCL up, EEG posterior alpha down) are SLOW and
consistent in direction across subjects, so they vanish at the noisy single-trial
level. This tests them at the natural granularity of sustained load: the BLOCK.

Each block -> one averaged feature vector (EEG + physio), labelled easy/hard.
  * cross-subject: leave-one-subject-out, per task
  * cross-task:    leave-one-task-out, per subject
Both leak-free (whole subjects / whole tasks held out). First session only.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import within_subject_blockcv as W       # FEATURE_SET defaults to "both"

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


def block_df(d):
    """Per-block mean feature vector (DataFrame) + easy/hard label per block."""
    feat = W.feature_frame(d).copy()
    block = np.asarray(d["block"], dtype=int)
    feat["__b"] = block
    bm = feat.groupby("__b").mean(numeric_only=True)
    yb = pd.Series(np.asarray(d["y"], dtype=int)).groupby(block).first().loc[bm.index].to_numpy()
    return bm, yb


def cross_gen(train_recs, test_rec):
    frames = [block_df(d) for d in train_recs]
    tb = block_df(test_rec)
    common = set(frames[0][0].columns)
    for f, _ in frames[1:]:
        common &= set(f.columns)
    common &= set(tb[0].columns)
    common = [c for c in frames[0][0].columns if c in common]
    if not common:
        return None
    Xtr = np.vstack([f[common].to_numpy(float) for f, _ in frames])
    ytr = np.concatenate([y for _, y in frames])
    Xte = tb[0][common].to_numpy(float); yte = tb[1]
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


def main():
    print(f"{'='*64}\nBLOCK-LEVEL LOAD DECODING (easy vs hard), EEG+physio\n{'='*64}")
    index = load_index()
    subs = sorted({s for (s, t) in index}, key=W.subject_number)

    print("\n  CROSS-SUBJECT (leave-one-subject-out), per task:")
    los_l, los_r = [], []
    for task in TASK_ORDER:
        ss = [s for s in subs if (s, task) in index]
        tl, tr = [], []
        for held in ss:
            res = cross_gen([index[(s, task)] for s in ss if s != held], index[(held, task)])
            if res:
                tl.append(res["linear"]); tr.append(res["rbf"])
        if tl:
            los_l += tl; los_r += tr
            print(f"    {task:<9} lin={np.mean(tl):.3f}  rbf={np.mean(tr):.3f}  (n={len(tl)})")
    print(f"    {'TOTAL':<9} lin={np.mean(los_l):.3f}  rbf={np.mean(los_r):.3f}")

    print("\n  CROSS-TASK (leave-one-task-out), per subject:")
    lot_l, lot_r = [], []
    for s in subs:
        ts = [t for t in TASK_ORDER if (s, t) in index]
        sl, sr = [], []
        for held in ts:
            res = cross_gen([index[(s, t)] for t in ts if t != held], index[(s, held)])
            if res:
                sl.append(res["linear"]); sr.append(res["rbf"])
        if sl:
            lot_l += sl; lot_r += sr
            print(f"    {s:<9} lin={np.mean(sl):.3f}  rbf={np.mean(sr):.3f}  (n={len(sl)})")
    print(f"    {'TOTAL':<9} lin={np.mean(lot_l):.3f}  rbf={np.mean(lot_r):.3f}")

    print("\n  chance = 0.50. Compare to single-trial: cross-subj ~0.50, cross-task ~0.52.")


if __name__ == "__main__":
    main()
