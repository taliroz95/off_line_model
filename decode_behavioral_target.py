"""decode_behavioral_target.py

Tests the second half of the theory: "maybe classify the BEHAVIOURAL result
instead of the design Easy/Hard label."

Target = WITHIN-BLOCK reaction-time median split (slow vs fast trials relative
to that block's own median, correct trials only). This isolates momentary load
fluctuations and is de-correlated from block/time, so it is a clean test of
whether the features track behaviour at all (and it is leak-safe: the label is
balanced within every block).

Compared against the design-label leak-free numbers:
    color 0.569 | nback 0.661 | rotation 0.430 | switch 0.457   (linear)

RT tasks only (n-back RT is too sparse). 7 subjects (ses-a).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

import within_subject_blockcv as W
from behavioral_learning_analysis import load_behavior, subjects_present, COND_MAP

RT_TASKS = ["colors", "rotation", "switch"]
DESIGN_LEAKFREE = {"colors": 0.569, "rotation": 0.430, "switch": 0.457}  # linear, block-CV
RANDOM_STATE = 2


def decode_within_block_rt(label, beh):
    d = W.load_recording_by_label(label)
    feat = W.feature_frame(d)
    X_all = feat.to_numpy(dtype=float)
    cols = list(feat.columns)
    block = np.asarray(d["block"], dtype=int)

    if len(beh) != X_all.shape[0]:
        return {"error": f"length mismatch beh={len(beh)} feat={X_all.shape[0]}"}
    rt = pd.to_numeric(beh["reaction_time"], errors="coerce").to_numpy()
    correct = beh["correct"].astype(bool).to_numpy()

    # within-block RT median split among correct trials with finite RT
    y = np.full(X_all.shape[0], -1, dtype=int)
    usable = correct & np.isfinite(rt)
    for b in np.unique(block):
        m = usable & (block == b)
        if m.sum() < 6:
            continue
        med = np.median(rt[m])
        idx = np.where(m)[0]
        y[idx[rt[idx] > med]] = 1   # slow = higher momentary load
        y[idx[rt[idx] <= med]] = 0
    keep = y >= 0
    X, y = X_all[keep], y[keep]
    if len(np.unique(y)) < 2 or y.size < 30:
        return {"error": "too few usable trials"}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lin, rbf = [], []
    for tr, te in skf.split(X, y):
        Xtr, Xte = W._prepare(X[tr], X[te], cols, W.LOWVAR_THRESHOLD)
        if Xtr is None or len(np.unique(y[tr])) < 2:
            continue
        for kernel, store in [("linear", lin), ("rbf", rbf)]:
            kw = {"C": 1.0} if kernel == "linear" else {"C": 1.0, "gamma": "scale"}
            clf = SVC(kernel=kernel, random_state=RANDOM_STATE, **kw)
            clf.fit(Xtr, y[tr])
            store.append(balanced_accuracy_score(y[te], clf.predict(Xte)))
    if not lin:
        return {"error": "no folds"}
    return {"error": "", "n": int(y.size),
            "lin": float(np.mean(lin)), "rbf": float(np.mean(rbf))}


def main():
    subs = subjects_present()
    print(f"{'='*72}\nDECODING A BEHAVIOURAL TARGET (within-block RT slow vs fast)\n{'='*72}")
    print(f"  {'task':<9} {'recording':<12} {'lin_bal':>8} {'rbf_bal':>8} {'n':>5}")
    per_task = {t: [] for t in RT_TASKS}
    for task in RT_TASKS:
        for s in subs:
            label = f"{task}_{int(s):02d}a"
            beh = load_behavior(s, task)
            if beh is None or beh.empty:
                continue
            res = decode_within_block_rt(label, beh)
            if res.get("error"):
                print(f"  {task:<9} {label:<12} SKIP ({res['error']})")
                continue
            per_task[task].append((res["lin"], res["rbf"]))
            print(f"  {task:<9} {label:<12} {res['lin']:>8.3f} {res['rbf']:>8.3f} {res['n']:>5}")

    print(f"\n{'='*72}\nSUMMARY: behavioural RT target  vs  design Easy/Hard label (both leak-safe)\n{'='*72}")
    print(f"  {'task':<9} {'RT lin':>7} {'RT rbf':>7}   {'DESIGN lin (block-CV)':>22}")
    for task in RT_TASKS:
        vals = np.array(per_task[task], dtype=float)
        if vals.size == 0:
            print(f"  {task:<9} {'(none)':>7}")
            continue
        ml, mr = np.nanmean(vals[:, 0]), np.nanmean(vals[:, 1])
        print(f"  {task:<9} {ml:>7.3f} {mr:>7.3f}   {DESIGN_LEAKFREE[task]:>22.3f}")
    print("\n  If RT-target accuracy is clearly higher than the design label, behaviour")
    print("  is the better target. If similar/near 0.5, the features do not track")
    print("  momentary behavioural load either.")


if __name__ == "__main__":
    main()
