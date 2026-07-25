"""leakage_style_generalization.py

User's idea: deliberately recreate the within-file "leakage" advantage for
cross-subject / cross-task generalization by restricting BOTH train and test to
the SAME early block positions (first K easy blocks + first K hard blocks).

  * Subject generalization (per task): train on first-K-easy + first-K-hard
    blocks of all-but-one subject; test on first-K-easy + first-K-hard of the
    held-out subject.
  * Task generalization (per subject): same, leaving one task out.

K = 1 (first easy = block 1, first hard = block 2) and K = 2.
Leak-free baselines for comparison: cross-subject ~0.50, cross-task ~0.52.

Uses the saved features + the same _prepare/SVM pipeline.
"""
import numpy as np
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import within_subject_blockcv as W

TASK_ORDER = ["color", "nback", "rotation", "switch"]


def load_index():
    """index[(subject, task)] -> recording dict, first session (ses-a) only."""
    labels = [p.name[:-len("_eeg.csv")] for p in sorted(W.EEG_DIR.glob("*a_eeg.csv"))]
    index = {}
    for label in labels:
        try:
            d = W.load_recording_by_label(label)
        except Exception:
            continue
        if d["session"] != "ses-a":
            continue
        index[(d["subject"], d["task"])] = d
    return index


def selected_mask(d, K):
    """Boolean mask for trials in the first K easy blocks + first K hard blocks."""
    block = np.asarray(d["block"], dtype=int)
    y = np.asarray(d["y"], dtype=int)
    blocks = sorted(np.unique(block))
    easy = [b for b in blocks if y[block == b][0] == 0]
    hard = [b for b in blocks if y[block == b][0] == 1]
    keep = set(easy[:K]) | set(hard[:K])
    return np.isin(block, list(keep))


def run_pair(train_list, test_d, K):
    frames = [W.feature_frame(d) for d in train_list]
    test_frame = W.feature_frame(test_d)
    common = set(frames[0].columns)
    for f in frames[1:]:
        common &= set(f.columns)
    common &= set(test_frame.columns)
    common = [c for c in frames[0].columns if c in common]
    if not common:
        return None

    X_tr = np.vstack([f[common].to_numpy(dtype=float)[selected_mask(d, K)]
                      for f, d in zip(frames, train_list)])
    y_tr = np.concatenate([np.asarray(d["y"], dtype=int)[selected_mask(d, K)] for d in train_list])
    mte = selected_mask(test_d, K)
    X_te = test_frame[common].to_numpy(dtype=float)[mte]
    y_te = np.asarray(test_d["y"], dtype=int)[mte]
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return None

    X_tr_n, X_te_n = W._prepare(X_tr, X_te, common, W.LOWVAR_THRESHOLD)
    if X_tr_n is None:
        return None
    out = {"n_tr": int(y_tr.size), "n_te": int(y_te.size)}
    for kernel, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
        clf = SVC(kernel=kernel, random_state=W.RANDOM_STATE, **kw)
        clf.fit(X_tr_n, y_tr)
        out[kernel] = float(balanced_accuracy_score(y_te, clf.predict(X_te_n)))
    return out


def subject_generalization(index, K):
    print(f"\n{'-'*64}\nSUBJECT generalization (leave-one-subject-out), K={K}\n{'-'*64}")
    per_task = {}
    all_lin, all_rbf = [], []
    for task in TASK_ORDER:
        subs = sorted([s for (s, t) in index if t == task], key=W.subject_number)
        lin, rbf = [], []
        for held in subs:
            train_list = [index[(s, task)] for s in subs if s != held]
            res = run_pair(train_list, index[(held, task)], K)
            if res is None:
                continue
            lin.append(res["linear"]); rbf.append(res["rbf"])
        if lin:
            per_task[task] = (np.mean(lin), np.mean(rbf), len(lin))
            all_lin += lin; all_rbf += rbf
            print(f"  {task:<9} lin={np.mean(lin):.3f}  rbf={np.mean(rbf):.3f}  (n={len(lin)})")
    if all_lin:
        print(f"  {'TOTAL':<9} lin={np.mean(all_lin):.3f}  rbf={np.mean(all_rbf):.3f}  (folds={len(all_lin)})")
    return (np.mean(all_lin), np.mean(all_rbf)) if all_lin else (np.nan, np.nan)


def task_generalization(index, K):
    print(f"\n{'-'*64}\nTASK generalization (leave-one-task-out), K={K}\n{'-'*64}")
    subjects = sorted({s for (s, t) in index}, key=W.subject_number)
    per_subj = {}
    all_lin, all_rbf = [], []
    for subj in subjects:
        tasks = [t for t in TASK_ORDER if (subj, t) in index]
        lin, rbf = [], []
        for held in tasks:
            train_list = [index[(subj, t)] for t in tasks if t != held]
            res = run_pair(train_list, index[(subj, held)], K)
            if res is None:
                continue
            lin.append(res["linear"]); rbf.append(res["rbf"])
        if lin:
            per_subj[subj] = (np.mean(lin), np.mean(rbf), len(lin))
            all_lin += lin; all_rbf += rbf
            print(f"  {subj:<9} lin={np.mean(lin):.3f}  rbf={np.mean(rbf):.3f}  (n={len(lin)})")
    if all_lin:
        print(f"  {'TOTAL':<9} lin={np.mean(all_lin):.3f}  rbf={np.mean(all_rbf):.3f}  (folds={len(all_lin)})")
    return (np.mean(all_lin), np.mean(all_rbf)) if all_lin else (np.nan, np.nan)


def main():
    print(f"{'='*64}\nLEAKAGE-STYLE (MATCHED EARLY-BLOCK) GENERALIZATION\n{'='*64}")
    index = load_index()
    subs = sorted({s for (s, t) in index}, key=W.subject_number)
    print(f"  {len(index)} ses-a recordings, {len(subs)} subjects: {subs}")

    summary = {}
    for K in (1, 2):
        summary[("subject", K)] = subject_generalization(index, K)
        summary[("task", K)] = task_generalization(index, K)

    print(f"\n{'='*64}\nSUMMARY (linear / rbf balanced accuracy)\n{'='*64}")
    print(f"  {'analysis':<22} {'K=1':>14} {'K=2':>14}   {'leak-free baseline':>18}")
    base = {"subject": 0.50, "task": 0.52}
    for kind in ("subject", "task"):
        s1, s2 = summary[(kind, 1)], summary[(kind, 2)]
        print(f"  {kind+' generalization':<22} {s1[0]:.3f}/{s1[1]:.3f}    "
              f"{s2[0]:.3f}/{s2[1]:.3f}       ~{base[kind]:.2f}")


if __name__ == "__main__":
    main()
