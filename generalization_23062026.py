"""generalization_23062026.py

COPY of generalization_rest_decoding_ecgclean.py (the originals are left untouched),
extended to evaluate ALL FOUR generalization regimes for cognitive-load decoding on
the resting-baseline-corrected real features:

  * Within-subject  : leak-free block-CV per recording (per task + total)
  * Cross-subject   : leave-one-subject-out (LOSO), within a task
  * Cross-task      : leave-one-task-out (LOTO), within a subject
  * Cross-session   : NEW - train on one session, test on the OTHER session of the
                      SAME subject & task (ses-a->ses-b and ses-b->ses-a), averaged.
                      This isolates day-to-day transfer (same person, same task).

WHAT IS NEW vs the previous version (generalization_rest_decoding_ecgclean.py):
  - adds `load_index_bysession()` and `cross_session()` and reports cross-session
    generalization (single-trial + block level, linear + RBF). Everything else is
    identical, including the data source:
      EEG    = features_eeg_rest              (dB vs rest)
      PHYSIO = features_physio_rest_ecgclean  (Kubios-ECG, section-27 windowed baseline)

Pooled linear/RBF SVM pipeline, no extra per-subject z-norm (features are already
expressed relative to each subject's own rest). Balanced accuracy; whole blocks held
out (leak-free).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import within_subject_blockcv as W
W.FEATURE_SET = "both"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"

TASK_ORDER = ["color", "nback", "rotation", "switch"]


def load_all():
    out = []
    for p in sorted(W.EEG_DIR.glob("*_eeg.csv")):
        try:
            out.append(W.load_recording_by_label(p.name[: -len("_eeg.csv")]))
        except Exception:
            pass
    return out


def load_index():
    """ses-a only, keyed by (subject, task) - used for LOSO / LOTO (as before)."""
    idx = {}
    for p in sorted(W.EEG_DIR.glob("*a_eeg.csv")):
        try:
            d = W.load_recording_by_label(p.name[: -len("_eeg.csv")])
        except Exception:
            continue
        if d["session"] == "ses-a":
            idx[(d["subject"], d["task"])] = d
    return idx


def load_index_bysession(recs=None):
    """All recordings keyed by (subject, task, session) - used for cross-session."""
    if recs is None:
        recs = load_all()
    return {(d["subject"], d["task"], d["session"]): d for d in recs}


def frames(d, level):
    f = W.feature_frame(d); y = np.asarray(d["y"], int)
    if level == "trial":
        return f, y
    f = f.copy(); b = np.asarray(d["block"], int); f["__b"] = b
    bm = f.groupby("__b").mean(numeric_only=True)
    yb = pd.Series(y).groupby(b).first().loc[bm.index].to_numpy()
    return bm, yb


def cross_gen(train, test, level):
    tr = [frames(d, level) for d in train]; te = frames(test, level)
    common = set(tr[0][0].columns)
    for f, _ in tr[1:]:
        common &= set(f.columns)
    common &= set(te[0].columns)
    common = [c for c in tr[0][0].columns if c in common]
    if not common:
        return None
    Xtr = np.vstack([f[common].to_numpy(float) for f, _ in tr]); ytr = np.concatenate([y for _, y in tr])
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


def loso(idx, level):
    subs = sorted({s for s, t in idx}, key=W.subject_number); L, R = [], []
    for task in TASK_ORDER:
        ss = [s for s in subs if (s, task) in idx]
        for held in ss:
            r = cross_gen([idx[(s, task)] for s in ss if s != held], idx[(held, task)], level)
            if r:
                L.append(r["linear"]); R.append(r["rbf"])
    return (np.mean(L), np.mean(R), len(L)) if L else (np.nan, np.nan, 0)


def loto(idx, level):
    subs = sorted({s for s, t in idx}, key=W.subject_number); L, R = [], []
    for s in subs:
        ts = [t for t in TASK_ORDER if (s, t) in idx]
        for held in ts:
            r = cross_gen([idx[(s, t)] for t in ts if t != held], idx[(s, held)], level)
            if r:
                L.append(r["linear"]); R.append(r["rbf"])
    return (np.mean(L), np.mean(R), len(L)) if L else (np.nan, np.nan, 0)


def cross_session(idx_bs, level):
    """NEW: within-subject cross-session. For each (subject, task) present in BOTH
    sessions, train on one session and test on the other (both directions), average."""
    pairs = {}
    for (subj, task, sess), d in idx_bs.items():
        pairs.setdefault((subj, task), {})[sess] = d
    L, R = [], []
    for (subj, task), bys in pairs.items():
        if "ses-a" in bys and "ses-b" in bys:
            for tr_s, te_s in [("ses-a", "ses-b"), ("ses-b", "ses-a")]:
                r = cross_gen([bys[tr_s]], bys[te_s], level)
                if r:
                    L.append(r["linear"]); R.append(r["rbf"])
    return (np.mean(L), np.mean(R), len(L)) if L else (np.nan, np.nan, 0)


def main():
    print(f"{'='*66}\nGENERALIZATION 23-06-2026  (real baseline-corrected features)\n{'='*66}")
    print(f"  EEG_DIR    = {W.EEG_DIR}")
    print(f"  PHYSIO_DIR = {W.PHYSIO_DIR}")
    recs = load_all()
    nsub = len({r['subject'] for r in recs}); nses = len({r['session'] for r in recs})
    print(f"  {len(recs)} recordings  ({nsub} subjects, {nses} sessions)\n")

    # within-subject block-CV
    bt = {}
    for d in recs:
        res = W.within_subject_block_cv(d)
        if not res.get("error"):
            bt.setdefault(d["task"], []).append(res["linear_balanced_accuracy"])
    print("  within-subject block-CV (linear):")
    allv = []
    for t in TASK_ORDER:
        v = bt.get(t, [])
        if v:
            allv += v
            print(f"    {t:<9} {np.mean(v):.3f}  (n={len(v)})")
    if allv:
        print(f"    {'TOTAL':<9} {np.mean(allv):.3f}")

    idx = load_index()
    idx_bs = load_index_bysession(recs)
    print("\n  cross-subject / cross-task / cross-session (linear/rbf, n folds):")
    for level in ("trial", "block"):
        s = loso(idx, level); t = loto(idx, level); c = cross_session(idx_bs, level)
        print(f"    {level:<6} LOSO {s[0]:.3f}/{s[1]:.3f} (f={s[2]})   "
              f"LOTO {t[0]:.3f}/{t[1]:.3f} (f={t[2]})   "
              f"x-session {c[0]:.3f}/{c[1]:.3f} (f={c[2]})")
    print("\n  reference: pooled-raw ~0.50 | per-subject z-norm 0.57(trial)/0.65(block)")


if __name__ == "__main__":
    main()
