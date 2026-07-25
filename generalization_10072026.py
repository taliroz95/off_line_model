"""generalization_10072026.py

COPY of generalization_25062026.py (originals left untouched), pointed at the CORRECTED-channel
features (features_eeg_10072026 + features_physio_10072026), i.e. the features extracted from the
2026-07-10 preprocessing that keeps GSR1 + the cleaner ECG lead. Evaluates ALL FOUR regimes:

  * Within-subject  : leak-free block-CV per recording (per task + total)
  * Cross-subject   : leave-one-subject-out (LOSO), within a task
  * Cross-task      : leave-one-task-out (LOTO), within a subject
  * Cross-session   : train on one session, test on the OTHER session of the SAME
                      subject & task (ses-a->ses-b and ses-b->ses-a), averaged.

Data source (the only change vs generalization_25062026.py):
      EEG    = features_eeg_10072026      (MNE Welch, dB vs rest)
      PHYSIO = features_physio_10072026   (100% neurokit2, + ocular EOG features; from GSR1 + right ECG)

Pooled linear/RBF SVM pipeline, no extra per-subject z-norm (features are already
expressed relative to each subject's own rest). Balanced accuracy; whole blocks held
out (leak-free).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# =============================================================================
# INLINED leak-free block-CV engine (was within_subject_blockcv.py) so this main
# script is STANDALONE - it imports no other project script. Data source points
# at the corrected-channel feature folders.
# =============================================================================
OUTPUT_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR     = OUTPUT_ROOT / "features_eeg_10072026"
PHYSIO_DIR  = OUTPUT_ROOT / "features_physio_10072026"
FEATURE_SET = "both"          # 'both' | 'eeg' | 'physio'
N_SPLITS    = 4               # block-CV folds per recording (clamped to #blocks/class)
LOWVAR_THRESHOLD = 0.01
RANDOM_STATE     = 2
META_COLS = ["subject", "session", "task", "label", "block", "condition", "y"]
METRICS   = ["linear_accuracy", "linear_balanced_accuracy",
             "rbf_accuracy", "rbf_balanced_accuracy"]
TASK_ORDER = ["color", "nback", "rotation", "switch"]


def subject_number(subject: str) -> int:
    m = re.search(r"sub-(\d+)", str(subject))
    if m is None:
        raise ValueError(f"Unexpected subject label: {subject}")
    return int(m.group(1))


def _trials_per_block(subject, task):
    n = subject_number(subject); task = str(task).lower()
    if task in ("switch", "nback"):
        return 40
    if task == "rotation":
        return 12
    if task == "color":
        return 20 if n <= 3 else 16
    raise ValueError(f"Unsupported task: {task}")


def _need_eeg():
    return FEATURE_SET in ("both", "eeg")


def _need_phys():
    return FEATURE_SET in ("both", "physio")


def load_recording_by_label(label):
    eeg_df = phys_df = meta = None
    if _need_eeg():
        p = EEG_DIR / f"{label}_eeg.csv"
        if not p.exists():
            raise FileNotFoundError(f"missing {p.name}")
        full = pd.read_csv(p); meta = full
        eeg_df = full.drop(columns=[c for c in META_COLS if c in full.columns])
    if _need_phys():
        p = PHYSIO_DIR / f"{label}_physio.csv"
        if not p.exists():
            raise FileNotFoundError(f"missing {p.name}")
        full = pd.read_csv(p)
        if meta is None:
            meta = full
        phys_df = full.drop(columns=[c for c in META_COLS if c in full.columns])
        if eeg_df is not None and len(eeg_df) != len(phys_df):
            raise ValueError(f"{label}: EEG/physio trial-count mismatch")
    subject = str(meta["subject"].iloc[0]); task = str(meta["task"].iloc[0]); n = len(meta)
    if "block" in meta.columns:
        block = meta["block"].to_numpy(dtype=int); block_source = "column"
    else:
        block = np.arange(n) // _trials_per_block(subject, task) + 1; block_source = "reconstructed"
    return {"label": label, "subject": subject, "session": str(meta["session"].iloc[0]),
            "task": task, "eeg_df": eeg_df, "phys_df": phys_df,
            "y": meta["y"].to_numpy(dtype=int), "block": block, "block_source": block_source}


def feature_frame(d):
    parts = []
    if _need_eeg():
        parts.append(d["eeg_df"])
    if _need_phys():
        parts.append(d["phys_df"])
    return pd.concat(parts, axis=1)


def _prepare(X_src, X_tgt, feature_names, lowvar_thresh):
    X_src = np.asarray(X_src, dtype=float); X_tgt = np.asarray(X_tgt, dtype=float)
    keep_nan = ~np.any(~np.isfinite(X_src), axis=0)
    X_s = X_src[:, keep_nan].copy(); X_t = X_tgt[:, keep_nan].copy()
    if X_s.shape[1] == 0:
        return None, None
    keep_lv = ~(np.std(X_s, axis=0) < lowvar_thresh)
    X_s = X_s[:, keep_lv]; X_t = X_t[:, keep_lv]
    if X_s.shape[1] == 0:
        return None, None
    src_means = np.mean(X_s, axis=0)
    for j in range(X_t.shape[1]):
        bad = ~np.isfinite(X_t[:, j])
        if bad.any():
            X_t[bad, j] = src_means[j]
    scaler = StandardScaler()
    return scaler.fit_transform(X_s), scaler.transform(X_t)


def within_subject_block_cv(d):
    """Block-grouped stratified CV inside one recording (whole blocks held out)."""
    feat = feature_frame(d); cols = list(feat.columns)
    X = feat.to_numpy(dtype=float); y = np.asarray(d["y"], dtype=int)
    groups = np.asarray(d["block"], dtype=int)
    if len(np.unique(y)) < 2:
        return {"error": "only one class in recording", "n_trials": int(y.size)}
    blocks_easy = np.unique(groups[y == 0]).size; blocks_hard = np.unique(groups[y == 1]).size
    n_splits = min(N_SPLITS, blocks_easy, blocks_hard)
    if n_splits < 2:
        return {"error": f"too few blocks per class (easy={blocks_easy}, hard={blocks_hard})",
                "n_trials": int(y.size)}
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    per_fold = {m: [] for m in METRICS}
    for tr_idx, te_idx in skf.split(X, y, groups):
        if len(np.unique(y[te_idx])) < 2 or len(np.unique(y[tr_idx])) < 2:
            continue
        X_tr_n, X_te_n = _prepare(X[tr_idx], X[te_idx], cols, LOWVAR_THRESHOLD)
        if X_tr_n is None:
            continue
        for kernel, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
            clf = SVC(kernel=kernel, random_state=RANDOM_STATE, **kw); clf.fit(X_tr_n, y[tr_idx])
            pred = clf.predict(X_te_n)
            per_fold[f"{kernel}_accuracy"].append(float(accuracy_score(y[te_idx], pred)))
            per_fold[f"{kernel}_balanced_accuracy"].append(float(balanced_accuracy_score(y[te_idx], pred)))
    if not per_fold["linear_balanced_accuracy"]:
        return {"error": "no usable block-CV folds", "n_trials": int(y.size)}
    out = {"error": "", "n_trials": int(y.size), "n_splits": n_splits,
           "n_blocks": int(np.unique(groups).size)}
    for m in METRICS:
        out[m] = float(np.mean(per_fold[m]))
    return out


def load_all():
    out = []
    for p in sorted(EEG_DIR.glob("*_eeg.csv")):
        try:
            out.append(load_recording_by_label(p.name[: -len("_eeg.csv")]))
        except Exception:
            pass
    return out


def load_index():
    """ses-a only, keyed by (subject, task) - used for LOSO / LOTO (as before)."""
    idx = {}
    for p in sorted(EEG_DIR.glob("*a_eeg.csv")):
        try:
            d = load_recording_by_label(p.name[: -len("_eeg.csv")])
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
    f = feature_frame(d); y = np.asarray(d["y"], int)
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
    Xtrn, Xten = _prepare(Xtr, Xte, common, LOWVAR_THRESHOLD)
    if Xtrn is None:
        return None
    out = {}
    for k, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
        clf = SVC(kernel=k, random_state=RANDOM_STATE, **kw); clf.fit(Xtrn, ytr)
        out[k] = balanced_accuracy_score(yte, clf.predict(Xten))
    return out


def loso(idx, level):
    subs = sorted({s for s, t in idx}, key=subject_number); L, R = [], []
    for task in TASK_ORDER:
        ss = [s for s in subs if (s, task) in idx]
        for held in ss:
            r = cross_gen([idx[(s, task)] for s in ss if s != held], idx[(held, task)], level)
            if r:
                L.append(r["linear"]); R.append(r["rbf"])
    return (np.mean(L), np.mean(R), len(L)) if L else (np.nan, np.nan, 0)


def loto(idx, level):
    subs = sorted({s for s, t in idx}, key=subject_number); L, R = [], []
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
    print(f"{'='*66}\nGENERALIZATION 10-07-2026  (corrected-channel features: GSR1 + right ECG)\n{'='*66}")
    print(f"  EEG_DIR    = {EEG_DIR}")
    print(f"  PHYSIO_DIR = {PHYSIO_DIR}")
    recs = load_all()
    nsub = len({r['subject'] for r in recs}); nses = len({r['session'] for r in recs})
    print(f"  {len(recs)} recordings  ({nsub} subjects, {nses} sessions)\n")

    # within-subject block-CV
    bt = {}
    for d in recs:
        res = within_subject_block_cv(d)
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
