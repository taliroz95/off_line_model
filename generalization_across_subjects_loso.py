"""generalization_across_subjects_loso.py

Generalization dimension 3: ACROSS SUBJECTS, leave-one-subject-out (within task,
FIRST sessions only).

For every task (using ONLY the first session, ses-a):
    for each subject held out:
        train on the first session of that task for ALL OTHER subjects (pooled)
        test  on the first session of that task for the held-out subject
    repeat leaving out each subject in turn.

Reporting:
  * one fold per (task, left-out subject)   -> folds.csv
  * individual result per task              = mean over its folds -> per_task.csv
  * TOTAL over all tasks                     = mean over all folds (+/- std) -> total.csv

Reads the saved features written by extract_eeg_features.py /
extract_physio_features.py. No runtime prompts: configure via RUN SETTINGS.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# =============================================================================
# PATHS / CONSTANTS
# =============================================================================
OUTPUT_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR     = OUTPUT_ROOT / "features_eeg"
PHYSIO_DIR  = OUTPUT_ROOT / "features_physio"

# -----------------------------------------------------------------------------
# RUN SETTINGS
# -----------------------------------------------------------------------------
FEATURE_SET   = "both"      # 'both' | 'eeg' | 'physio'
FIRST_SESSION = "ses-a"     # ONLY the first session is used (train and test)

LOWVAR_THRESHOLD = 0.01
RANDOM_STATE     = 2
TASK_ORDER = ["color", "nback", "rotation", "switch"]
META_COLS  = ["subject", "session", "task", "label", "block", "condition", "y"]
METRICS    = ["linear_accuracy", "linear_balanced_accuracy",
              "rbf_accuracy", "rbf_balanced_accuracy"]


def subject_number(subject: str) -> int:
    m = re.search(r"sub-(\d+)", str(subject))
    if m is None:
        raise ValueError(f"Unexpected subject label: {subject}")
    return int(m.group(1))


# =============================================================================
# LOAD SAVED FEATURES
# =============================================================================
def _need_eeg():
    return FEATURE_SET in ("both", "eeg")


def _need_phys():
    return FEATURE_SET in ("both", "physio")


def load_recording_by_label(label):
    """Load one recording's features (EEG and/or physio per FEATURE_SET)."""
    eeg_df = phys_df = None
    meta = None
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
    return {
        "label":   label,
        "subject": str(meta["subject"].iloc[0]),
        "session": str(meta["session"].iloc[0]),
        "task":    str(meta["task"].iloc[0]),
        "eeg_df":  eeg_df,
        "phys_df": phys_df,
        "y":       meta["y"].to_numpy(dtype=int),
    }


def discover_labels():
    d, suf = (EEG_DIR, "_eeg.csv") if _need_eeg() else (PHYSIO_DIR, "_physio.csv")
    if not d.exists():
        return []
    return sorted(p.name[: -len(suf)] for p in d.glob("*" + suf))


def load_index():
    """dict[(subject, session, task)] -> recording."""
    index = {}
    for label in discover_labels():
        try:
            rec = load_recording_by_label(label)
        except Exception as exc:
            print(f"  skip {label}: {exc}")
            continue
        index[(rec["subject"], rec["session"], rec["task"])] = rec
    return index


def feature_frame(d):
    parts = []
    if _need_eeg():
        parts.append(d["eeg_df"])
    if _need_phys():
        parts.append(d["phys_df"])
    return pd.concat(parts, axis=1)


# =============================================================================
# CROSS-GENERALISATION (train on >=1 recording, test on 1)
# =============================================================================
def _prepare(X_src, X_tgt, feature_names, lowvar_thresh):
    """Drop source NaN cols, drop low-variance source cols, fill target NaN with
    source mean, z-score on source."""
    feature_names = list(feature_names)
    X_src = np.asarray(X_src, dtype=float)
    X_tgt = np.asarray(X_tgt, dtype=float)
    n_features = len(feature_names)

    nan_mask = np.any(~np.isfinite(X_src), axis=0)
    keep_nan = ~nan_mask
    X_s = X_src[:, keep_nan].copy()
    X_t = X_tgt[:, keep_nan].copy()
    names_after_nan = [feature_names[i] for i in range(n_features) if keep_nan[i]]
    if X_s.shape[1] == 0:
        return None, None, []

    lv = np.std(X_s, axis=0) < lowvar_thresh
    keep_lv = ~lv
    X_s = X_s[:, keep_lv]
    X_t = X_t[:, keep_lv]
    kept_names = [names_after_nan[i] for i in range(len(names_after_nan)) if keep_lv[i]]
    if X_s.shape[1] == 0:
        return None, None, []

    src_means = np.mean(X_s, axis=0)
    for j in range(X_t.shape[1]):
        bad = ~np.isfinite(X_t[:, j])
        if bad.any():
            X_t[bad, j] = src_means[j]

    scaler = StandardScaler()
    return scaler.fit_transform(X_s), scaler.transform(X_t), kept_names


def cross_generalize(train_list, test_data):
    """Train Linear + RBF SVM on the pooled trials of train_list, test on test_data."""
    train_feats = [feature_frame(d) for d in train_list]
    test_feat   = feature_frame(test_data)

    common = set(train_feats[0].columns)
    for tf in train_feats[1:]:
        common &= set(tf.columns)
    common &= set(test_feat.columns)
    common = [c for c in train_feats[0].columns if c in common]
    if not common:
        return {"error": "no common features"}

    X_tr = np.vstack([tf[common].to_numpy(dtype=float) for tf in train_feats])
    y_tr = np.concatenate([np.asarray(d["y"], dtype=int) for d in train_list])
    X_te = test_feat[common].to_numpy(dtype=float)
    y_te = np.asarray(test_data["y"], dtype=int)

    X_tr_n, X_te_n, kept = _prepare(X_tr, X_te, common, LOWVAR_THRESHOLD)
    if X_tr_n is None:
        return {"error": "no usable features after NaN/low-var drop",
                "n_train_trials": int(X_tr.shape[0]), "n_test_trials": int(y_te.size)}
    if len(np.unique(y_tr)) < 2:
        return {"error": "training set has only one class",
                "n_train_trials": int(X_tr.shape[0]), "n_test_trials": int(y_te.size)}

    out = {"n_features": int(X_tr_n.shape[1]),
           "n_train_trials": int(X_tr_n.shape[0]),
           "n_test_trials": int(y_te.size)}
    for kernel, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
        clf = SVC(kernel=kernel, random_state=RANDOM_STATE, **kw)
        clf.fit(X_tr_n, y_tr)
        pred = clf.predict(X_te_n)
        out[f"{kernel}_accuracy"]          = float(accuracy_score(y_te, pred))
        out[f"{kernel}_balanced_accuracy"] = float(balanced_accuracy_score(y_te, pred))
    return out


def fold_metrics(res):
    err = res.get("error", "")
    d = {"error": err,
         "n_features":     res.get("n_features", 0),
         "n_train_trials": res.get("n_train_trials", 0),
         "n_test_trials":  res.get("n_test_trials", 0)}
    for m in METRICS:
        d[m] = np.nan if err else res[m]
    return d


# =============================================================================
# REPORTING
# =============================================================================
def report(folds, group_field, analysis_name, out_dirname):
    out_dir = OUTPUT_ROOT / out_dirname
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(folds)
    df.to_csv(out_dir / "folds.csv", index=False)
    ok = df[df["error"] == ""]

    print(f"\n{'='*70}\n{analysis_name}\n{'='*70}")
    print(f"  feature set : {FEATURE_SET}")
    print(f"  folds       : {len(df)} total, {len(ok)} ok, {len(df) - len(ok)} skipped/failed")
    if len(ok) == 0:
        print("  No successful folds.")
        print(f"  Saved to: {out_dir}")
        return

    per = ok.groupby(group_field)[METRICS].mean()
    per.to_csv(out_dir / f"per_{group_field}.csv")
    print(f"\n  Per-{group_field} (mean over its folds):")
    print(f"    {group_field:<9}  lin_bal  rbf_bal  lin_acc  rbf_acc")
    for g, r in per.iterrows():
        print(f"    {str(g):<9}  {r['linear_balanced_accuracy']:.3f}    {r['rbf_balanced_accuracy']:.3f}"
              f"    {r['linear_accuracy']:.3f}    {r['rbf_accuracy']:.3f}")

    m = ok[METRICS].mean()
    s = ok[METRICS].std(ddof=1)
    pd.DataFrame({"metric": METRICS, "mean": [m[x] for x in METRICS], "std": [s[x] for x in METRICS]}) \
        .to_csv(out_dir / "total.csv", index=False)
    print(f"\n  TOTAL (mean over all {len(ok)} folds +/- std across folds):")
    print(f"    Linear  balanced acc: {m['linear_balanced_accuracy']:.3f} +/- {s['linear_balanced_accuracy']:.3f}"
          f"   (acc {m['linear_accuracy']:.3f})")
    print(f"    RBF     balanced acc: {m['rbf_balanced_accuracy']:.3f} +/- {s['rbf_balanced_accuracy']:.3f}"
          f"   (acc {m['rbf_accuracy']:.3f})")
    print(f"\n  Saved: {out_dir}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print(f"\n{'='*70}\nLOADING SAVED FEATURES  ({FEATURE_SET})\n{'='*70}")
    index = load_index()
    subjects = sorted({k[0] for k in index}, key=subject_number)
    print(f"  {len(index)} recordings loaded, {len(subjects)} subjects")

    folds = []
    for task in TASK_ORDER:
        subs_with = [s for s in subjects if (s, FIRST_SESSION, task) in index]
        for left_out in subs_with:
            train_list = [index[(s, FIRST_SESSION, task)] for s in subs_with if s != left_out]
            test = index[(left_out, FIRST_SESSION, task)]
            base = {"task": task, "left_out_subject": left_out,
                    "n_train_subjects": len(train_list)}
            if not train_list:
                base.update(fold_metrics({"error": "no other subjects available"}))
                folds.append(base)
                print(f"  {task:<8} leave-out {left_out}: SKIP (no other subjects)")
                continue
            fm = fold_metrics(cross_generalize(train_list, test))
            base.update(fm)
            folds.append(base)
            if fm["error"]:
                print(f"  {task:<8} leave-out {left_out}: SKIP ({fm['error']})")
            else:
                print(f"  {task:<8} leave-out {left_out}: lin_bal={fm['linear_balanced_accuracy']:.3f} "
                      f"rbf_bal={fm['rbf_balanced_accuracy']:.3f} "
                      f"(train={fm['n_train_trials']} from {len(train_list)} subj, "
                      f"test={fm['n_test_trials']}, feat={fm['n_features']})")

    report(folds, "task",
           "GENERALIZATION ACROSS SUBJECTS  (leave-one-subject-out per task, first session only)",
           "generalization_across_subjects_loso")


if __name__ == "__main__":
    main()
