"""within_recording_baseline.py

SANITY-CHECK baseline: how well does Easy vs High load decode WITHIN a single
recording (no cross-generalization)?

For every recording, run stratified k-fold cross-validation on its own trials,
using the SAME preprocessing pipeline as the cross-generalization scripts
(drop train-NaN cols -> drop low-variance cols -> z-score fit on the train
fold -> Linear + RBF SVM). The fold's train is treated as "source" and the
fold's test as "target", exactly like cross_generalize.

Interpretation:
  * If within-recording balanced accuracy is clearly > 0.5, the features DO
    carry Easy/High information, and near-chance cross-session/task/subject
    results are a genuine generalization gap.
  * If within-recording is ALSO ~0.5, the problem is upstream (features or the
    Easy/Hard labels), not the cross-generalization scripts.

NOTE: trials are shuffled across blocks for the CV split, so neighbouring
trials from the same block can land in train and test. That can inflate the
score via temporal autocorrelation -- this is a permissive upper-bound sanity
check, not a clean generalization estimate.

Reads the saved features written by extract_eeg_features.py /
extract_physio_features.py. No runtime prompts: configure via RUN SETTINGS.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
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
FEATURE_SET = "both"      # 'both' | 'eeg' | 'physio'
N_SPLITS    = 5           # cross-validation folds per recording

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


def feature_frame(d):
    parts = []
    if _need_eeg():
        parts.append(d["eeg_df"])
    if _need_phys():
        parts.append(d["phys_df"])
    return pd.concat(parts, axis=1)


# =============================================================================
# PREPROCESS (identical to the cross-generalization scripts)
# =============================================================================
def _prepare(X_src, X_tgt, feature_names, lowvar_thresh):
    feature_names = list(feature_names)
    X_src = np.asarray(X_src, dtype=float)
    X_tgt = np.asarray(X_tgt, dtype=float)
    n_features = len(feature_names)

    nan_mask = np.any(~np.isfinite(X_src), axis=0)
    keep_nan = ~nan_mask
    X_s = X_src[:, keep_nan].copy()
    X_t = X_tgt[:, keep_nan].copy()
    if X_s.shape[1] == 0:
        return None, None

    lv = np.std(X_s, axis=0) < lowvar_thresh
    keep_lv = ~lv
    X_s = X_s[:, keep_lv]
    X_t = X_t[:, keep_lv]
    if X_s.shape[1] == 0:
        return None, None

    src_means = np.mean(X_s, axis=0)
    for j in range(X_t.shape[1]):
        bad = ~np.isfinite(X_t[:, j])
        if bad.any():
            X_t[bad, j] = src_means[j]

    scaler = StandardScaler()
    return scaler.fit_transform(X_s), scaler.transform(X_t)


def within_recording_cv(d):
    """Stratified k-fold CV inside one recording. Returns mean metrics over folds."""
    feat = feature_frame(d)
    cols = list(feat.columns)
    X = feat.to_numpy(dtype=float)
    y = np.asarray(d["y"], dtype=int)

    if len(np.unique(y)) < 2:
        return {"error": "only one class in recording", "n_trials": int(y.size)}
    min_class = int(min(np.bincount(y)))
    n_splits = max(2, min(N_SPLITS, min_class))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    per_fold = {m: [] for m in METRICS}
    for tr_idx, te_idx in skf.split(X, y):
        X_tr_n, X_te_n = _prepare(X[tr_idx], X[te_idx], cols, LOWVAR_THRESHOLD)
        if X_tr_n is None or len(np.unique(y[tr_idx])) < 2:
            continue
        for kernel, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
            clf = SVC(kernel=kernel, random_state=RANDOM_STATE, **kw)
            clf.fit(X_tr_n, y[tr_idx])
            pred = clf.predict(X_te_n)
            per_fold[f"{kernel}_accuracy"].append(float(accuracy_score(y[te_idx], pred)))
            per_fold[f"{kernel}_balanced_accuracy"].append(float(balanced_accuracy_score(y[te_idx], pred)))

    if not per_fold["linear_balanced_accuracy"]:
        return {"error": "no usable CV folds", "n_trials": int(y.size)}
    out = {"error": "", "n_trials": int(y.size), "n_splits": n_splits}
    for m in METRICS:
        out[m] = float(np.mean(per_fold[m]))
    return out


# =============================================================================
# MAIN
# =============================================================================
def main():
    print(f"\n{'='*70}\nWITHIN-RECORDING BASELINE  ({FEATURE_SET}, {N_SPLITS}-fold CV)\n{'='*70}")
    labels = discover_labels()
    print(f"  {len(labels)} recordings found")

    rows = []
    for label in labels:
        try:
            d = load_recording_by_label(label)
        except Exception as exc:
            print(f"  skip {label}: {exc}")
            continue
        res = within_recording_cv(d)
        rec = {"label": label, "subject": d["subject"], "session": d["session"],
               "task": d["task"], "error": res.get("error", ""),
               "n_trials": res.get("n_trials", 0)}
        for m in METRICS:
            rec[m] = res.get(m, np.nan)
        rows.append(rec)
        if rec["error"]:
            print(f"  {label:<14}: SKIP ({rec['error']})")
        else:
            print(f"  {label:<14}: lin_bal={rec['linear_balanced_accuracy']:.3f} "
                  f"rbf_bal={rec['rbf_balanced_accuracy']:.3f}  (n={rec['n_trials']})")

    out_dir = OUTPUT_ROOT / "within_recording_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_recording.csv", index=False)
    ok = df[df["error"] == ""]

    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    print(f"  recordings: {len(df)} total, {len(ok)} ok")
    if len(ok) == 0:
        print("  No successful recordings.")
        return

    per_task = ok.groupby("task")[METRICS].mean()
    per_task.to_csv(out_dir / "per_task.csv")
    print(f"\n  Per-task (mean over its recordings):")
    print(f"    {'task':<9}  lin_bal  rbf_bal  lin_acc  rbf_acc")
    for g, r in per_task.iterrows():
        print(f"    {str(g):<9}  {r['linear_balanced_accuracy']:.3f}    {r['rbf_balanced_accuracy']:.3f}"
              f"    {r['linear_accuracy']:.3f}    {r['rbf_accuracy']:.3f}")

    m = ok[METRICS].mean()
    s = ok[METRICS].std(ddof=1)
    print(f"\n  TOTAL (mean over all {len(ok)} recordings +/- std):")
    print(f"    Linear  balanced acc: {m['linear_balanced_accuracy']:.3f} +/- {s['linear_balanced_accuracy']:.3f}")
    print(f"    RBF     balanced acc: {m['rbf_balanced_accuracy']:.3f} +/- {s['rbf_balanced_accuracy']:.3f}")
    print(f"\n  Saved: {out_dir}")


if __name__ == "__main__":
    main()
