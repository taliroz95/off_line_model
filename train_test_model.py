"""train_test_model.py

Part 3 of 3 (split from analysis_generalization_minimal.py, no logic changes).

Loads the saved EEG + physiological features (produced by extract_eeg_features.py
and extract_physio_features.py) and runs the cross-generalisation SVM analysis:
train a Linear and an RBF SVM on ALL trials of one recording (source) and test
on ALL trials of another (target).

Each recording is identified by its <label> and needs both
    OUTPUT_ROOT / "features_eeg"    / "<label>_eeg.csv"
    OUTPUT_ROOT / "features_physio" / "<label>_physio.csv"

File selection (set at the top of the file, no runtime prompt needed):
  * RUN_BATCH = True  -> full N x N matrix over all recordings that have both an
    EEG and a physio feature file; saves per-pair CSV + matrices.
  * RUN_BATCH = False -> single pair, SOURCE_EEG_CSV -> TARGET_EEG_CSV (the
    matching physio CSV is found automatically by label).
  An interactive prompt is offered only as a fallback when a real terminal is
  attached, so the script never hangs/raises KeyboardInterrupt on input().
"""

import re
import sys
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

LOWVAR_THRESHOLD = 0.01
RANDOM_STATE     = 2

TASK_ORDER = ["color", "nback", "rotation", "switch"]
META_COLS  = ["subject", "session", "task", "label", "block", "condition", "y"]

# -----------------------------------------------------------------------------
# RUN SETTINGS  -- edit these instead of answering a prompt at runtime.
# This avoids the input() call hanging / being interrupted when the script is
# launched without a real interactive terminal (e.g. the PyCharm Run window).
# -----------------------------------------------------------------------------
RUN_BATCH = True       # True  -> full N x N matrix over all saved recordings
                       # False -> single pair (SOURCE_EEG_CSV -> TARGET_EEG_CSV below)
SOURCE_EEG_CSV = r""   # used only when RUN_BATCH = False: path to a "*_eeg.csv"
TARGET_EEG_CSV = r""   # used only when RUN_BATCH = False: path to a "*_eeg.csv"


def subject_number(subject: str) -> int:
    m = re.search(r"sub-(\d+)", str(subject))
    if m is None:
        raise ValueError(f"Unexpected subject label: {subject}")
    return int(m.group(1))


# =============================================================================
# LOAD SAVED FEATURES
# =============================================================================
def load_recording(eeg_csv):
    """Load one recording from its saved EEG feature CSV plus the matching
    physio feature CSV (paired by label)."""
    eeg_csv = Path(eeg_csv)
    if not eeg_csv.name.endswith("_eeg.csv"):
        raise ValueError(f"Expected a '*_eeg.csv' file, got: {eeg_csv.name}")
    label    = eeg_csv.name[: -len("_eeg.csv")]
    phys_csv = PHYSIO_DIR / f"{label}_physio.csv"
    if not phys_csv.exists():
        raise FileNotFoundError(f"Matching physio file not found: {phys_csv}")

    eeg_full  = pd.read_csv(eeg_csv)
    phys_full = pd.read_csv(phys_csv)
    if len(eeg_full) != len(phys_full):
        raise ValueError(f"{label}: EEG ({len(eeg_full)}) and physio ({len(phys_full)}) "
                         f"have different trial counts.")

    eeg_df  = eeg_full.drop(columns=[c for c in META_COLS if c in eeg_full.columns])
    phys_df = phys_full.drop(columns=[c for c in META_COLS if c in phys_full.columns])
    y       = eeg_full["y"].to_numpy(dtype=int)

    return {
        "label":   label,
        "subject": str(eeg_full["subject"].iloc[0]),
        "session": str(eeg_full["session"].iloc[0]),
        "task":    str(eeg_full["task"].iloc[0]),
        "eeg_df":  eeg_df,
        "phys_df": phys_df,
        "y":       y,
    }


# =============================================================================
# CROSS-GENERALISATION
# =============================================================================
def _prepare(X_src, X_tgt, feature_names, lowvar_thresh):
    """Drop source NaN cols, drop low-variance source cols, fill target NaN with
    source mean, z-score on source. Returns (X_src_norm, X_tgt_norm, kept_names,
    n_dropped_nonfinite, n_dropped_lowvar)."""
    feature_names = list(feature_names)
    X_src = np.asarray(X_src, dtype=float)
    X_tgt = np.asarray(X_tgt, dtype=float)
    n_features = len(feature_names)

    nan_mask = np.any(~np.isfinite(X_src), axis=0)
    n_dropped_nonfinite = int(nan_mask.sum())
    keep_nan = ~nan_mask
    X_s = X_src[:, keep_nan].copy()
    X_t = X_tgt[:, keep_nan].copy()
    names_after_nan = [feature_names[i] for i in range(n_features) if keep_nan[i]]
    if X_s.shape[1] == 0:
        return None, None, [], n_dropped_nonfinite, 0

    lv = np.std(X_s, axis=0) < lowvar_thresh
    n_dropped_lowvar = int(lv.sum())
    keep_lv = ~lv
    X_s = X_s[:, keep_lv]
    X_t = X_t[:, keep_lv]
    kept_names = [names_after_nan[i] for i in range(len(names_after_nan)) if keep_lv[i]]
    if X_s.shape[1] == 0:
        return None, None, [], n_dropped_nonfinite, n_dropped_lowvar

    src_means = np.mean(X_s, axis=0)
    for j in range(X_t.shape[1]):
        bad = ~np.isfinite(X_t[:, j])
        if bad.any():
            X_t[bad, j] = src_means[j]

    scaler = StandardScaler()
    X_s_norm = scaler.fit_transform(X_s)
    X_t_norm = scaler.transform(X_t)
    return X_s_norm, X_t_norm, kept_names, n_dropped_nonfinite, n_dropped_lowvar


def cross_generalize_pair(data_A, data_B):
    """Train Linear + RBF SVM on all of A, test on all of B."""
    X_A_df = pd.concat([data_A["eeg_df"], data_A["phys_df"]], axis=1)
    X_B_df = pd.concat([data_B["eeg_df"], data_B["phys_df"]], axis=1)
    common = [c for c in X_A_df.columns if c in X_B_df.columns]
    if not common:
        return {"error": "no common features between source and target"}

    X_A_raw = X_A_df[common].to_numpy(dtype=float)
    X_B_raw = X_B_df[common].to_numpy(dtype=float)
    y_A, y_B = data_A["y"], data_B["y"]

    X_A_norm, X_B_norm, kept_names, n_nonfinite, n_lowvar = _prepare(
        X_A_raw, X_B_raw, common, LOWVAR_THRESHOLD)

    if X_A_norm is None:
        return {"error": "no usable features after NaN/low-var drop",
                "n_dropped_nonfinite": n_nonfinite, "n_dropped_lowvar": n_lowvar}
    if len(np.unique(y_A)) < 2:
        return {"error": "source has only one class label"}

    out = {"n_features": int(X_A_norm.shape[1]), "kept_features": kept_names,
           "n_dropped_nonfinite": n_nonfinite, "n_dropped_lowvar": n_lowvar}
    for kernel, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
        clf = SVC(kernel=kernel, random_state=RANDOM_STATE, **kw)
        clf.fit(X_A_norm, y_A)
        pred = clf.predict(X_B_norm)
        out[f"{kernel}_accuracy"]          = float(accuracy_score(y_B, pred))
        out[f"{kernel}_balanced_accuracy"] = float(balanced_accuracy_score(y_B, pred))
    return out


def _sort_data(all_data):
    def key(d):
        return (TASK_ORDER.index(d["task"]) if d["task"] in TASK_ORDER else 99,
                subject_number(d["subject"]), d["session"])
    return sorted(all_data, key=key)


# =============================================================================
# RUNNERS
# =============================================================================
def run_one_pair(data_A, data_B):
    print(f"\n  Source : {data_A['label']}  ({len(data_A['y'])} trials)")
    print(f"  Target : {data_B['label']}  ({len(data_B['y'])} trials)")

    result = cross_generalize_pair(data_A, data_B)

    print(f"\n{'='*60}\nRESULTS\n{'='*60}")
    if "error" in result:
        print(f"  ERROR: {result['error']}")
    else:
        print(f"  Features used         : {result['n_features']}")
        print(f"  Dropped (non-finite)  : {result['n_dropped_nonfinite']}")
        print(f"  Dropped (low-variance): {result['n_dropped_lowvar']}")
        print(f"  Linear SVM  - accuracy: {result['linear_accuracy']:.3f}   "
              f"balanced: {result['linear_balanced_accuracy']:.3f}")
        print(f"  RBF SVM     - accuracy: {result['rbf_accuracy']:.3f}   "
              f"balanced: {result['rbf_balanced_accuracy']:.3f}")
        print(f"\n  Kept feature names ({len(result['kept_features'])}):")
        for fn in result["kept_features"]:
            print(f"    - {fn}")
    return result


def run_all_pairs(all_data, output_root=OUTPUT_ROOT):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    all_data = _sort_data(all_data)
    labels   = [d["label"] for d in all_data]
    n        = len(all_data)
    print(f"\nRunning {n}x{n} = {n*n} ordered pairs...")

    lin_mat = np.full((n, n), np.nan)
    rbf_mat = np.full((n, n), np.nan)
    records = []
    for i, d_A in enumerate(all_data):
        for j, d_B in enumerate(all_data):
            res = cross_generalize_pair(d_A, d_B)
            if "error" not in res:
                lin_mat[i, j] = res["linear_balanced_accuracy"]
                rbf_mat[i, j] = res["rbf_balanced_accuracy"]
            records.append({
                "source": d_A["label"], "target": d_B["label"],
                "n_features": res.get("n_features", 0),
                "linear_accuracy": res.get("linear_accuracy", np.nan),
                "linear_balanced_accuracy": res.get("linear_balanced_accuracy", np.nan),
                "rbf_accuracy": res.get("rbf_accuracy", np.nan),
                "rbf_balanced_accuracy": res.get("rbf_balanced_accuracy", np.nan),
                "error": res.get("error", ""),
            })
        print(f"  Row {i+1:>3}/{n}  {d_A['label']}")

    pd.DataFrame(records).to_csv(output_root / "all_pairs.csv", index=False)
    pd.DataFrame(lin_mat, index=labels, columns=labels).to_csv(output_root / "matrix_linear_bal_acc.csv")
    pd.DataFrame(rbf_mat, index=labels, columns=labels).to_csv(output_root / "matrix_rbf_bal_acc.csv")

    # Off-diagonal = true cross-generalisation (train and test are different files)
    off = ~np.eye(n, dtype=bool)
    print(f"\n{'='*60}\nSUMMARY (off-diagonal mean balanced accuracy)\n{'='*60}")
    print(f"  Linear SVM : {np.nanmean(lin_mat[off]):.3f}")
    print(f"  RBF SVM    : {np.nanmean(rbf_mat[off]):.3f}")
    print(f"\nSaved per-pair CSV + matrices to: {output_root}")


# =============================================================================
# FILE SELECTION
# =============================================================================
def _interactive():
    """True only when a real interactive terminal is attached to stdin."""
    try:
        return bool(sys.stdin) and sys.stdin.isatty()
    except Exception:
        return False


def get_run():
    eeg_files = sorted(EEG_DIR.glob("*_eeg.csv")) if EEG_DIR.exists() else []

    if RUN_BATCH:
        all_data = []
        for eeg_csv in eeg_files:
            try:
                all_data.append(load_recording(eeg_csv))
            except Exception as exc:
                print(f"  WARNING: {eeg_csv.name}: {exc}")
        if len(all_data) < 2:
            raise RuntimeError(f"Need at least 2 loadable recordings; only {len(all_data)} found "
                               f"with both EEG and physio features in {OUTPUT_ROOT}.")
        print(f"Batch mode: {len(all_data)} recordings loaded.")
        run_all_pairs(all_data, OUTPUT_ROOT)
        return

    # RUN_BATCH is False: single pair. Use the configured source/target paths,
    # or ask interactively ONLY if a real terminal is attached.
    src, tgt = SOURCE_EEG_CSV, TARGET_EEG_CSV
    if not (src and tgt):
        if _interactive():
            if eeg_files:
                print(f"Example path of the first file:\n  {eeg_files[0]}")

            def pick_one(prompt):
                while True:
                    line = input(prompt).strip().strip('"')
                    if not line:
                        continue
                    try:
                        return load_recording(Path(line))
                    except Exception as exc:
                        print(f"  {exc}")

            data_A = pick_one("Source (train) EEG feature CSV - path > ")
            data_B = pick_one("Target (test)  EEG feature CSV - path > ")
            run_one_pair(data_A, data_B)
            return
        raise SystemExit(
            "RUN_BATCH is False but SOURCE_EEG_CSV / TARGET_EEG_CSV are not set and "
            "no interactive terminal is attached.\nEdit the script: set RUN_BATCH = True, "
            "or fill in SOURCE_EEG_CSV and TARGET_EEG_CSV."
        )

    data_A = load_recording(Path(src))
    data_B = load_recording(Path(tgt))
    run_one_pair(data_A, data_B)


if __name__ == "__main__":
    print(f"\n{'='*60}\nTRAIN / TEST CROSS-GENERALISATION SVM\n{'='*60}")
    get_run()
