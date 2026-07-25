"""within_subject_blockcv.py

LEAK-FREE within-subject decoding of Easy vs High load.

This is the clean counterpart to within_recording_baseline.py. Easy/High labels
are assigned per BLOCK (many consecutive trials share a label), so a random
trial split lets neighbouring trials from the same block leak between train and
test. Here we instead use BLOCK-GROUPED, STRATIFIED cross-validation within each
recording: whole blocks go entirely to train OR test (never split), while each
fold still contains both Easy and High blocks. No trial in the test fold shares
its block with any training trial, so within-block autocorrelation cannot leak.

Same preprocessing/model as the cross-generalization scripts:
    drop train-NaN cols -> drop low-variance cols -> z-score fit on train fold
    -> Linear + RBF SVM, scored by balanced accuracy.

Block source:
  * uses the 'block' column saved by the (updated) extractors if present;
  * otherwise reconstructs block index from the task design (so it also runs on
    older feature CSVs that predate the block column).

Reporting:
  * one row per recording (mean over its block-CV folds) -> per_recording.csv
  * individual result per subject  = mean over its recordings -> per_subject.csv
  * per task                       = mean over its recordings -> per_task.csv
  * TOTAL                          = mean over all recordings (+/- std)

No runtime prompts: configure via the RUN SETTINGS block below.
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
# PATHS / CONSTANTS
# =============================================================================
OUTPUT_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR     = OUTPUT_ROOT / "features_eeg"
PHYSIO_DIR  = OUTPUT_ROOT / "features_physio"

# -----------------------------------------------------------------------------
# RUN SETTINGS
# -----------------------------------------------------------------------------
FEATURE_SET = "both"      # 'both' | 'eeg' | 'physio'
N_SPLITS    = 4           # block-CV folds per recording (clamped to #blocks/class)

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


def _trials_per_block(subject, task):
    """Trials per block, from the experiment design (used only to reconstruct the
    block index when a feature CSV has no 'block' column)."""
    n = subject_number(subject)
    task = str(task).lower()
    if task == "switch":
        return 40
    if task == "nback":
        return 40
    if task == "rotation":
        return 12
    if task == "color":
        return 20 if n <= 3 else 16
    raise ValueError(f"Unsupported task: {task}")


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

    subject = str(meta["subject"].iloc[0])
    task    = str(meta["task"].iloc[0])
    n       = len(meta)
    if "block" in meta.columns:
        block = meta["block"].to_numpy(dtype=int)
        block_source = "column"
    else:
        block = np.arange(n) // _trials_per_block(subject, task) + 1
        block_source = "reconstructed"

    return {
        "label":   label,
        "subject": subject,
        "session": str(meta["session"].iloc[0]),
        "task":    task,
        "eeg_df":  eeg_df,
        "phys_df": phys_df,
        "y":       meta["y"].to_numpy(dtype=int),
        "block":   block,
        "block_source": block_source,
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


def within_subject_block_cv(d):
    """Block-grouped stratified CV inside one recording (whole blocks held out)."""
    feat = feature_frame(d)
    cols = list(feat.columns)
    X = feat.to_numpy(dtype=float)
    y = np.asarray(d["y"], dtype=int)
    groups = np.asarray(d["block"], dtype=int)

    if len(np.unique(y)) < 2:
        return {"error": "only one class in recording", "n_trials": int(y.size)}

    # Each fold must be able to hold >=1 block of each class -> clamp n_splits to
    # the smaller per-class block count.
    blocks_easy = np.unique(groups[y == 0]).size
    blocks_hard = np.unique(groups[y == 1]).size
    n_splits = min(N_SPLITS, blocks_easy, blocks_hard)
    if n_splits < 2:
        return {"error": f"too few blocks per class (easy={blocks_easy}, hard={blocks_hard})",
                "n_trials": int(y.size)}

    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    per_fold = {m: [] for m in METRICS}
    for tr_idx, te_idx in skf.split(X, y, groups):
        # guard against a degenerate single-class test fold
        if len(np.unique(y[te_idx])) < 2 or len(np.unique(y[tr_idx])) < 2:
            continue
        X_tr_n, X_te_n = _prepare(X[tr_idx], X[te_idx], cols, LOWVAR_THRESHOLD)
        if X_tr_n is None:
            continue
        for kernel, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
            clf = SVC(kernel=kernel, random_state=RANDOM_STATE, **kw)
            clf.fit(X_tr_n, y[tr_idx])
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


# =============================================================================
# MAIN
# =============================================================================
def main():
    print(f"\n{'='*72}\nLEAK-FREE WITHIN-SUBJECT BLOCK-CV  ({FEATURE_SET}, up to {N_SPLITS} folds)\n{'='*72}")
    labels = discover_labels()
    print(f"  {len(labels)} recordings found")

    rows = []
    reconstructed = 0
    for label in labels:
        try:
            d = load_recording_by_label(label)
        except Exception as exc:
            print(f"  skip {label}: {exc}")
            continue
        if d["block_source"] == "reconstructed":
            reconstructed += 1
        res = within_subject_block_cv(d)
        rec = {"label": label, "subject": d["subject"], "session": d["session"],
               "task": d["task"], "error": res.get("error", ""),
               "n_trials": res.get("n_trials", 0),
               "n_blocks": res.get("n_blocks", 0), "n_splits": res.get("n_splits", 0)}
        for m in METRICS:
            rec[m] = res.get(m, np.nan)
        rows.append(rec)
        if rec["error"]:
            print(f"  {label:<14}: SKIP ({rec['error']})")
        else:
            print(f"  {label:<14}: lin_bal={rec['linear_balanced_accuracy']:.3f} "
                  f"rbf_bal={rec['rbf_balanced_accuracy']:.3f}  "
                  f"(n={rec['n_trials']}, blocks={rec['n_blocks']}, folds={rec['n_splits']})")

    if reconstructed:
        print(f"\n  note: block index was reconstructed from task design for "
              f"{reconstructed} recording(s) (no 'block' column). Re-run the "
              f"extractors to save the block column directly.")

    out_dir = OUTPUT_ROOT / "within_subject_blockcv"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_recording.csv", index=False)
    ok = df[df["error"] == ""]

    print(f"\n{'='*72}\nSUMMARY\n{'='*72}")
    print(f"  feature set : {FEATURE_SET}")
    print(f"  recordings  : {len(df)} total, {len(ok)} ok, {len(df) - len(ok)} skipped")
    if len(ok) == 0:
        print("  No successful recordings.")
        return

    per_subject = ok.groupby("subject")[METRICS].mean()
    per_subject.to_csv(out_dir / "per_subject.csv")
    print(f"\n  Per-subject (mean over its recordings):")
    print(f"    {'subject':<9}  lin_bal  rbf_bal  lin_acc  rbf_acc")
    for g, r in per_subject.iterrows():
        print(f"    {str(g):<9}  {r['linear_balanced_accuracy']:.3f}    {r['rbf_balanced_accuracy']:.3f}"
              f"    {r['linear_accuracy']:.3f}    {r['rbf_accuracy']:.3f}")

    per_task = ok.groupby("task")[METRICS].mean()
    per_task.to_csv(out_dir / "per_task.csv")
    print(f"\n  Per-task (mean over its recordings):")
    print(f"    {'task':<9}  lin_bal  rbf_bal  lin_acc  rbf_acc")
    for g, r in per_task.iterrows():
        print(f"    {str(g):<9}  {r['linear_balanced_accuracy']:.3f}    {r['rbf_balanced_accuracy']:.3f}"
              f"    {r['linear_accuracy']:.3f}    {r['rbf_accuracy']:.3f}")

    m = ok[METRICS].mean()
    s = ok[METRICS].std(ddof=1)
    pd.DataFrame({"metric": METRICS, "mean": [m[x] for x in METRICS], "std": [s[x] for x in METRICS]}) \
        .to_csv(out_dir / "total.csv", index=False)
    print(f"\n  TOTAL (mean over all {len(ok)} recordings +/- std):")
    print(f"    Linear  balanced acc: {m['linear_balanced_accuracy']:.3f} +/- {s['linear_balanced_accuracy']:.3f}")
    print(f"    RBF     balanced acc: {m['rbf_balanced_accuracy']:.3f} +/- {s['rbf_balanced_accuracy']:.3f}")
    print(f"\n  Saved: {out_dir}")


if __name__ == "__main__":
    main()
