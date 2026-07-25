"""stage_harness.py

Shared loader + regime utilities for the three "next ideas" stages (maximal-source single feature,
Transfer Joint Matching, Extra-Trees). Provides IDENTICAL block-level and 8-second (trial-level)
feature matrices for the three modalities (EEG 191 / physio 22 / both 213), so every stage can be
scored on the SAME 2x3 grid {block, 8s} x {eeg, physio, both}. NON-DESTRUCTIVE (reads the frozen
features_eeg_25062026 / features_physio_25062026 CSVs; touches nothing).

Meta/label columns come from the EEG csv (subject/session/task/y/block); physio rows are aligned to
the EEG rows by index and truncated to the common length (same convention as da_ladder_trial.py).
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import calibration_benchmark as CB
import extract_eeg_25062026 as E

EEG_DIR, PHYS_DIR, META, TASKS = CB.EEG_DIR, CB.PHYS_DIR, CB.META, CB.TASKS
EPS = 1e-8


def phys_dir():
    """Physio feature folder; STAGE_MASK=1 selects the §50 corrupted-channel MASKED set."""
    if os.environ.get("STAGE_MASK") == "1":
        return PHYS_DIR.parent / "features_physio_25062026_masked"
    return PHYS_DIR


def masked():
    return os.environ.get("STAGE_MASK") == "1"


def detrended():
    return os.environ.get("STAGE_DETREND") == "1"


def suffix():
    return ("_masked" if masked() else "") + ("_detrend" if detrended() else "")


def _detrend_recording(X, blk):
    """Per-recording linear detrend: regress each feature on block position, subtract the slope,
    keep the mean. Label-free (uses block position only), unsupervised. Applied before z-norm."""
    b = blk.astype(float)
    bc = b - b.mean()
    denom = float((bc * bc).sum()) + 1e-12
    out = X.copy()
    for c in range(X.shape[1]):
        col = X[:, c]
        slope = float((bc * (col - col.mean())).sum()) / denom
        out[:, c] = col - slope * bc
    return out

# Representative single features for the modality axis of Stage 3.
EEG_SINGLE = {"alpha": "workload_posterior_alpha_power", "beta": "workload_low_beta_power"}
PHYS_SINGLE = {"scl": "gsr_mean_SCL", "hr": "ecg_mean_HR"}


def _read_recording(ef, modality):
    """Return ((subj,ses,task), X_trials, y, block, colnames) for one recording, or None."""
    ed = pd.read_csv(ef)
    ecols = [c for c in ed.columns if c not in META]
    y = ed["y"].to_numpy(int)
    blk = ed["block"].to_numpy(int)
    key = (str(ed["subject"].iloc[0]), str(ed["session"].iloc[0]), str(ed["task"].iloc[0]))
    if modality == "eeg":
        X, cols = ed[ecols].to_numpy(float), ecols
    else:
        pf = phys_dir() / ef.name.replace("_eeg.csv", "_physio.csv")
        if not pf.exists():
            if modality == "physio":
                return None
            X, cols = ed[ecols].to_numpy(float), ecols
        else:
            pdf = pd.read_csv(pf)
            pcols = [c for c in pdf.columns if c not in META]
            n = min(len(ed), len(pdf))
            y, blk = y[:n], blk[:n]
            if modality == "physio":
                X, cols = pdf[pcols].to_numpy(float)[:n], pcols
            else:
                X = np.concatenate([ed[ecols].to_numpy(float)[:n],
                                    pdf[pcols].to_numpy(float)[:n]], axis=1)
                cols = ecols + pcols
    cm = np.nanmean(np.where(np.isfinite(X), X, np.nan), axis=0)
    cm = np.where(np.isfinite(cm), cm, 0.0)
    X = np.where(np.isfinite(X), X, cm)
    return key, np.nan_to_num(X), y, blk, cols


def load(windowing, modality, return_blocks=False):
    """recs[(subj,ses,task)] = (X, y[, block]); windowing in {'block','trial'}, modality in
    {eeg,physio,both}. Also returns the column-name list. Block = mean of the block's trials
    (>=4 blocks kept). With return_blocks=True each value is (X, y, block_ids) - block_ids gives the
    group for leak-free within-recording CV (block-level: one id per block; trial: the trial's block)."""
    recs, cols_ref = {}, None
    for ef in sorted(EEG_DIR.glob("*_eeg.csv")):
        r = _read_recording(ef, modality)
        if r is None:
            continue
        key, X, y, blk, cols = r
        cols_ref = cols
        if windowing == "block":
            bvs, bys, bids = [], [], []
            for b in sorted(np.unique(blk)):
                m = blk == b
                bvs.append(np.nanmean(X[m], axis=0))
                bys.append(int(round(y[m].mean())))
                bids.append(int(b))
            if len(bvs) < 4:
                continue
            X, y, blk = np.vstack(bvs), np.array(bys), np.array(bids)
        X = X.astype(float)
        if detrended() and len(np.unique(blk)) > 1:
            X = _detrend_recording(X, blk)
        recs[key] = ((X, y.astype(int), blk.astype(int)) if return_blocks
                     else (X, y.astype(int)))
    return recs, cols_ref


def znorm(X):
    """Per-recording z-norm (leak-free wrt label: uses feature values only, no labels)."""
    return (X - X.mean(0)) / (X.std(0) + EPS)


def subjects(recs):
    return sorted({k[0] for k in recs}, key=E.subject_number)


def col_index(cols, names):
    return [cols.index(n) for n in names]
