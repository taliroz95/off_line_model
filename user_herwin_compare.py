"""user_herwin_compare.py

Clean features-only comparison: run the USER's 191 EEG features (exact same definitions and 300 Hz
pipeline) but on SVETA'S variable inter-trial windows, on the SAME trials the Sveta run used, then
compare - paired - against her 3038 features (already scored on those same windows in
_sveta_compare_rows.csv). This isolates FEATURE SET from WINDOWING. EEG only (physio can't survive the
short windows). Her block-pair nested-LASSO CV throughout. NON-DESTRUCTIVE (new script; reuses the
user's extractor functions unchanged; writes only _user_herwin_*).

Her window for trial i: [stim_i - 0.5 s, stim_{i+1}] (last trial of recording: stim_i + 2 s), capped
at the next boundary and n_times so it never crosses a block boundary.
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import mne

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E
import sveta_cv as SCV

mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
META = {"subject", "session", "task", "label", "block", "condition", "y"}
TASKS = ["color", "nback", "rotation", "switch"]


def her_windows(trial_df, stim, boundaries, fs, n_times):
    """overwrite window bounds with her inter-trial windows (keep the 8 s valid mask & block/y)."""
    pre = int(round(0.5 * fs))
    df = trial_df.copy()
    ws, we = [], []
    for i, s in enumerate(stim):
        start = max(0, int(s - pre))
        end = int(stim[i + 1]) if i < len(stim) - 1 else int(s + 2 * fs)
        nb = boundaries[boundaries > s]
        cap = int(nb[0]) if nb.size else int(n_times)
        end = min(end, cap, int(n_times))
        ws.append(start); we.append(max(start, end))
    df["window_start_sample"] = ws[:len(df)]
    df["window_end_sample"] = we[:len(df)]
    return df


def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    label = E.make_file_label(subject, session, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw.info["sfreq"]) > E.DOWNSAMPLE_HZ:
        raw.resample(E.DOWNSAMPLE_HZ, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf8 = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                               subject, session, task, stem)          # 8 s -> valid mask + block/y
    boundaries = E.get_boundary_samples(raw)
    hdf = her_windows(tdf8, stim, boundaries, fs, raw.n_times)         # user features, HER windows

    feats = E.extract_eeg_features_for_trials(raw, hdf)               # 191 user features on her windows
    bfif = E._baseline_fif_path(fif)
    if bfif is not None and bfif.exists():
        feats = E.baseline_correct(feats, E.compute_baseline_eeg_features(bfif))

    valid = tdf8["valid_window"].to_numpy(bool)
    block = tdf8["block"].to_numpy(int); y = tdf8["y"].to_numpy(int)
    X = feats.to_numpy(float)
    n = min(len(valid), len(X))
    valid, block, y, X = valid[:n], block[:n], y[:n], X[:n]
    m = valid & np.isfinite(X).any(axis=1)
    acc = np.nan
    if m.sum() >= 8 and len(np.unique(y[m])) == 2:
        acc, _ = SCV.block_pair_cv(X[m], y[m], block[m])
    return {"label": label, "task": task, "user_eeg_herwin": acc}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if mode == "smoke":
        fifs = fifs[:2]
    print(f"[{mode}] {len(fifs)} recordings")
    rows = []
    for i, fif in enumerate(fifs, 1):
        try:
            r = process(fif); rows.append(r)
            print(f"  {r['label']}: user_eeg_herwin={r['user_eeg_herwin']}")
        except Exception as exc:
            print(f"  WARN {fif.name}: {exc}")
        pd.DataFrame(rows).to_csv(HERE / "_user_herwin_rows.csv", index=False)
    if mode == "smoke":
        return

    # merge with the Sveta run (her 3038 features on the same windows) + your original 8 s numbers
    new = pd.DataFrame(rows)
    old = pd.read_csv(HERE / "_sveta_compare_rows.csv")
    df = old.merge(new, on="label", how="inner", suffixes=("", "_x"))
    cols = ["sveta_eeg", "user_eeg_herwin", "user_eeg"]   # her(3038)@herwin | yours(191)@herwin | yours@8s
    summ = {}
    for c in cols:
        summ[c] = {"ALL": round(float(df[c].mean()), 3)}
        for t in TASKS:
            s = df[df.task == t][c].dropna()
            summ[c][t] = round(float(s.mean()), 3) if len(s) else None
    from scipy.stats import wilcoxon
    nb = df[df.task == "nback"].dropna(subset=["sveta_eeg", "user_eeg_herwin"])
    d = nb["user_eeg_herwin"] - nb["sveta_eeg"]
    summ["nback_paired_user_minus_sveta_SAMEWINDOWS"] = {
        "mean_diff": round(float(d.mean()), 3), "n_user_gt": int((d > 0).sum()),
        "n": int(len(d)), "wilcoxon_p": round(float(wilcoxon(d).pvalue), 4) if len(d) > 1 else None}
    (HERE / "_user_herwin_results.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("\n=== SAME WINDOWS (her inter-trial), her CV, balanced acc ===")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
