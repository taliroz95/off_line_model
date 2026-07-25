"""sveta_compare.py

Runs Sveta's ENTIRE feature set (all 49x62 = 3038 features, her get_eeg_features_full) through her
exact within-recording block-pair nested-LASSO CV, and compares - on the SAME trials and the SAME CV -
against the user's EEG (191) and EEG+physio feature sets. Preprocessing is held constant here (the
user's already-cleaned FIFs) so the comparison isolates FEATURES + MODEL (the "am I leaving signal on
the table?" question); a separate script does the full-preprocessing replication.

Per recording (within-subject): balanced accuracy from her block-pair CV. Aggregated overall + per task.
NON-DESTRUCTIVE. Usage: python sveta_compare.py [smoke|smoke3|all]
"""
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import mne

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E
import sveta_eeg_features as SF
import sveta_cv as SCV

mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EEG_DIR = E.OUTPUT_ROOT / "features_eeg_25062026"
PHYS_DIR = E.OUTPUT_ROOT / "features_physio_25062026"
META = {"subject", "session", "task", "label", "block", "condition", "y"}
TASKS = ["color", "nback", "rotation", "switch"]


def user_feat_cols(df):
    return [c for c in df.columns if c not in META]


def process(fif, do_sveta=True):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    label = E.make_file_label(subject, session, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    fs = float(raw.info["sfreq"])                      # native (1200), NOT downsampled - like Sveta
    ch = raw.ch_names
    data = raw.get_data() * 1e6                        # (62, n)
    data = data - data.mean(axis=0, keepdims=True)     # common-average reference (her step)
    eeg2d = data.T                                     # (n, 62)

    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    timesmp = tdf["window_start_sample"].to_numpy(float)
    valid = tdf["valid_window"].to_numpy(bool)
    block = tdf["block"].to_numpy(int)
    y = tdf["y"].to_numpy(int)

    # user features aligned by row (same trial order)
    ue = pd.read_csv(EEG_DIR / f"{label}_eeg.csv")
    up = pd.read_csv(PHYS_DIR / f"{label}_physio.csv")
    n = min(len(tdf), len(ue), len(up))
    valid = valid[:n]; block = block[:n]; y = y[:n]
    Xu_eeg = ue[user_feat_cols(ue)].to_numpy(float)[:n]
    Xu_phys = up[user_feat_cols(up)].to_numpy(float)[:n]
    Xu_both = np.concatenate([Xu_eeg, Xu_phys], axis=1)

    out = {"label": label, "task": task, "n_valid": int(valid.sum())}
    m = valid
    if m.sum() >= 8 and len(np.unique(y[m])) == 2:
        out["user_eeg"], _ = SCV.block_pair_cv(Xu_eeg[m], y[m], block[m])
        out["user_both"], _ = SCV.block_pair_cv(Xu_both[m], y[m], block[m])
        if do_sveta:
            Xs, names = SF.extract_all(eeg2d, fs, timesmp[:n], ch)   # (n, 3038)
            out["n_sveta_feat"] = Xs.shape[1]
            out["sveta_eeg"], _ = SCV.block_pair_cv(Xs[m], y[m], block[m])
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if mode == "smoke":
        fifs = fifs[:1]
    elif mode == "smoke3":
        fifs = fifs[:3]
    print(f"[{mode}] {len(fifs)} recordings")

    rows = []
    for i, fif in enumerate(fifs, 1):
        t0 = time.time()
        try:
            r = process(fif)
            rows.append(r)
            dt = time.time() - t0
            print(f"  {r['label']}: sveta_eeg={r.get('sveta_eeg')}  user_eeg={r.get('user_eeg')}  "
                  f"user_both={r.get('user_both')}  ({dt:.0f}s, {r.get('n_sveta_feat','-')} feats)")
        except Exception as exc:
            print(f"  WARN {fif.name}: {exc}")
        # checkpoint
        pd.DataFrame(rows).to_csv(HERE / "_sveta_compare_rows.csv", index=False)

    df = pd.DataFrame(rows)
    if mode.startswith("smoke"):
        return
    summ = {}
    for col in ("sveta_eeg", "user_eeg", "user_both"):
        if col in df:
            summ[col] = {"ALL": round(float(df[col].mean()), 3)}
            for t in TASKS:
                sub = df[df.task == t][col].dropna()
                summ[col][t] = round(float(sub.mean()), 3) if len(sub) else None
    (HERE / "_sveta_compare_results.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("\n=== within-recording block-pair CV (Sveta's evaluation), balanced acc ===")
    print(json.dumps(summ, indent=2))
    print("saved _sveta_compare_results.json")


if __name__ == "__main__":
    main()
