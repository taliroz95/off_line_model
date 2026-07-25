"""extract_physio_block_25062026.py

BLOCK-LEVEL slow-physiology extraction.

Same neurokit2 processing and the SAME 22 features as extract_physio_25062026.py, but each
feature is computed ONCE over the WHOLE CONTINUOUS BLOCK (~60-95 s) instead of an 8 s window,
then BROADCAST to every trial of that block. This gives the slow physiology (time-domain HRV
RMSSD/pNN50, respiration rate + variability, GSR SCL slope + SCR count/amplitude/area, blink
rate) enough data to be estimated properly, while keeping the trial/row layout IDENTICAL to the
8 s set so the EEG features (fast, still 8 s) and the 'both' decoder merge unchanged.

Block span = first stimulus of the block -> the last trial's window-end, capped at the next
block's first stimulus (so adjacent block spans never overlap). Baseline = each feature computed
over the WHOLE resting segment as one long window (the block-level analog of the windowed
baseline), subtracted as before.

NON-DESTRUCTIVE: writes a NEW folder features_physio_block_25062026 and imports every helper
from extract_physio_25062026 (the original module is never modified). Config-driven, no input().
"""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

import extract_physio_25062026 as P

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Output folder for the block-level physio CSVs (sibling of the 8 s set).
PHYSIO_BLOCK_DIR = P.OUTPUT_ROOT / "features_physio_block_25062026"

RUN_BATCH = True
FILES = []


def build_block_spans(trial_df):
    """For each block return the continuous [start, end) sample span:
        start = the first trial's window_start_sample (the block's first stimulus)
        end   = the last trial's window_end_sample, capped at the NEXT block's start
    so adjacent block spans never overlap (no cross-block contamination)."""
    blocks = sorted(int(b) for b in trial_df["block"].unique())
    starts = {b: int(trial_df.loc[trial_df["block"] == b, "window_start_sample"].min()) for b in blocks}
    ends   = {b: int(trial_df.loc[trial_df["block"] == b, "window_end_sample"].max())   for b in blocks}
    spans = {}
    for i, b in enumerate(blocks):
        s = starts[b]
        e = ends[b]
        if i + 1 < len(blocks):
            e = min(e, starts[blocks[i + 1]])
        spans[b] = (s, max(s + 1, e))
    return spans


def extract_block_features(raw, trial_df, processed=None):
    """Compute every feature ONCE per block over its whole span, then broadcast to the trials."""
    if processed is None:
        processed = P.nk_process_recording(raw)
    spans = build_block_spans(trial_df)
    block_feat = {b: P.features_for_window(processed, s, e) for b, (s, e) in spans.items()}
    rows = [block_feat.get(int(r["block"]), {c: np.nan for c in P.FEATURE_COLUMNS})
            for _, r in trial_df.iterrows()]
    dur = {b: (e - s) / processed["fs"] for b, (s, e) in spans.items()}
    return pd.DataFrame(rows, columns=P.FEATURE_COLUMNS), spans, dur


def baseline_block_vector(baseline_fif):
    """Block-level baseline: each feature computed over the WHOLE resting segment as one long
    window (after the standard 3 s trim) - the block-level analog of the windowed-mean baseline."""
    rb = mne.io.read_raw_fif(str(baseline_fif), preload=True, verbose="ERROR")
    fs = float(rb.info["sfreq"]); n = int(rb.n_times)
    s = int(round(P.BASELINE_TRIM_SEC * fs)); s = s if s < n else 0
    processed = P.nk_process_recording(rb)
    return pd.Series(P.features_for_window(processed, s, n))


def process_and_save(fif_path):
    fif_path = Path(fif_path)
    subject, session, task, stem = P.parse_bids_stem(fif_path)
    design = P.get_task_design(subject, task)
    label = P.make_file_label(subject, session, task)
    print(f"  Loading {fif_path.name}  [{label}]")
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")

    stim_test = P.select_test_stimuli(P.get_stimulus_samples(raw), design, stem)
    trial_df = P.build_trial_table(stim_test, raw, design, P.get_boundary_samples(raw),
                                   subject, session, task, stem)

    print("  neurokit2 (whole recording) + BLOCK-level featurisation...")
    phys_df, spans, dur = extract_block_features(raw, trial_df)
    durs = sorted(dur.values())
    print(f"    {len(spans)} blocks | span {durs[0]:.0f}-{durs[-1]:.0f} s (median {durs[len(durs)//2]:.0f} s)")

    bfif = P._baseline_fif_path(fif_path)
    if bfif is None or not bfif.exists():
        print(f"  WARNING: no baseline FIF; skipping {label}."); return
    print("  baseline-correcting against resting baseline (whole-segment)...")
    phys_df = P.baseline_correct(phys_df, baseline_block_vector(bfif))

    meta = pd.DataFrame({"subject": trial_df["subject"].to_numpy(), "session": trial_df["session"].to_numpy(),
                         "task": trial_df["task"].to_numpy(), "label": label,
                         "block": trial_df["block"].to_numpy(), "condition": trial_df["condition"].to_numpy(),
                         "y": trial_df["y"].to_numpy()})
    out = pd.concat([meta, phys_df.reset_index(drop=True)], axis=1)
    PHYSIO_BLOCK_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PHYSIO_BLOCK_DIR / f"{label}_physio.csv"
    out.to_csv(out_path, index=False)
    print(f"    {len(trial_df)} trials (block-broadcast) | {phys_df.shape[1]} features -> {out_path.name}")


def get_input_fifs():
    all_fifs = sorted(P.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif")) \
        if P.PREPROCESSED_ROOT.exists() else []
    if RUN_BATCH:
        if not all_fifs:
            raise FileNotFoundError(f"No preprocessed FIFs under: {P.PREPROCESSED_ROOT}")
        print(f"Batch mode: {len(all_fifs)} files found.")
        return all_fifs
    return [Path(p) for p in FILES if Path(p).exists()]


if __name__ == "__main__":
    print(f"\n{'='*60}\nEXTRACT PHYSIO FEATURES - BLOCK LEVEL (neurokit2, 25062026)\n{'='*60}")
    for fif in get_input_fifs():
        try:
            process_and_save(fif)
        except Exception as exc:
            print(f"  WARNING: {Path(fif).name}: {exc}")
    print(f"\nDone. Block-level physio features -> {PHYSIO_BLOCK_DIR}")
