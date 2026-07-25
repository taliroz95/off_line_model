"""window_sweep_extract.py  (NEW FILE - imports the extractors read-only, modifies nothing)

Genuine single-window feature extraction at several window sizes (2,4,8,15,30,60 s and whole-block),
for EEG (191) + physio/EOG (22), dB vs that session's rest. Each block is tiled with NON-OVERLAPPING
windows of the given size (no averaging of smaller windows); whole-block = one window per block. Each
window is one sample with its block label and its temporal start (for causal, no-peeking decoding).
Reuses extract_eeg_25062026.extract_eeg_features_for_trials and
extract_physio_25062026.extract_physio_features_for_trials. Saves one CSV per (recording, size) in
_winsweep/, resumable (skips existing). NON-DESTRUCTIVE.
"""
import sys
import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import mne
mne.set_log_level("ERROR")

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_10072026 as E          # CORRECTED-channel EEG extractor (reads batch_..._10072026)
import extract_physio_10072026 as P       # CORRECTED-channel physio extractor (+GSR rescale/mask + JSONs)

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
OUT = HERE / "_winsweep_10072026"
OUT.mkdir(exist_ok=True)
SIZES = {"w2": 2.0, "w4": 4.0, "w8": 8.0, "w15": 15.0, "w30": 30.0, "w60": 60.0, "wblock": None}


def block_spans(raw, subject, session, task, stem):
    design = E.get_task_design(subject, task)
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    fs = float(raw.info["sfreq"]); dur = raw.n_times / fs
    g = (tdf.groupby("block").agg(y=("y", "first"), first=("window_start_sample", "min"),
                                  last=("window_start_sample", "max")).reset_index().sort_values("first"))
    fr = (g["first"] / fs).tolist(); la = (g["last"] / fs).tolist()
    ys = g["y"].tolist(); bk = g["block"].tolist(); spans = []
    for i in range(len(g)):
        nxt = fr[i + 1] if i + 1 < len(g) else dur
        spans.append((int(bk[i]), int(round(ys[i])), fr[i], min(nxt, la[i] + 8.0)))
    return spans


def tile(spans, W):
    """-> list of (block, y, start_sec, end_sec, order_sec)."""
    out = []
    for blk, y, s, e in spans:
        if W is None:
            out.append((blk, y, s, e, s)); continue
        t = s; made = False
        while t + W <= e + 1e-6:
            out.append((blk, y, t, t + W, t)); t += W; made = True
        if not made:                              # block shorter than W -> use the whole block
            out.append((blk, y, s, e, s))
    return out


def tdf_at(windows, fs):
    return pd.DataFrame([{"window_start_sample": int(round(a * fs)),
                          "window_end_sample": int(round(b * fs)), "valid_window": True}
                         for _, _, a, b, _ in windows])


def process(fif, sizes):
    subject, session, task, stem = E.parse_bids_stem(fif)
    label = E.make_file_label(subject, session, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    # GSR channel-integrity corrections (same as extract_physio_10072026): rescale the GSR gain error on
    # BOTH the task raw and its rest baseline (the gain error is per-session, so scaling only one side would
    # break baseline-correction). Corrupt recordings get their gsr_* columns blanked after extraction.
    gain = float(P.GSR_RESCALE[label]["gain"]) if label in P.GSR_RESCALE else 1.0
    if gain != 1.0:
        gchs = P.get_channels_by_type(raw, "gsr")
        if gchs:
            raw.apply_function(lambda x: x * gain, picks=gchs)
    spans = block_spans(raw, subject, session, task, stem)

    raw_eeg = raw.copy().pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw_eeg.info["sfreq"]) > E.DOWNSAMPLE_HZ:
        raw_eeg.resample(E.DOWNSAMPLE_HZ, verbose="ERROR")
    fs_eeg = float(raw_eeg.info["sfreq"]); fs_phys = float(raw.info["sfreq"])
    bfif = E._baseline_fif_path(fif)
    eeg_base = E.compute_baseline_eeg_features(bfif)
    phys_base = P.compute_baseline_physio_features(bfif, gsr_gain=gain)
    processed = P.nk_process_recording(raw)

    for tag in sizes:
        out_csv = OUT / f"{label}_{tag}.csv"
        if out_csv.exists():
            continue
        wins = tile(spans, SIZES[tag])
        meta = pd.DataFrame([{"subject": subject, "session": session, "task": task, "block": b,
                              "y": y, "t_start": round(o, 2)} for b, y, a, e, o in wins])
        eeg = E.baseline_correct(E.extract_eeg_features_for_trials(raw_eeg, tdf_at(wins, fs_eeg)), eeg_base)
        phy = P.baseline_correct(P.extract_physio_features_for_trials(raw, tdf_at(wins, fs_phys),
                                                                      processed=processed), phys_base)
        df = pd.concat([meta.reset_index(drop=True), eeg.reset_index(drop=True),
                        phy.reset_index(drop=True)], axis=1)
        if label in P.GSR_CORRUPT_MASK:                 # both GSR channels unusable -> blank gsr columns
            gcols = [c for c in P.GSR_CORRUPT_MASK[label]["cols"] if c in df.columns]
            df[gcols] = np.nan
        df.to_csv(out_csv, index=False)
        print(f"  {label} {tag}: {len(df)} windows, {df.shape[1]} cols")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=list(SIZES))
    ap.add_argument("--tasks", nargs="+", default=["color", "nback", "rotation", "switch"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    fifs = [f for f in sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
            if any(f"task-{t}" in f.name for t in args.tasks)]
    if args.limit:
        fifs = fifs[:args.limit]
    print(f"{len(fifs)} recordings x {len(args.sizes)} sizes")
    for i, f in enumerate(fifs, 1):
        try:
            process(f, args.sizes)
            print(f"[{i}/{len(fifs)}] {f.name} done")
        except Exception as exc:
            print(f"[{i}/{len(fifs)}] {f.name} FAILED: {exc}")


if __name__ == "__main__":
    main()
