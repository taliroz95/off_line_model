"""spectrogram_rev.py

PI-revised COPIES of the two absolute Fz spectrograms (switch-theta sub-10 ses-a; n-back sub-03 ses-a):
  - colorbar fixed -25..5 (same scale for both)
  - "EEG" title removed
  - black band box removed -> gray horizontal lines marking the oscillation-band borders (4/8/13/30 Hz)
    with small band labels
  - bigger text (non-overlapping)
Absolute power (no baseline normalization), density scaling. PNG. NON-DESTRUCTIVE (writes *_rev.png).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import mne
mne.set_log_level("ERROR")
import warnings
warnings.filterwarnings("ignore")
from scipy.signal import spectrogram
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as EX

PREP = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_25062026")
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
VMIN, VMAX = -25, 5
BAND_LINES = [4, 8, 13, 30]
BAND_LABELS = [(4, 8, "theta"), (8, 13, "alpha"), (13, 30, "beta")]
CH_CANDS = ["Fz", "FCz", "Cz"]
TASK_DISPLAY = {"nback": "n-back", "switch": "switch"}
# (task, subject, session, band-for-direction, band-name-for-caption, channel candidates, region word)
RECS = [("switch", 10, "a", (4, 8), "theta", ["Fz", "FCz", "Cz"], "Frontal"),
        ("nback", 3, "a", (8, 22), "alpha to lower-beta", ["Fz", "FCz", "Cz"], "Frontal"),
        ("nback", 8, "a", (8, 13), "posterior-alpha", ["POz", "Pz", "P3", "Oz"], "Posterior")]


def pick(raw, cands):
    low = {c.lower(): c for c in raw.ch_names}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def make(task, sn, ses, band, band_name, ch_cands=CH_CANDS, region_word="Frontal"):
    fif = (PREP / f"sub-{sn:03d}" / f"ses-{ses}" / "eeg" /
           f"sub-{sn:03d}_ses-{ses}_task-{task}_run-01_desc-preprocessed_eeg.fif")
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    ch = pick(raw, ch_cands)
    label = f"{task}_{sn:02d}{ses}"
    design = EX.get_task_design(f"sub-{sn:03d}", task)
    test = EX.select_test_stimuli(EX.get_stimulus_samples(raw), design, label)
    tdf = EX.build_trial_table(test, raw, design, EX.get_boundary_samples(raw),
                               f"sub-{sn:03d}", f"ses-{ses}", task, label)
    spans = tdf.groupby("block").agg(s=("window_start_sample", "min"),
                                     e=("window_end_sample", "max"),
                                     cond=("condition", "first")).sort_index()

    sig = raw.get_data(picks=[ch])[0].astype(float) * 1e6
    f, t, Sxx = spectrogram(sig, fs=fs, window="hann", nperseg=int(2 * fs),
                            noverlap=int(1.5 * fs), scaling="density")
    Sdb = 10.0 * np.log10(Sxx + 1e-20)
    fm = f <= 35.0
    f2, S2 = f[fm], Sdb[fm]

    band_ts = S2[(f2 >= band[0]) & (f2 <= band[1])].mean(axis=0)
    easy_t = np.zeros(t.shape, bool); hard_t = np.zeros(t.shape, bool)
    for _, r in spans.iterrows():
        sel = (t >= r["s"] / fs) & (t <= r["e"] / fs)
        (easy_t if r["cond"] == "easy" else hard_t)[sel] = True
    verb = "Increased" if band_ts[hard_t].mean() - band_ts[easy_t].mean() > 0 else "Reduced"

    fig, ax = plt.subplots(figsize=(8.8, 6.3))
    fig.subplots_adjust(top=0.82, bottom=0.115, left=0.105, right=0.99)
    pcm = ax.pcolormesh(t, f2, S2, cmap="jet", vmin=VMIN, vmax=VMAX, shading="auto")

    # gray oscillation-band-border lines (no band-name labels)
    for y in BAND_LINES:
        if y <= 35:
            ax.axhline(y, color="0.55", lw=1.4, zorder=3)

    tD = blended_transform_factory(ax.transData, ax.transAxes)
    for i, (_, r) in enumerate(spans.iterrows()):
        t0, t1 = r["s"] / fs, r["e"] / fs
        if i > 0:
            ax.axvline(t0, color="black", lw=2.2, alpha=0.95, zorder=4)   # bold black block borders
        ax.text((t0 + t1) / 2, 1.015, r["cond"], transform=tD, ha="center", va="bottom", fontsize=12.5)

    ax.set_ylim(f2.min(), 35); ax.set_xlim(t.min(), t.max())
    ax.set_xlabel("Time (s)", fontsize=16); ax.set_ylabel("Frequency (Hz)", fontsize=16)
    ax.tick_params(labelsize=14)
    cb = fig.colorbar(pcm, ax=ax, pad=0.02); cb.set_label("Power (dB)", fontsize=15)
    cb.ax.tick_params(labelsize=12)

    fig.text(0.5, 0.95, f"{region_word} spectrogram ({ch}) - sub-{sn:02d} ses-{ses} ({TASK_DISPLAY[task]})",
             ha="center", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.905, f"{verb} power in the {band_name} range during the difficult blocks",
             ha="center", fontsize=12)

    out = OUT / f"_spectrogram_{ch}_{task}_sub-{sn:02d}_ses-{ses}_rev2.png"   # new copy; _rev kept
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"saved {out.name}: ch={ch}, {band_name} {verb}")


def main():
    for task, sn, ses, band, band_name, ch_cands, region_word in RECS:
        make(task, sn, ses, band, band_name, ch_cands, region_word)


if __name__ == "__main__":
    main()
