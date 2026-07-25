"""spectrogram_nback_recordings.py

Posterior-alpha (POz) spectrograms for specific N-BACK recordings (sub-03 ses-a/b, sub-04 ses-a/b),
in the same style as spectrogram_examples.py: block-labelled, alpha band (8-13 Hz) boxed, Power in dB.
NON-DESTRUCTIVE.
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as EX

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
PREP = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_25062026")
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")

TASK = "nback"
CH_CANDS = ["Fz", "FCz", "Cz"]
BAND = (8.0, 22.0)              # alpha to lower-beta (matches the reference Fz example)
BAND_NAME = "alpha to lower-beta"
RECORDINGS = [(3, "a"), (3, "b"), (4, "a"), (4, "b")]
NORMALIZE = True   # True = dB vs personal rest; False = absolute power (saved with _absolute suffix)
TASK_DISPLAY = {"nback": "n-back", "switch": "switch", "rotation": "rotation", "color": "color"}


def pick_channel(raw, cands):
    low = {c.lower(): c for c in raw.ch_names}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def make(sn, ses):
    label = f"{TASK}_{sn:02d}{ses}"
    fif = (PREP / f"sub-{sn:03d}" / f"ses-{ses}" / "eeg" /
           f"sub-{sn:03d}_ses-{ses}_task-{TASK}_run-01_desc-preprocessed_eeg.fif")
    if not fif.exists():
        print(f"  MISSING {fif}"); return
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    ch = pick_channel(raw, CH_CANDS)

    design = EX.get_task_design(f"sub-{sn:03d}", TASK)
    test = EX.select_test_stimuli(EX.get_stimulus_samples(raw), design, label)
    tdf = EX.build_trial_table(test, raw, design, EX.get_boundary_samples(raw),
                               f"sub-{sn:03d}", f"ses-{ses}", TASK, label)
    spans = tdf.groupby("block").agg(s=("window_start_sample", "min"),
                                     e=("window_end_sample", "max"),
                                     cond=("condition", "first")).sort_index()

    nper, nov = int(2 * fs), int(1.5 * fs)
    sig = raw.get_data(picks=[ch])[0].astype(float) * 1e6
    f, t, Sxx = spectrogram(sig, fs=fs, window="hann", nperseg=nper, noverlap=nov, scaling="density")

    # personal resting-baseline PSD (per frequency), same channel + same spectrogram params
    bfif = EX._baseline_fif_path(fif)
    rest_db = None
    if bfif is not None and bfif.exists():
        rb = mne.io.read_raw_fif(str(bfif), preload=True, verbose="ERROR")
        rch = pick_channel(rb, [ch] + CH_CANDS)
        rs = rb.get_data(picks=[rch])[0].astype(float) * 1e6
        trim = int(round(3.0 * rb.info["sfreq"]))
        rs = rs[trim:] if rs.size > trim + nper else rs
        _, _, Sr = spectrogram(rs, fs=float(rb.info["sfreq"]), window="hann",
                               nperseg=nper, noverlap=nov, scaling="density")
        rest_db = 10.0 * np.log10(Sr.mean(axis=1) + 1e-20)

    Sdb = 10.0 * np.log10(Sxx + 1e-20)
    normalized = NORMALIZE and rest_db is not None and rest_db.shape[0] == Sdb.shape[0]
    if normalized:
        Sdb = Sdb - rest_db[:, None]          # dB relative to the person's rest
    fm = f <= 35.0
    f2, S2 = f[fm], Sdb[fm]
    vmin, vmax = np.percentile(S2, 2), np.percentile(S2, 98)

    band_ts = S2[(f2 >= BAND[0]) & (f2 <= BAND[1])].mean(axis=0)
    easy_t = np.zeros(t.shape, bool); hard_t = np.zeros(t.shape, bool)
    for _, r in spans.iterrows():
        sel = (t >= r["s"] / fs) & (t <= r["e"] / fs)
        (easy_t if r["cond"] == "easy" else hard_t)[sel] = True
    diff = band_ts[hard_t].mean() - band_ts[easy_t].mean()
    verb = "Increased" if diff > 0 else "Reduced"

    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    fig.subplots_adjust(top=0.80, bottom=0.10, left=0.10, right=0.99)
    pcm = ax.pcolormesh(t, f2, S2, cmap="jet", vmin=vmin, vmax=vmax, shading="auto")
    ax.add_patch(Rectangle((t.min(), BAND[0]), t.max() - t.min(), BAND[1] - BAND[0],
                           fill=False, edgecolor="black", lw=1.6))
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for i, (_, r) in enumerate(spans.iterrows()):
        t0, t1 = r["s"] / fs, r["e"] / fs
        if i > 0:
            ax.axvline(t0, color="black", lw=0.6, alpha=0.5)
        ax.text((t0 + t1) / 2, 1.02, r["cond"], transform=trans, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(f2.min(), 35); ax.set_xlim(t.min(), t.max())
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
    cb = fig.colorbar(pcm, ax=ax, pad=0.02)
    cb.set_label("Power (dB vs personal rest)" if normalized else "Power (dB)")
    fig.suptitle("EEG", fontsize=19, fontweight="bold", y=0.985)
    norm_s = " - baseline-normalized to personal rest" if normalized else ""
    task_disp = TASK_DISPLAY.get(TASK, TASK)
    fig.text(0.5, 0.925, f"Frontal spectrogram ({ch}) - sub-{sn:02d} ses-{ses} ({task_disp})",
             ha="center", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.885, f"{verb} power in the {BAND_NAME} range during the difficult blocks{norm_s}",
             ha="center", fontsize=10.0)
    out = OUT / f"_spectrogram_Fz_{TASK}_sub-{sn:02d}_ses-{ses}{'' if normalized else '_absolute'}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved {out.name}: ch={ch}, normalized={normalized}, "
          f"hard-easy {BAND_NAME}={diff:+.2f} dB -> {verb}")


def main():
    for sn, ses in RECORDINGS:
        make(sn, ses)


if __name__ == "__main__":
    main()
