"""spectrogram_examples.py

Two example EEG spectrograms in the requested style (block-labelled, band boxed, Power in dB):

  (1) Frontal-midline theta (Fz) for the SWITCH subject whose frontal-theta best separates Easy/High
      (highest in-sample single-feature balanced accuracy).
  (2) Posterior alpha (POz) for the subject whose posterior alpha best separates Easy/High, in the
      task where posterior alpha decodes best (n-back).

Spectrogram computed on the preprocessed task FIF (the 8 concatenated blocks); block spans + Easy/High
labels from the stimulus annotations. NON-DESTRUCTIVE.
"""
import sys
import re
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

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as EX

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
PREP = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_25062026")
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")


def insample_bacc(x, y):
    m = np.isfinite(x)
    if m.sum() < 4 or len(np.unique(y[m])) < 2:
        return np.nan
    z = StandardScaler().fit_transform(x[m].reshape(-1, 1))
    return balanced_accuracy_score(y[m], SVC(kernel="linear", C=1.0).fit(z, y[m]).predict(z))


def best_recording(disp, feature):
    best = (None, -1)
    for p in sorted(EEG_DIR.glob(f"{disp}_*_eeg.csv")):
        df = pd.read_csv(p)
        b = insample_bacc(pd.to_numeric(df[feature], errors="coerce").to_numpy(float),
                           df["y"].to_numpy(int))
        if np.isfinite(b) and b > best[1]:
            best = (p.name[:-len("_eeg.csv")], b)
    return best


def fif_for(label, task):
    m = re.match(r"[a-z]+_(\d+)([ab])", label)
    sn, ses = int(m.group(1)), m.group(2)
    return (PREP / f"sub-{sn:03d}" / f"ses-{ses}" / "eeg" /
            f"sub-{sn:03d}_ses-{ses}_task-{task}_run-01_desc-preprocessed_eeg.fif"), sn, ses


def pick_channel(raw, candidates):
    low = {c.lower(): c for c in raw.ch_names}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def make_fig(disp, task, feature, ch_cands, band, band_name, out_png):
    label, bacc = best_recording(disp, feature)
    fif, sn, ses = fif_for(label, task)
    if not fif.exists():
        print(f"  MISSING fif for {label}: {fif}"); return
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    ch = pick_channel(raw, ch_cands)

    # block spans + condition from the stimulus annotations
    design = EX.get_task_design(f"sub-{sn:03d}", task)
    test = EX.select_test_stimuli(EX.get_stimulus_samples(raw), design, label)
    tdf = EX.build_trial_table(test, raw, design, EX.get_boundary_samples(raw),
                               f"sub-{sn:03d}", f"ses-{ses}", task, label)
    spans = tdf.groupby("block").agg(s=("window_start_sample", "min"),
                                     e=("window_end_sample", "max"),
                                     cond=("condition", "first")).sort_index()

    sig = raw.get_data(picks=[ch])[0].astype(float) * 1e6   # uV
    f, t, Sxx = spectrogram(sig, fs=fs, window="hann", nperseg=int(2 * fs),
                            noverlap=int(1.5 * fs), scaling="density")
    Sdb = 10.0 * np.log10(Sxx + 1e-20)
    fm = f <= 35.0
    f2, S2 = f[fm], Sdb[fm]
    vmin, vmax = np.percentile(S2, 2), np.percentile(S2, 98)

    # verify direction: mean band power in hard vs easy block time bins
    binband = S2[(f2 >= band[0]) & (f2 <= band[1])].mean(axis=0)
    easy_t, hard_t = np.zeros(t.shape, bool), np.zeros(t.shape, bool)
    for _, r in spans.iterrows():
        sel = (t >= r["s"] / fs) & (t <= r["e"] / fs)
        (easy_t if r["cond"] == "easy" else hard_t)[sel] = True
    diff = binband[hard_t].mean() - binband[easy_t].mean()
    verb = "Increased" if diff > 0 else "Reduced"

    from matplotlib.transforms import blended_transform_factory
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    fig.subplots_adjust(top=0.80, bottom=0.10, left=0.10, right=0.99)
    pcm = ax.pcolormesh(t, f2, S2, cmap="jet", vmin=vmin, vmax=vmax, shading="auto")
    ax.add_patch(Rectangle((t.min(), band[0]), t.max() - t.min(), band[1] - band[0],
                           fill=False, edgecolor="black", lw=1.6))
    # block boundaries + Easy/High labels (labels just above the axes)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for i, (_, r) in enumerate(spans.iterrows()):
        t0, t1 = r["s"] / fs, r["e"] / fs
        if i > 0:
            ax.axvline(t0, color="black", lw=0.6, alpha=0.5)
        ax.text((t0 + t1) / 2, 1.02, r["cond"], transform=trans, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(f2.min(), 35); ax.set_xlim(t.min(), t.max())
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
    cb = fig.colorbar(pcm, ax=ax, pad=0.02); cb.set_label("Power (dB)")
    fig.suptitle("EEG", fontsize=19, fontweight="bold", y=0.985)
    fig.text(0.5, 0.925, f"{band_name} spectrogram ({ch}) - sub-{sn:02d} {task} "
             f"(best {band_name} decoder, in-sample acc {bacc:.2f})",
             ha="center", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.885, f"{verb} power in the {band_name} range during the difficult blocks",
             ha="center", fontsize=10.5)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved {out_png.name}: best={label} (acc {bacc:.2f}), ch={ch}, "
          f"hard-easy {band_name}={diff:+.2f} dB -> {verb}")


def main():
    make_fig("switch", "switch", "workload_frontal_theta_power", ["Fz", "FCz", "Cz"],
             (4, 8), "frontal-theta", OUT / "_spectrogram_frontaltheta_switch.png")
    make_fig("nback", "nback", "workload_posterior_alpha_power", ["POz", "Pz", "P3", "Oz"],
             (8, 13), "posterior-alpha", OUT / "_spectrogram_posterioralpha_nback.png")


if __name__ == "__main__":
    main()
