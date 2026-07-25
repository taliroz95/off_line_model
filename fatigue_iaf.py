"""fatigue_iaf.py

Load-vs-fatigue dissociation, figure 2 of 2: INDIVIDUAL ALPHA FREQUENCY (IAF) across the session.
Alpha-peak SLOWING over time is a classic drowsiness/fatigue signature that is INDEPENDENT of the
alpha-power suppression that indexes load. Per block we take the posterior region-mean PSD and
summarise the 7-13 Hz alpha peak by its centre-of-gravity (CoG = sum f*P / sum P; robust) and its
argmax peak. If IAF drifts DOWN across the 8 blocks, that supports a fatigue process distinct from
the (power-based) load marker.

Reads the preprocessed FIFs; reuses extract_eeg_25062026 for identical windows/blocks/labels.
NON-DESTRUCTIVE. Usage: python fatigue_iaf.py [smoke]
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DS = 300
POST = E.WORKLOAD_POSTERIOR_ALPHA_CHANNELS
ALO, AHI = 7.0, 13.0
EASY_C, HIGH_C = "#2C6FB5", "#E07B2A"


def region_idx(chs):
    return [chs.index(c) for c in E._match_channels_case_insensitive(chs, POST)]


def iaf_from_psd(f, p):
    m = (f >= ALO) & (f <= AHI)
    if not m.any() or np.all(p[m] <= 0):
        return np.nan, np.nan
    ff, pp = f[m], p[m]
    cog = float(np.sum(ff * pp) / np.sum(pp))
    peak = float(ff[np.argmax(pp)])
    return cog, peak


def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"]); chs = raw.ch_names
    idx = region_idx(chs)
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    data = raw.get_data() * 1e6
    nper = int(round(2.0 * fs)); nov = nper // 2; nfft = int(round(8 * fs))

    rows = []
    for _, r in tdf.iterrows():
        cog = peak = np.nan
        if r["valid_window"]:
            s, e = int(r["window_start_sample"]), int(r["window_end_sample"])
            seg = data[idx, s:e].mean(0)
            if len(seg) >= nper:
                f, p = welch(seg, fs=fs, window="hamming", nperseg=nper,
                             noverlap=nov, nfft=nfft)
                cog, peak = iaf_from_psd(f, p)
        rows.append({"subject": r["subject"], "session": r["session"], "task": r["task"],
                     "block": int(r["block"]), "y": int(r["y"]), "iaf_cog": cog, "iaf_peak": peak})
    return pd.DataFrame(rows)


def main():
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if smoke:
        fifs = fifs[:2]
    print(f"{'SMOKE ' if smoke else ''}IAF over {len(fifs)} recordings")
    frames = []
    for i, fif in enumerate(fifs, 1):
        try:
            frames.append(process(fif))
        except Exception as exc:
            print(f"  WARN {fif.name}: {exc}")
        if i % 12 == 0:
            print(f"  ... {i}/{len(fifs)}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(HERE / "_fatigue_iaf_trials.csv", index=False)
    if smoke:
        print("smoke ok. sample:\n", df.dropna().head())
        return

    df = df[np.isfinite(df["iaf_cog"])]
    sub_block = df.groupby(["subject", "block"])["iaf_cog"].mean().reset_index()
    cond = df.groupby("block")["y"].agg(lambda s: int(round(s.mean()))).to_dict()
    blocks = sorted(cond)
    mean_b = {b: float(sub_block.loc[sub_block.block == b, "iaf_cog"].mean()) for b in blocks}
    sem_b = {b: float(sub_block.loc[sub_block.block == b, "iaf_cog"].std(ddof=1) /
                      np.sqrt(sub_block.loc[sub_block.block == b, "iaf_cog"].notna().sum()))
             for b in blocks}
    slope, intc = np.polyfit(np.array(blocks, float), [mean_b[b] for b in blocks], 1)
    iaf_easy = df.loc[df.y == 0, "iaf_cog"].mean()
    iaf_high = df.loc[df.y == 1, "iaf_cog"].mean()

    print("\nIAF (posterior 7-13 Hz centre-of-gravity) mean +/- SEM per block:")
    for b in blocks:
        print(f"  block {b} ({'High' if cond[b] else 'Easy'}): {mean_b[b]:.3f} +/- {sem_b[b]:.3f} Hz")
    print(f"\nIAF vs block slope = {slope:+.4f} Hz/block  (negative = slowing over session)")
    print(f"IAF Easy = {iaf_easy:.3f} Hz | High = {iaf_high:.3f} Hz | High-Easy = {iaf_high-iaf_easy:+.3f} Hz")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for b in blocks:
        c = HIGH_C if cond[b] else EASY_C
        ax.errorbar(b, mean_b[b], yerr=sem_b[b], fmt="o", color=c, ms=8, capsize=3, zorder=3)
    xs = np.linspace(1, 8, 100)
    ax.plot(xs, slope * xs + intc, "--", color="k", lw=1.6,
            label=f"IAF trend ({slope:+.3f} Hz/block)")
    ax.scatter([], [], color=EASY_C, s=64, label="Easy block")
    ax.scatter([], [], color=HIGH_C, s=64, label="High block")
    ax.set_xlabel("Block position (session order)")
    ax.set_ylabel("Individual alpha frequency (Hz)\n(posterior 7-13 Hz centre-of-gravity)")
    ax.set_title("Alpha peak frequency across the session")
    ax.set_xticks(blocks)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(HERE / "_fatigue_iaf.png", dpi=170)
    print("saved _fatigue_iaf.png")


if __name__ == "__main__":
    main()
