"""aperiodic_1f_plot.py

Subjects-average 1/f (aperiodic) EEG power spectrum, one panel per (task x condition) = 8
panels. Reads the NEW preprocessed FIFs (batch_preprocessed_data_25062026); reuses the EEG
extractor's window/condition logic.

Pipeline per recording:
  - keep EEG channels, downsample 1200 -> 300 Hz,
  - take the 8 s window after each (non-training) stimulus, labelled Easy/High by block,
  - Welch PSD per window (Hamming, 2 s sub-segments, 50% overlap) -> mean over 62 channels,
  - per-recording mean PSD over that condition's windows (2-40 Hz).
Pool both sessions per subject (window-weighted). NORMALIZE each subject with a SINGLE
per-subject-per-task scalar (the mean broadband 2-40 Hz power across that subject's Easy and
High spectra), so between-subject amplitude differences are removed while the within-subject
Easy-vs-High contrast is preserved. Combine subjects by the GEOMETRIC mean (mean in log10
space), the appropriate average for multiplicative 1/f spectra; shade +/-1 SEM (log space).
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import mne
from mne.time_frequency import psd_array_welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E   # reuse parse/design/window helpers

mne.set_log_level("ERROR")

PRE = E.PREPROCESSED_ROOT
TASKS = ["color", "nback", "rotation", "switch"]
TASK_LABEL = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
CONDS = [("easy", "Easy"), ("hard", "High")]
FMIN, FMAX, DS = 2.0, 40.0, 300.0
OUT_PNG = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_aperiodic_1f.png")


def recording_psd_by_condition(fif):
    """Return {condition: (mean_psd[n_freq], n_windows)} and the freq axis for one recording."""
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    eeg = E.get_channels_by_type(raw, "eeg")
    raw.pick(eeg)
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    data = raw.get_data() * 1e6                      # (n_ch, n_times) uV
    win = int(round(E.FEATURE_WINDOW_SEC * fs))      # full 8 s window length
    nper = int(round(2.0 * fs)); nov = nper // 2

    out, freqs = {}, None
    for cond, _ in CONDS:
        segs = []
        for _, r in tdf.iterrows():
            if not r["valid_window"] or r["condition"] != cond:
                continue
            s, e = int(r["window_start_sample"]), int(r["window_end_sample"])
            if e - s == win:                         # only full-length windows (uniform stack)
                segs.append(data[:, s:e])
        if not segs:
            continue
        arr = np.stack(segs, axis=0)                 # (n_win, n_ch, win)
        psd, freqs = psd_array_welch(arr, sfreq=fs, fmin=FMIN, fmax=FMAX, n_fft=nper,
                                     n_overlap=nov, n_per_seg=nper, window="hamming",
                                     average="mean", verbose=False)
        out[cond] = (psd.mean(axis=(0, 1)), len(segs))   # mean over windows & channels
    return subject, task, out, freqs


def main():
    # subj_psd[(task,cond)][subject] = (sum psd*nwin, sum nwin)  -> window-weighted mean
    acc = defaultdict(lambda: defaultdict(lambda: [None, 0]))
    freqs_ref = None
    fifs = sorted(PRE.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"{len(fifs)} recordings")
    for i, fif in enumerate(fifs, 1):
        try:
            subject, task, out, freqs = recording_psd_by_condition(fif)
        except Exception as exc:
            print(f"  skip {fif.name}: {exc}"); continue
        if freqs is None:
            continue
        freqs_ref = freqs
        for cond, (psd, nw) in out.items():
            slot = acc[(task, cond)][subject]
            slot[0] = psd * nw if slot[0] is None else slot[0] + psd * nw
            slot[1] += nw
        if i % 24 == 0:
            print(f"  {i}/{len(fifs)}")

    freqs = freqs_ref
    # per-subject mean PSD, then per-subject-per-task common-scale normalization
    group = {}   # (task,cond) -> dict(mean_log, sem_log, n)
    for task in TASKS:
        subj_e = {s: v[0] / v[1] for s, v in acc[(task, "easy")].items() if v[1] > 0}
        subj_h = {s: v[0] / v[1] for s, v in acc[(task, "hard")].items() if v[1] > 0}
        subs = sorted(set(subj_e) & set(subj_h), key=E.subject_number)
        norm_e, norm_h = [], []
        for s in subs:
            scale = 0.5 * (subj_e[s].sum() + subj_h[s].sum())   # one scalar per subject (both conds)
            norm_e.append(subj_e[s] / scale)
            norm_h.append(subj_h[s] / scale)
        for cond, mat in (("easy", np.array(norm_e)), ("hard", np.array(norm_h))):
            logm = np.log10(mat)
            group[(task, cond)] = dict(mean=10 ** logm.mean(0),
                                       sem_log=logm.std(0, ddof=1) / np.sqrt(len(subs)),
                                       n=len(subs))

    # ---- plot: 4 tasks (rows) x 2 conditions (cols) ----
    ymin = min(g["mean"].min() for g in group.values())
    ymax = max(g["mean"].max() for g in group.values())
    fig, axes = plt.subplots(4, 2, figsize=(9.5, 12), sharex=True, sharey=True)
    colors = {"easy": "#2c7fb8", "hard": "#d95f0e"}
    for ri, task in enumerate(TASKS):
        for ci, (cond, clabel) in enumerate(CONDS):
            ax = axes[ri, ci]
            g = group[(task, cond)]
            m = g["mean"]
            lo = m * 10 ** (-g["sem_log"]); hi = m * 10 ** (g["sem_log"])
            ax.fill_between(freqs, lo, hi, color=colors[cond], alpha=0.25, lw=0)
            ax.plot(freqs, m, color=colors[cond], lw=1.8)
            # simple log-log aperiodic slope over 2-40 Hz (not peak-removed; descriptive)
            sl = np.polyfit(np.log10(freqs), np.log10(m), 1)[0]
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(FMIN, FMAX); ax.set_ylim(ymin * 0.8, ymax * 1.2)
            ax.set_title(f"{TASK_LABEL[task]} - {clabel}  (n={g['n']})", fontsize=10)
            ax.annotate(f"log-log slope = {sl:.2f}", xy=(0.05, 0.06),
                        xycoords="axes fraction", fontsize=8, color="0.25")
            ax.axvspan(8, 13, color="grey", alpha=0.07, lw=0)      # alpha band marker
            ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.5)
            if ri == 3:
                ax.set_xlabel("Frequency (Hz, log)")
            if ci == 0:
                ax.set_ylabel("Normalized power (a.u., log)")
    fig.suptitle("Subjects-average aperiodic (1/f) EEG spectrum, per task x condition\n"
                 "(per-subject common-scale normalized; geometric mean across subjects; "
                 "shaded +/-1 SEM; grey band = alpha 8-13 Hz)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"\nsaved {OUT_PNG}")
    # print the slopes for the doc
    print("\nlog-log slope (2-40 Hz) per panel:")
    for task in TASKS:
        for cond, clabel in CONDS:
            m = group[(task, cond)]["mean"]
            sl = np.polyfit(np.log10(freqs), np.log10(m), 1)[0]
            print(f"  {task:<9} {clabel:<5} slope={sl:+.3f}  n={group[(task,cond)]['n']}")


if __name__ == "__main__":
    main()
