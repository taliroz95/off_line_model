"""erp_stim.py

Stimulus-locked event-related potentials (ERPs), Easy vs High load, per task. For each test stimulus
an epoch -200 -> +800 ms is taken, baseline-corrected to the -200 -> 0 ms pre-stimulus period, and
averaged separately for Easy and High blocks. Group waveform = each subject's mean ERP, then the mean
across the 12 subjects with a shaded BETWEEN-SUBJECT SEM (SD across subjects / sqrt(N)).

Regions: centro-parietal (P300) = Pz/CPz/CP1/CP2/P1/P2; frontal-midline = Fz/FCz/Cz.
Hypothesis: High load -> reduced/delayed P300. NON-DESTRUCTIVE.

Caveat: preprocessing high-pass is 0.5 Hz, fine for mid-latency components (P2/N2/P300); the slowest
components (CNV/LPP) would need a 0.1 Hz re-preprocess.

Usage: python erp_stim.py [smoke|all]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DS = 300
TMIN, TMAX = 0.2, 0.8      # seconds before / after stimulus
REGIONS = {"centro-parietal (P300)": ["Pz", "CPz", "CP1", "CP2", "P1", "P2"],
           "frontal-midline": ["Fz", "FCz", "Cz"]}
TASKS = ["color", "nback", "rotation", "switch"]
TDISP = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
EASY_C, HIGH_C = "#2C6FB5", "#E07B2A"


def process(fif):
    """returns {(task, region, cond): region-ERP waveform}, plus the shared time vector."""
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"]); chs = raw.ch_names
    data = raw.get_data() * 1e6
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    pre, post = int(round(TMIN * fs)), int(round(TMAX * fs))
    times = np.arange(-pre, post) / fs
    y = tdf["y"].to_numpy(int); starts = tdf["window_start_sample"].to_numpy(int)
    ridx = {r: [chs.index(c) for c in E._match_channels_case_insensitive(chs, ch)]
            for r, ch in REGIONS.items()}

    epochs = {(r, c): [] for r in REGIONS for c in (0, 1)}
    for s, cond in zip(starts, y):
        a, b = s - pre, s + post
        if a < 0 or b > data.shape[1]:
            continue
        seg = data[:, a:b]
        seg = seg - seg[:, :pre].mean(axis=1, keepdims=True)     # baseline -200..0
        for r, idx in ridx.items():
            if idx:
                epochs[(r, cond)].append(seg[idx].mean(0))
    out = {}
    for (r, c), lst in epochs.items():
        if lst:
            out[(task, r, c)] = np.mean(lst, axis=0)
    return out, times, subject


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if mode == "smoke":
        fifs = [f for f in fifs if "task-nback" in f.name][:3]
    print(f"[{mode}] {len(fifs)} recordings")
    # accumulate per (subject, task, region, cond)
    acc = {}; times = None
    for i, fif in enumerate(fifs, 1):
        try:
            out, tv, subj = process(fif)
        except Exception as exc:
            print(f"  WARN {fif.name}: {exc}"); continue
        times = tv
        for (task, r, c), wav in out.items():
            acc.setdefault((subj, task, r, c), []).append(wav)
        if i % 12 == 0:
            print(f"  ... {i}/{len(fifs)}")
    # per-subject mean, then group mean + between-subject SEM
    subj_mean = {k: np.mean(v, axis=0) for k, v in acc.items()}
    np.savez_compressed(HERE / "_erp_data.npz", times=times,
                        keys=np.array(list(subj_mean.keys()), dtype=object),
                        vals=np.array(list(subj_mean.values())))
    if mode == "smoke":
        print("smoke ok; subjects x conditions collected:", len(subj_mean)); return

    for region in REGIONS:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
        for ax, task in zip(axes.ravel(), TASKS):
            for c, col, lab in ((0, EASY_C, "Easy"), (1, HIGH_C, "High")):
                subs = [subj_mean[k] for k in subj_mean if k[1] == task and k[2] == region and k[3] == c]
                if len(subs) < 2:
                    continue
                M = np.vstack(subs); m = M.mean(0); sem = M.std(0, ddof=1) / np.sqrt(len(subs))
                ax.plot(times * 1000, m, color=col, lw=2, label=f"{lab} (n={len(subs)})")
                ax.fill_between(times * 1000, m - sem, m + sem, color=col, alpha=0.25, lw=0)
            ax.axvline(0, color="0.5", lw=0.8); ax.axhline(0, color="0.5", lw=0.6)
            ax.set_title(TDISP[task], fontsize=12, fontweight="bold")
            ax.grid(alpha=0.2); ax.legend(fontsize=8, loc="upper right")
        for ax in axes[1]:
            ax.set_xlabel("Time from stimulus (ms)", fontsize=11)
        for ax in axes[:, 0]:
            ax.set_ylabel("Amplitude (uV)", fontsize=11)
        fig.suptitle(f"Stimulus-locked ERP by task - {region} (shaded = +/-1 between-subject SEM)",
                     fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fn = "_erp_parietal.png" if "parietal" in region else "_erp_frontal.png"
        fig.savefig(HERE / fn, dpi=180); plt.close(fig)
        print(f"saved {fn}")
    print("done.")


if __name__ == "__main__":
    main()
