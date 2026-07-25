"""pac_block.py

Block-level phase-amplitude coupling (PAC): does frontal-midline THETA PHASE couple to parietal
LOW-BETA AMPLITUDE more under high cognitive load? Tort Modulation Index with SURROGATE z-scoring
(the surrogate step is essential - raw MI is biased). Computed per block (blocks last ~48-95 s ->
hundreds of theta cycles -> a stable MI), then Easy vs High compared per subject (Wilcoxon).

Phase  = frontal-midline theta 4-8 Hz over Fz/FCz/Cz (region-mean signal, Butterworth + Hilbert angle).
Amp    = parietal low-beta 13-20 Hz over Pz/P3/P4/POz/Oz/O1/O2 (region-mean signal, Hilbert envelope).
Config at top allows swapping the amplitude band/region (high-beta, gamma later) without code changes.
EEG downsampled to 300 Hz (theta+beta well under Nyquist). NON-DESTRUCTIVE.

Usage: python pac_block.py [smoke|all]
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DS = 300
PHASE_BAND = (4.0, 8.0)
AMP_BAND = (13.0, 20.0)                     # parietal low-beta (swap to (20,30)/(30,45) later)
PHASE_CH = E.WORKLOAD_FRONTAL_THETA_CHANNELS       # Fz/FCz/Cz
AMP_CH = E.WORKLOAD_POSTERIOR_ALPHA_CHANNELS       # Pz/P3/P4/POz/Oz/O1/O2
N_BINS = 18
N_SURR = 200
TASKS = ["color", "nback", "rotation", "switch"]
TDISP = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
rng = np.random.default_rng(0)


def bp(sig, fs, lo, hi):
    b, a = butter(4, np.array([lo, hi]) / (fs / 2.0), btype="bandpass")
    return filtfilt(b, a, sig)


def tort_mi(phase, amp, nbins=N_BINS):
    edges = np.linspace(-np.pi, np.pi, nbins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, nbins - 1)
    m = np.array([amp[idx == b].mean() if np.any(idx == b) else 0.0 for b in range(nbins)])
    s = m.sum()
    if s <= 0:
        return np.nan
    p = m / s
    h = -np.sum(p * np.log(p + 1e-12))
    return (np.log(nbins) - h) / np.log(nbins)


def pac_z(phase, amp):
    """surrogate-normalized MI: (MI - mean_surr)/std_surr, surrogates = circular shifts of amp."""
    mi = tort_mi(phase, amp)
    if not np.isfinite(mi):
        return np.nan
    n = len(amp)
    surr = np.empty(N_SURR)
    for i in range(N_SURR):
        shift = rng.integers(int(0.1 * n), int(0.9 * n))
        surr[i] = tort_mi(phase, np.roll(amp, shift))
    sd = np.nanstd(surr)
    return float((mi - np.nanmean(surr)) / sd) if sd > 0 else np.nan


def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task); label = E.make_file_label(subject, session, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"]); chs = raw.ch_names
    pidx = [chs.index(c) for c in E._match_channels_case_insensitive(chs, PHASE_CH)]
    aidx = [chs.index(c) for c in E._match_channels_case_insensitive(chs, AMP_CH)]
    data = raw.get_data() * 1e6
    ph_sig = data[pidx].mean(0); am_sig = data[aidx].mean(0)
    phase = np.angle(hilbert(bp(ph_sig, fs, *PHASE_BAND)))
    amp = np.abs(hilbert(bp(am_sig, fs, *AMP_BAND)))

    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    rows = []
    for b, g in tdf.groupby("block"):
        s = int(g["window_start_sample"].min()); e = int(g["window_end_sample"].max())
        if e - s < int(3 * fs):        # need at least a few seconds
            continue
        z = pac_z(phase[s:e], amp[s:e])
        rows.append({"subject": subject, "session": session, "task": task, "label": label,
                     "block": int(b), "y": int(round(g["y"].mean())), "pac_z": z})
    return pd.DataFrame(rows)


def main():
    global AMP_BAND
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    band = sys.argv[2] if len(sys.argv) > 2 else "lowbeta"
    BANDS = {"lowbeta": (13.0, 20.0), "highbeta": (20.0, 30.0), "lowgamma": (30.0, 40.0)}
    AMP_BAND = BANDS.get(band, AMP_BAND)
    sfx = f"_{band}"
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if mode == "smoke":
        fifs = [f for f in fifs if "task-nback" in f.name][:2]
    print(f"[{mode}/{band}] {len(fifs)} recordings | phase {PHASE_BAND} {PHASE_CH} -> amp {AMP_BAND} {AMP_CH}")
    frames = []
    for i, fif in enumerate(fifs, 1):
        try:
            frames.append(process(fif))
        except Exception as exc:
            print(f"  WARN {fif.name}: {exc}")
        if i % 12 == 0:
            print(f"  ... {i}/{len(fifs)}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(HERE / f"_pac_block{sfx}_trials.csv", index=False)
    if mode == "smoke":
        print(df.to_string(index=False)); return

    # per-subject Easy vs High, Wilcoxon per task + overall
    summ = {}
    for t in TASKS + ["ALL"]:
        sub = df if t == "ALL" else df[df.task == t]
        g = sub.dropna(subset=["pac_z"]).groupby(["subject", "y"])["pac_z"].mean().unstack("y")
        diff = (g[1] - g[0]).dropna()
        p = float(wilcoxon(diff)[1]) if len(diff) > 1 else float("nan")
        summ[t] = {"easy": round(float(g[0].mean()), 3), "high": round(float(g[1].mean()), 3),
                   "high_minus_easy": round(float(diff.mean()), 3), "n": int(len(diff)),
                   "n_pos": int((diff > 0).sum()), "wilcoxon_p": round(p, 4)}
    (HERE / f"_pac_block{sfx}_results.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"\n=== frontal-theta -> parietal {band} PAC (surrogate-z), Easy vs High ===")
    for t in TASKS + ["ALL"]:
        s = summ[t]
        print(f"  {t:9} easy={s['easy']:.3f} high={s['high']:.3f}  High-Easy={s['high_minus_easy']:+.3f}"
              f"  (p={s['wilcoxon_p']:.3f}, {s['n_pos']}/{s['n']} up)")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.arange(len(TASKS))
    for k, (col, c, lab) in enumerate([(0, "#2C6FB5", "Easy"), (1, "#E07B2A", "High")]):
        vals, errs = [], []
        for t in TASKS:
            sub = df[df.task == t].dropna(subset=["pac_z"])
            gg = sub.groupby(["subject", "y"])["pac_z"].mean().unstack("y")
            v = gg[col].dropna()
            vals.append(v.mean()); errs.append(v.std(ddof=1) / np.sqrt(len(v)))
        ax.bar(x + (k - 0.5) * 0.4, vals, 0.4, yerr=errs, capsize=4, color=c, label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([TDISP[t] for t in TASKS])
    ax.set_ylabel("Surrogate-normalized PAC (z)")
    ax.set_title(f"Frontal-theta phase -> parietal {band} amplitude coupling, by task")
    ax.legend()
    fig.tight_layout(); fig.savefig(HERE / f"_pac_block{sfx}.png", dpi=180)
    print(f"saved _pac_block{sfx}_results.json + _pac_block{sfx}.png")


if __name__ == "__main__":
    main()
