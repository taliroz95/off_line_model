"""fooof_regional.py

Like fooof_decomposition.py, but each oscillation band is computed over ONLY the channels
that define its canonical cognitive-load (workload) feature:
  theta    -> frontal-midline Fz/FCz/Cz        (workload_frontal_theta_power)
  alpha    -> posterior Pz/P3/P4/POz/Oz/O1/O2   (workload_posterior_alpha_power)
  low-beta -> all 62 channels (global)          (workload_low_beta_power)

For each task x band: the region's PSD is FOOOF-parameterized per subject x condition, the
aperiodic 1/f is removed, and the group-mean flattened (periodic) spectrum is plotted for
Easy vs High (4 tasks x 3 bands = 12 panels). Per-band oscillatory power (mean flattened over
the band) is compared Easy vs High with a paired Wilcoxon (n=12). Additive to section 45;
the whole-head section 45.1/45.2 is unchanged.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import mne
from mne.time_frequency import psd_array_welch
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fooof import FOOOF

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import aperiodic_1f_plot as A
import extract_eeg_25062026 as E

mne.set_log_level("ERROR")
FIT_RANGE = (2.0, 35.0)
TASK_LABEL = A.TASK_LABEL
OUT_PNG = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_fooof_regional_12panel.png")

# (band, channel list or None=all, (lo,hi), region label, highlight colour)
REGIONS = [
    ("theta", E.WORKLOAD_FRONTAL_THETA_CHANNELS, E.WORKLOAD_BANDS["theta"],
     "frontal (Fz/FCz/Cz)", "#41ab5d"),
    ("alpha", E.WORKLOAD_POSTERIOR_ALPHA_CHANNELS, E.WORKLOAD_BANDS["alpha"],
     "posterior (Pz/P3/P4/POz/Oz/O1/O2)", "#969696"),
    ("low-beta", ["FC1", "FCz", "FC2", "C1", "Cz", "C2"], E.WORKLOAD_BANDS["low_beta"],
     "fronto-central (FC1/FCz/FC2/C1/Cz/C2)", "#807dba"),
]


def recording_region_psd(fif):
    """Return {(band,cond): (region_mean_psd, n_windows)} and the freq axis for one recording."""
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    eeg = E.get_channels_by_type(raw, "eeg")
    raw.pick(eeg)
    if float(raw.info["sfreq"]) > A.DS:
        raw.resample(A.DS, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    data = raw.get_data() * 1e6
    win = int(round(E.FEATURE_WINDOW_SEC * fs)); nper = int(round(2.0 * fs)); nov = nper // 2

    region_idx = {}
    for band, chans, _, _, _ in REGIONS:
        if chans is None:
            region_idx[band] = list(range(len(eeg)))
        else:
            matched = E._match_channels_case_insensitive(eeg, chans)
            region_idx[band] = [eeg.index(c) for c in matched]

    out, freqs = {}, None
    for cond, _ in A.CONDS:
        segs = [data[:, int(r["window_start_sample"]):int(r["window_end_sample"])]
                for _, r in tdf.iterrows()
                if r["valid_window"] and r["condition"] == cond
                and int(r["window_end_sample"]) - int(r["window_start_sample"]) == win]
        if not segs:
            continue
        arr = np.stack(segs, axis=0)                      # (nwin, n_ch, win)
        psd, freqs = psd_array_welch(arr, sfreq=fs, fmin=A.FMIN, fmax=A.FMAX, n_fft=nper,
                                     n_overlap=nov, n_per_seg=nper, window="hamming",
                                     average="mean", verbose=False)
        for band, idx in region_idx.items():
            if idx:
                out[(band, cond)] = (psd[:, idx, :].mean(axis=(0, 1)), len(segs))
    return subject, task, out, freqs


def fit_flat(freqs, psd):
    fm = FOOOF(peak_width_limits=[1.0, 8.0], max_n_peaks=6, min_peak_height=0.05,
               aperiodic_mode="fixed", verbose=False)
    try:
        fm.fit(np.asarray(freqs, float), np.asarray(psd, float), list(FIT_RANGE))
    except Exception:
        return None, None
    return fm.freqs.copy(), (fm.power_spectrum - fm._ap_fit).copy()


def main():
    acc = defaultdict(lambda: defaultdict(lambda: [None, 0]))   # (task,band,cond)->subj->[sum,nw]
    freqs_ref = None
    fifs = sorted(A.PRE.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"{len(fifs)} recordings...")
    for i, fif in enumerate(fifs, 1):
        try:
            subject, task, out, freqs = recording_region_psd(fif)
        except Exception as exc:
            print(f"  skip {fif.name}: {exc}"); continue
        if freqs is None:
            continue
        freqs_ref = freqs
        for (band, cond), (psd, nw) in out.items():
            slot = acc[(task, band, cond)][subject]
            slot[0] = psd * nw if slot[0] is None else slot[0] + psd * nw
            slot[1] += nw
        if i % 24 == 0:
            print(f"  {i}/{len(fifs)}")
    freqs = freqs_ref

    # FOOOF flatten per subject x task x band x cond
    flats = defaultdict(dict)   # (task,band,cond) -> {subject: flat}
    bandpow = defaultdict(dict)  # (task,band,cond) -> {subject: mean flat in band}
    fit_freqs = None
    for (task, band, cond), subs in acc.items():
        lo, hi = dict((r[0], r[2]) for r in REGIONS)[band]
        for s, (psum, nw) in subs.items():
            if nw <= 0:
                continue
            ff, flat = fit_flat(freqs, psum / nw)
            if ff is None:
                continue
            fit_freqs = ff
            flats[(task, band, cond)][s] = flat
            m = (ff >= lo) & (ff < hi)
            bandpow[(task, band, cond)][s] = float(np.mean(flat[m])) if m.any() else np.nan

    # stats
    import json
    results = {}
    print("\n=== REGIONAL oscillatory power (canonical channels), Easy vs High ===")
    for task in A.TASKS:
        for band, _, _, region, _ in REGIONS:
            e = bandpow[(task, band, "easy")]; h = bandpow[(task, band, "hard")]
            subs = sorted(set(e) & set(h), key=E.subject_number)
            ev = np.array([e[s] for s in subs]); hv = np.array([h[s] for s in subs])
            ok = np.isfinite(ev) & np.isfinite(hv); ev, hv = ev[ok], hv[ok]
            p = np.nan
            if len(ev) >= 3 and np.any(ev != hv):
                try:
                    p = wilcoxon(ev, hv).pvalue
                except Exception:
                    p = np.nan
            results[f"{task}|{band}"] = {"easy": float(ev.mean()), "high": float(hv.mean()),
                                         "delta": float(hv.mean() - ev.mean()),
                                         "n": int(len(ev)), "p": float(p), "region": region}
            arrow = "UP" if hv.mean() > ev.mean() else "DOWN"
            print(f"  {task:<9} {band:<8} [{region:<34}] "
                  f"Easy {ev.mean():+.3f} High {hv.mean():+.3f} d {hv.mean()-ev.mean():+.3f} "
                  f"({arrow}) p={p:.3f}")
    Path("_fooof_regional_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ---- 4 tasks (rows) x 3 bands (cols) figure ----
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 13), sharex=True, sharey=True)
    cc = {"easy": "#2c7fb8", "hard": "#d95f0e"}
    for ri, task in enumerate(A.TASKS):
        for ci, (band, _, (lo, hi), region, col) in enumerate(REGIONS):
            ax = axes[ri, ci]
            for cond, clabel in (("easy", "Easy"), ("hard", "High")):
                subs = flats[(task, band, cond)]
                if not subs:
                    continue
                M = np.vstack([subs[s] for s in subs])
                m = M.mean(0); sem = M.std(0, ddof=1) / np.sqrt(len(subs))
                ax.fill_between(fit_freqs, m - sem, m + sem, color=cc[cond], alpha=0.20, lw=0)
                ax.plot(fit_freqs, m, color=cc[cond], lw=1.8, label=f"{clabel} (n={len(subs)})")
            ax.axvspan(lo, hi, color=col, alpha=0.16, lw=0)
            ax.axhline(0, color="0.4", lw=0.8, ls="--")
            ax.set_xlim(*FIT_RANGE)
            ax.grid(True, ls=":", lw=0.4, alpha=0.5)
            if ri == 0:
                ax.set_title(f"{band}\n{region}", fontsize=9)
            if ci == 0:
                ax.set_ylabel(f"{TASK_LABEL[task]}\noscillatory power\nabove 1/f (log10)", fontsize=9)
            if ri == 3:
                ax.set_xlabel("Frequency (Hz)")
            if ri == 0 and ci == 2:
                ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Periodic (aperiodic-removed) spectra over each band's CANONICAL channels: "
                 "Easy vs High\nrows = task, cols = band/region; group mean of 12 subjects, "
                 "+/-1 SEM; shaded = the band", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"\nsaved {OUT_PNG}\nsaved _fooof_regional_results.json")


if __name__ == "__main__":
    main()
