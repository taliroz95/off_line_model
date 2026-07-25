"""fooof_ratio_engagement.py

Extend the regional FOOOF (periodic, 1/f-removed) Easy-vs-High analysis to the derived EEG workload
features: the two theta/alpha ratio versions and the Pope engagement index - so they can sit in the
same FOOOF table as theta/alpha/low-beta.

Periodic band power = mean of the FOOOF-flattened (aperiodic-removed) spectrum over the band, in log10
units (oscillatory power above the 1/f). Per subject x task x condition we FOOOF-fit each region and read:
  theta over frontal (Fz/FCz/Cz), alpha over posterior (Pz/P3/P4/POz/Oz/O1/O2),
  low-beta over fronto-central (FC1/FCz/FC2/C1/Cz/C2),
  and theta/alpha/low-beta over the Pope sites (Cz/Pz/P3/P4/POz) for the engagement index.
Derived per subject x condition (periodic powers linearised as 10**flat where a linear power is needed):
  theta/alpha ratio LOG    = theta_frontal_flat - alpha_posterior_flat            (difference of log powers)
  theta/alpha ratio LINEAR = 10**theta_frontal_flat / 10**alpha_posterior_flat    (ratio of linear powers)
  engagement index         = 10**beta_pope / (10**alpha_pope + 10**theta_pope)    (Pope beta/(alpha+theta))
Paired Wilcoxon Easy vs High per task and pooled over all tasks (both sessions pooled per subject, n=12,
matching the existing regional-FOOOF table). Read-only.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import mne
from mne.time_frequency import psd_array_welch
from scipy.stats import wilcoxon
from fooof import FOOOF

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import aperiodic_1f_plot as A
import extract_eeg_25062026 as E

mne.set_log_level("ERROR")
FIT_RANGE = (2.0, 35.0)
THETA, ALPHA, LOWBETA = E.WORKLOAD_BANDS["theta"], E.WORKLOAD_BANDS["alpha"], E.WORKLOAD_BANDS["low_beta"]
REGION_CH = {
    "frontal":   E.WORKLOAD_FRONTAL_THETA_CHANNELS,
    "posterior": E.WORKLOAD_POSTERIOR_ALPHA_CHANNELS,
    "fc":        ["FC1", "FCz", "FC2", "C1", "Cz", "C2"],
    "pope":      E.WORKLOAD_ENGAGEMENT_CHANNELS,
}
REGION_BANDS = {"frontal": [("theta", THETA)], "posterior": [("alpha", ALPHA)],
                "fc": [("lowbeta", LOWBETA)],
                "pope": [("theta", THETA), ("alpha", ALPHA), ("lowbeta", LOWBETA)]}
UNION = sorted({c for ch in REGION_CH.values() for c in ch})
TASKS = A.TASKS


def recording_region_psd(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    eeg = E.get_channels_by_type(raw, "eeg")
    keep = E._match_channels_case_insensitive(eeg, UNION)
    raw.pick(keep)
    if float(raw.info["sfreq"]) > A.DS:
        raw.resample(A.DS, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    chs = raw.ch_names
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    data = raw.get_data() * 1e6
    win = int(round(E.FEATURE_WINDOW_SEC * fs)); nper = int(round(2.0 * fs)); nov = nper // 2
    ridx = {r: [chs.index(c) for c in E._match_channels_case_insensitive(chs, REGION_CH[r])]
            for r in REGION_CH}
    out, freqs = {}, None
    for cond, _ in A.CONDS:
        segs = [data[:, int(r["window_start_sample"]):int(r["window_end_sample"])]
                for _, r in tdf.iterrows()
                if r["valid_window"] and r["condition"] == cond
                and int(r["window_end_sample"]) - int(r["window_start_sample"]) == win]
        if not segs:
            continue
        arr = np.stack(segs, axis=0)
        psd, freqs = psd_array_welch(arr, sfreq=fs, fmin=A.FMIN, fmax=A.FMAX, n_fft=nper,
                                     n_overlap=nov, n_per_seg=nper, window="hamming",
                                     average="mean", verbose=False)
        for r, idx in ridx.items():
            if idx:
                out[(r, cond)] = (psd[:, idx, :].mean(axis=(0, 1)), len(segs))
    return subject, task, out, freqs


def fit_flat(freqs, psd):
    fm = FOOOF(peak_width_limits=[1.0, 8.0], max_n_peaks=6, min_peak_height=0.05,
               aperiodic_mode="fixed", verbose=False)
    try:
        fm.fit(np.asarray(freqs, float), np.asarray(psd, float), list(FIT_RANGE))
    except Exception:
        return None, None
    return fm.freqs.copy(), (fm.power_spectrum - fm._ap_fit).copy()


def pwilcox(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if d.size < 4 or np.allclose(d, 0):
        return np.nan
    try:
        return float(wilcoxon(d).pvalue)
    except Exception:
        return np.nan


def fmt(p):
    if not np.isfinite(p):
        return "  n/a"
    return (f"{p:.3f}" if p >= 0.001 else "<.001") + ("*" if p < 0.05 else " ")


def main():
    acc = defaultdict(lambda: defaultdict(lambda: [None, 0]))   # (task,region,cond)->subj->[sum,nw]
    freqs_ref = None
    fifs = sorted(A.PRE.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"{len(fifs)} recordings; FOOOF over regions {list(REGION_CH)} ...")
    for i, fif in enumerate(fifs, 1):
        try:
            subject, task, out, freqs = recording_region_psd(fif)
        except Exception as exc:
            print(f"  skip {fif.name}: {exc}"); continue
        if freqs is None:
            continue
        freqs_ref = freqs
        for (r, cond), (psd, nw) in out.items():
            slot = acc[(task, r, cond)][subject]
            slot[0] = psd * nw if slot[0] is None else slot[0] + psd * nw
            slot[1] += nw
        if i % 24 == 0:
            print(f"  {i}/{len(fifs)}")
    freqs = freqs_ref

    # periodic band power per subject: bp[(task, region, band, cond)][subj]
    bp = defaultdict(dict)
    for (task, r, cond), subs in acc.items():
        for s, (psum, nw) in subs.items():
            if nw <= 0:
                continue
            ff, flat = fit_flat(freqs, psum / nw)
            if ff is None:
                continue
            for band, (lo, hi) in REGION_BANDS[r]:
                m = (ff >= lo) & (ff < hi)
                bp[(task, r, band, cond)][s] = float(np.mean(flat[m])) if m.any() else np.nan

    # build per-subject features per (task, cond)
    def feat_dict(task, cond):
        out = {}
        subs = (set(bp[(task, "frontal", "theta", cond)]) & set(bp[(task, "posterior", "alpha", cond)])
                & set(bp[(task, "fc", "lowbeta", cond)]) & set(bp[(task, "pope", "theta", cond)])
                & set(bp[(task, "pope", "alpha", cond)]) & set(bp[(task, "pope", "lowbeta", cond)]))
        for s in subs:
            tf = bp[(task, "frontal", "theta", cond)][s]
            ap = bp[(task, "posterior", "alpha", cond)][s]
            lb = bp[(task, "fc", "lowbeta", cond)][s]
            tp, apo, bpo = (bp[(task, "pope", "theta", cond)][s], bp[(task, "pope", "alpha", cond)][s],
                            bp[(task, "pope", "lowbeta", cond)][s])
            out[s] = {
                "theta (frontal)": tf, "alpha (posterior)": ap, "low-beta (fronto-central)": lb,
                "theta/alpha LINEAR": (10 ** tf) / (10 ** ap),
                "theta/alpha LOG": tf - ap,
                "engagement index": (10 ** bpo) / (10 ** apo + 10 ** tp),
            }
        return out

    FEATS = ["theta (frontal)", "alpha (posterior)", "low-beta (fronto-central)",
             "theta/alpha LINEAR", "theta/alpha LOG", "engagement index"]
    perdiff = defaultdict(lambda: defaultdict(list))   # feat -> task -> [High-Easy per subject]
    for task in TASKS:
        fe, fh = feat_dict(task, "easy"), feat_dict(task, "hard")
        for s in sorted(set(fe) & set(fh), key=E.subject_number):
            for f in FEATS:
                perdiff[f][task].append(fh[s][f] - fe[s][f])

    print(f"\n{'='*104}")
    print("FOOOF PERIODIC (1/f-removed) - Wilcoxon p (paired High-Easy); * = p<0.05; "
          "both sessions pooled per subject")
    print(f"{'='*104}")
    print(f"{'EEG feature (periodic)':<30}{'color':>9}{'n-back':>9}{'rotation':>9}{'switch':>9}"
          f"{'ALL':>9}{'  dir(ALL)':>12}")
    for f in FEATS:
        cells, pooled = [], []
        for task in TASKS:
            d = perdiff[f][task]; pooled += d
            cells.append(pwilcox(d))
        p_all = pwilcox(pooled)
        dirn = f"{np.nanmean(pooled):+.4f}"
        order = {"color": 0, "n-back": 1, "nback": 1, "rotation": 2, "switch": 3}
        c = {t: cells[i] for i, t in enumerate(TASKS)}
        print(f"{f:<30}{fmt(c.get('color', np.nan)):>9}"
              f"{fmt(c.get('n-back', c.get('nback', np.nan))):>9}"
              f"{fmt(c.get('rotation', np.nan)):>9}{fmt(c.get('switch', np.nan)):>9}"
              f"{fmt(p_all):>9}{dirn:>12}")
    print(f"{'='*104}\nn=12 subjects (both sessions pooled); ALL = pooled 12 x 4 = 48 paired diffs.")


if __name__ == "__main__":
    main()
