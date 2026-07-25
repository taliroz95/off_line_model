"""lowbeta_region_scan.py

Decide the channel region for low-beta (13-20 Hz) in the FOOOF cognitive-load analysis.
For each candidate region, compute the PERIODIC (aperiodic-removed) low-beta power per
subject x task x condition (FOOOF flatten over the region's PSD, mean 13-20 Hz), then test
Easy vs High (paired Wilcoxon) per task AND pooled across all task x subject pairs. Rank
regions by how reliably/consistently low-beta separates Easy from High (load/classification
relevance). PSD is computed once per recording (all channels) and subset per candidate.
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
LB = (13.0, 20.0)

CANDIDATES = {
    "global (all)":              None,
    "frontal F-sites":           ["F3", "F1", "Fz", "F2", "F4"],
    "frontal-midline Fz/FCz/Cz": ["Fz", "FCz", "Cz"],
    "fronto-central FC+C mid":   ["FC1", "FCz", "FC2", "C1", "Cz", "C2"],          # SMA-ish, cognitive
    "fronto-central F+FC+C mid": ["Fz", "F1", "F2", "FC1", "FCz", "FC2", "C1", "Cz", "C2"],
    "central-midline C1/Cz/C2":  ["C1", "Cz", "C2"],                              # midline (low motor)
    "central-lateral C3/C4":     ["C3", "C4"],                                    # hand-motor check
    "central C3/C1/Cz/C2/C4":    ["C3", "C1", "Cz", "C2", "C4"],
    "centro-parietal CP/Pz":     ["CP3", "CP1", "CPz", "CP2", "CP4", "Pz"],
}


def fit_flat(freqs, psd):
    fm = FOOOF(peak_width_limits=[1.0, 8.0], max_n_peaks=6, min_peak_height=0.05,
               aperiodic_mode="fixed", verbose=False)
    try:
        fm.fit(np.asarray(freqs, float), np.asarray(psd, float), list(FIT_RANGE))
    except Exception:
        return None
    m = (fm.freqs >= LB[0]) & (fm.freqs < LB[1])
    flat = fm.power_spectrum - fm._ap_fit
    return float(np.mean(flat[m])) if m.any() else np.nan


def main():
    # acc[(region,task,cond)][subject] = [sum_psd*nw, nw]  (region-mean PSD)
    acc = defaultdict(lambda: defaultdict(lambda: [None, 0]))
    freqs_ref = None
    fifs = sorted(A.PRE.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"{len(fifs)} recordings...")
    for i, fif in enumerate(fifs, 1):
        try:
            subject, session, task, stem = E.parse_bids_stem(fif)
            design = E.get_task_design(subject, task)
            raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
            eeg = E.get_channels_by_type(raw, "eeg"); raw.pick(eeg)
            if float(raw.info["sfreq"]) > A.DS:
                raw.resample(A.DS, verbose="ERROR")
            fs = float(raw.info["sfreq"])
            stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
            tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                                      subject, session, task, stem)
            data = raw.get_data() * 1e6
            win = int(round(E.FEATURE_WINDOW_SEC * fs)); nper = int(round(2.0 * fs)); nov = nper // 2
            ridx = {}
            for name, chans in CANDIDATES.items():
                ridx[name] = (list(range(len(eeg))) if chans is None
                              else [eeg.index(c) for c in E._match_channels_case_insensitive(eeg, chans)])
            for cond, _ in A.CONDS:
                segs = [data[:, int(r["window_start_sample"]):int(r["window_end_sample"])]
                        for _, r in tdf.iterrows()
                        if r["valid_window"] and r["condition"] == cond
                        and int(r["window_end_sample"]) - int(r["window_start_sample"]) == win]
                if not segs:
                    continue
                arr = np.stack(segs, 0)
                psd, freqs = psd_array_welch(arr, sfreq=fs, fmin=A.FMIN, fmax=A.FMAX, n_fft=nper,
                                             n_overlap=nov, n_per_seg=nper, window="hamming",
                                             average="mean", verbose=False)
                freqs_ref = freqs
                for name, idx in ridx.items():
                    if not idx:
                        continue
                    rp = psd[:, idx, :].mean(axis=(0, 1))
                    slot = acc[(name, task, cond)][subject]
                    slot[0] = rp * len(segs) if slot[0] is None else slot[0] + rp * len(segs)
                    slot[1] += len(segs)
        except Exception as exc:
            print(f"  skip {fif.name}: {exc}")
        if i % 24 == 0:
            print(f"  {i}/{len(fifs)}")
    freqs = freqs_ref

    # FOOOF low-beta per subject x region x task x cond
    bp = defaultdict(dict)
    for (name, task, cond), subs in acc.items():
        for s, (psum, nw) in subs.items():
            if nw > 0:
                v = fit_flat(freqs, psum / nw)
                if v is not None:
                    bp[(name, task, cond)][s] = v

    print("\n=== low-beta (13-20 Hz, aperiodic-removed) Easy vs High by REGION ===")
    print(f"{'region':<26} | per-task High-Easy delta (p)                              | "
          f"POOLED d  p     dir-consistency")
    ranking = []
    for name in CANDIDATES:
        per_task, pooled_e, pooled_h, signs = [], [], [], []
        for task in A.TASKS:
            e = bp[(name, task, "easy")]; h = bp[(name, task, "hard")]
            subs = sorted(set(e) & set(h), key=E.subject_number)
            ev = np.array([e[s] for s in subs]); hv = np.array([h[s] for s in subs])
            ok = np.isfinite(ev) & np.isfinite(hv); ev, hv = ev[ok], hv[ok]
            d = hv.mean() - ev.mean()
            try:
                p = wilcoxon(ev, hv).pvalue if len(ev) >= 3 and np.any(ev != hv) else np.nan
            except Exception:
                p = np.nan
            per_task.append(f"{task[:3]} {d:+.3f}({p:.2f})")
            pooled_e.extend(ev); pooled_h.extend(hv); signs.append(np.sign(d))
        pe, ph = np.array(pooled_e), np.array(pooled_h)
        pd_ = ph.mean() - pe.mean()
        try:
            pp = wilcoxon(pe, ph).pvalue
        except Exception:
            pp = np.nan
        consist = int(max(np.sum(np.array(signs) > 0), np.sum(np.array(signs) < 0)))  # tasks agreeing on direction
        ranking.append((name, abs(pd_), pp, consist, pd_))
        print(f"{name:<26} | {'  '.join(per_task):<55} | {pd_:+.3f}  {pp:.3f}  {consist}/4")

    print("\nRanked by |pooled effect| (and direction consistency):")
    for name, ad, pp, consist, pd_ in sorted(ranking, key=lambda r: (-r[3], -r[1])):
        print(f"  {name:<26} pooled d={pd_:+.3f}  p={pp:.3f}  consistent {consist}/4")


if __name__ == "__main__":
    main()
