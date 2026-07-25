"""extract_fooof_8s.py

FOOOF (spectral parameterization) features per 8 s window, per recording (NON-DESTRUCTIVE; new folder
features_fooof_25062026). Five features per window:
  fooof_periodic_theta_frontal     - periodic (1/f-removed) 4-8 Hz power over Fz/FCz/Cz
  fooof_periodic_alpha_posterior   - periodic 8-13 Hz over Pz/P3/P4/POz/Oz/O1/O2
  fooof_periodic_lowbeta_fc        - periodic 13-20 Hz over FC1/FCz/FC2/C1/Cz/C2
  fooof_aperiodic_exponent         - global aperiodic exponent (all-channel-mean spectrum)
  fooof_aperiodic_offset           - global aperiodic offset
Per window: Welch PSD over all EEG channels (8 s window, 2 s Hamming sub-segments, 50% overlap), then
FOOOF-fit (2-35 Hz, fixed aperiodic) the all-channel mean (-> aperiodic) and each region mean
(-> periodic band power = mean of the flattened spectrum over the band). No baseline correction
(periodic power is already 1/f-relative; aperiodic is broadly subject-comparable). Saves one CSV per
recording with the standard meta columns so the decoder can use it like any feature set.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from mne.time_frequency import psd_array_welch
from fooof import FOOOF

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

OUT = E.OUTPUT_ROOT / "features_fooof_25062026"
DS = 300
FMIN, FMAX = 1.0, 45.0
FIT_RANGE = (2.0, 35.0)
THETA, ALPHA, LOWBETA = E.WORKLOAD_BANDS["theta"], E.WORKLOAD_BANDS["alpha"], E.WORKLOAD_BANDS["low_beta"]
REGIONS = {"theta_frontal": (E.WORKLOAD_FRONTAL_THETA_CHANNELS, THETA),
           "alpha_posterior": (E.WORKLOAD_POSTERIOR_ALPHA_CHANNELS, ALPHA),
           "lowbeta_fc": (["FC1", "FCz", "FC2", "C1", "Cz", "C2"], LOWBETA)}
COLS = ["fooof_periodic_theta_frontal", "fooof_periodic_alpha_posterior", "fooof_periodic_lowbeta_fc",
        "fooof_aperiodic_exponent", "fooof_aperiodic_offset"]
META = ["subject", "session", "task", "label", "block", "condition", "y"]


def _fooof():
    return FOOOF(peak_width_limits=[1.0, 8.0], max_n_peaks=6, min_peak_height=0.05,
                 aperiodic_mode="fixed", verbose=False)


def periodic_band(freqs, psd, band):
    fm = _fooof()
    try:
        fm.fit(freqs, psd, list(FIT_RANGE))
    except Exception:
        return np.nan
    flat = fm.power_spectrum - fm._ap_fit
    m = (fm.freqs >= band[0]) & (fm.freqs < band[1])
    return float(np.mean(flat[m])) if m.any() else np.nan


def aperiodic(freqs, psd):
    fm = _fooof()
    try:
        fm.fit(freqs, psd, list(FIT_RANGE))
        off, exp = float(fm.aperiodic_params_[0]), float(fm.aperiodic_params_[-1])
        return exp, off
    except Exception:
        return np.nan, np.nan


def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    label = E.make_file_label(subject, session, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    eeg = E.get_channels_by_type(raw, "eeg")
    raw.pick(eeg)
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"]); chs = raw.ch_names
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    data = raw.get_data() * 1e6
    nper = int(round(2.0 * fs)); nov = nper // 2
    ridx = {r: [chs.index(c) for c in E._match_channels_case_insensitive(chs, ch)]
            for r, (ch, _) in REGIONS.items()}

    rows = []
    for _, r in tdf.iterrows():
        rec = {c: np.nan for c in COLS}
        if r["valid_window"]:
            seg = data[:, int(r["window_start_sample"]):int(r["window_end_sample"])]
            if seg.shape[1] >= nper:
                psd, freqs = psd_array_welch(seg, sfreq=fs, fmin=FMIN, fmax=FMAX, n_fft=nper,
                                             n_overlap=nov, n_per_seg=nper, window="hamming",
                                             average="mean", verbose=False)
                rec["fooof_periodic_theta_frontal"] = periodic_band(freqs, psd[ridx["theta_frontal"]].mean(0), THETA)
                rec["fooof_periodic_alpha_posterior"] = periodic_band(freqs, psd[ridx["alpha_posterior"]].mean(0), ALPHA)
                rec["fooof_periodic_lowbeta_fc"] = periodic_band(freqs, psd[ridx["lowbeta_fc"]].mean(0), LOWBETA)
                exp, off = aperiodic(freqs, psd.mean(0))
                rec["fooof_aperiodic_exponent"] = exp
                rec["fooof_aperiodic_offset"] = off
        rows.append(rec)

    feat = pd.DataFrame(rows, columns=COLS)
    meta = pd.DataFrame({"subject": tdf["subject"].to_numpy(), "session": tdf["session"].to_numpy(),
                         "task": tdf["task"].to_numpy(), "label": label,
                         "block": tdf["block"].to_numpy(), "condition": tdf["condition"].to_numpy(),
                         "y": tdf["y"].to_numpy()})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([meta, feat], axis=1).to_csv(OUT / f"{label}_fooof.csv", index=False)
    print(f"  {label}: {len(feat)} windows, "
          f"{int(feat['fooof_periodic_alpha_posterior'].notna().sum())} valid FOOOF")


def main():
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"FOOOF-per-8s over {len(fifs)} recordings -> {OUT.name}")
    for i, fif in enumerate(fifs, 1):
        try:
            process(fif)
        except Exception as exc:
            print(f"  WARNING {fif.name}: {exc}")
        if i % 12 == 0:
            print(f"  --- {i}/{len(fifs)} ---")
    print("done.")


if __name__ == "__main__":
    main()
