"""Analysis pipeline for the preprocessed multimodal CogLoad FIF files.

This script is meant to run AFTER the preprocessing pipeline we built together.
It does NOT repeat preprocessing, filtering, interpolation, referencing, or ICA.
It reads the saved task-only multimodal FIF files:

    <stem>_desc-preprocessed_eeg.fif

Each saved FIF is expected to contain:
    - ICA-cleaned EEG channels
    - retained filtered ECG channel
    - retained filtered GSR channel
    - filtered Respiration channel
    - annotations including stimulus triggers

Analysis goal
-------------
For each run/task:
    1. Read stimulus annotations from the preprocessed FIF.
    2. Build test-trial block structure according to the task and subject group.
    3. Extract the same feature families as the old analysis code:
         EEG: theta/alpha/beta bandpower per EEG channel, with old placeholder
              features retained as NaN and later dropped.
         ECG: RR/HR and LF/HF features, with old placeholder features retained
              as NaN and later dropped.
         GSR: SCL/SCR features, with old placeholder features retained as NaN.
         Respiration: rate/amplitude features, with old placeholder features retained as NaN.
    4. Train SVMs on ALL trials from the first two test blocks.
    5. Test on EACH trial from all later blocks.

Important design choices
------------------------
- Uses stimulus triggers from the CURRENT preprocessed FIF annotations.
- Does not use old HDF5 trigger indices.
- Does not assume fixed continuous old n-back-only block indexing.
- Avoids using windows that cross MNE concatenation boundaries when possible.
- Fits feature dropping / scaling using training-block information, while also
  dropping columns that contain NaNs anywhere so every trial can be predicted.

Outputs
-------
For each run, saved under ANALYSIS_OUTPUT_ROOT/sub-XXX/ses-X/eeg/<run_stem>_analysis/:
    - trial_metadata.csv
    - features_eeg_raw.csv
    - features_physio_raw.csv
    - predictions.csv
    - run_summary.csv
    - block_summary.csv
    - feature_report.json

Across all runs:
    - all_predictions.csv
    - all_run_summary.csv
    - all_block_summary.csv
"""

import json
import os
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# =============================================================================
# USER PATHS
# =============================================================================
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\preprocessed_data")
ANALYSIS_OUTPUT_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\analysis_from_preprocessed")

# Same feature-window duration used in the old analysis functions.
FEATURE_WINDOW_SEC = 8.0

# Minimum usable trial-window duration. Trials shorter than this are kept, but
# their features will be NaN and later dropped/reported where relevant.
MIN_FEATURE_WINDOW_SEC = 1.0

# Low-variance thresholds copied from the old code.
EEG_LOWVAR_THRESHOLD = 0.1
PHYSIO_LOWVAR_THRESHOLD = 0.01

RANDOM_STATE = 2

# =============================================================================
# TASK DESIGN
# =============================================================================
EASY = "easy"
HARD = "hard"
DEFAULT_8_BLOCK_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD, HARD, EASY]
EARLY_COLOR_6_BLOCK_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD]


def parse_bids_stem(path: Path):
    """Extract subject, session, task, and run stem from a preprocessed FIF path.

    This version parses the FILENAME first. This prevents a bug where the full
    filename, e.g. 'sub-001_ses-a_task-color_run-01_desc-preprocessed_eeg.fif',
    is accidentally treated as the subject label instead of only 'sub-001'.
    """
    path = Path(path)
    name = path.name

    if name.endswith("_desc-preprocessed_eeg.fif"):
        stem = name[: -len("_desc-preprocessed_eeg.fif")]
    elif name.endswith(".fif"):
        stem = name[:-4]
    else:
        stem = path.stem

    # Expected stem example:
    # sub-001_ses-a_task-color_run-01
    m = re.search(
        r"(?P<subject>sub-\d+)_"
        r"(?P<session>ses-[A-Za-z0-9]+)_"
        r"task-(?P<task>[^_]+)_"
        r"run-(?P<run>[^_]+)",
        stem,
    )

    if m is not None:
        subject = m.group("subject")
        session = m.group("session")
        task = m.group("task").lower()
        return subject, session, task, stem

    # Fallback for unusual paths: search parent directories first, not the filename.
    subject = None
    session = None
    task = None

    for part in path.parent.parts:
        if re.fullmatch(r"sub-\d+", part):
            subject = part
        elif re.fullmatch(r"ses-[A-Za-z0-9]+", part):
            session = part

    m_task = re.search(r"_task-([^_]+)", stem)
    if m_task:
        task = m_task.group(1).lower()

    if subject is None:
        m_sub = re.search(r"(sub-\d+)", stem)
        subject = m_sub.group(1) if m_sub else None

    if session is None:
        m_ses = re.search(r"(ses-[A-Za-z0-9]+)", stem)
        session = m_ses.group(1) if m_ses else None

    if subject is None or session is None or task is None:
        raise ValueError(
            f"Could not infer subject/session/task from path: {path}\n"
            f"Parsed subject={subject}, session={session}, task={task}, stem={stem}"
        )

    return subject, session, task, stem


def subject_number(subject: str) -> int:
    """Parse labels like sub-001 into integer 1.

    Robust to accidentally receiving a longer filename/string that contains
    a subject label, e.g. 'sub-001_ses-a_task-color...'.
    """
    m = re.search(r"sub-(\d+)", str(subject))
    if m is None:
        raise ValueError(f"Unexpected subject label: {subject}")
    return int(m.group(1))


def get_task_design(subject: str, task: str):
    """Return task design for the TEST trials represented in preprocessed data.

    The preprocessing pipeline extracts the real task/test blocks and removes
    training intervals. Still, this function also stores the original number of
    training trials so the script can recover if a file unexpectedly contains
    training stimuli.

    Subject grouping follows the preprocessing code used earlier:
        sub-001 to sub-003: early color version = 6 blocks x 20 trials.
        sub-004 onward: color version = 8 blocks x 16 trials.
    """
    subj_num = subject_number(subject)
    task = task.lower()

    if task == "switch":
        return {
            "task": task,
            "training_trials": 24,
            "n_blocks": 8,
            "trials_per_block": 40,
            "block_order": DEFAULT_8_BLOCK_ORDER,
        }

    if task == "nback":
        return {
            "task": task,
            "training_trials": 22,
            "n_blocks": 8,
            "trials_per_block": 40,
            "block_order": DEFAULT_8_BLOCK_ORDER,
        }

    if task == "rotation":
        return {
            "task": task,
            "training_trials": 12,
            "n_blocks": 8,
            "trials_per_block": 12,
            "block_order": DEFAULT_8_BLOCK_ORDER,
        }

    if task == "color":
        if subj_num <= 3:
            return {
                "task": task,
                "training_trials": 8,
                "n_blocks": 6,
                "trials_per_block": 20,
                "block_order": EARLY_COLOR_6_BLOCK_ORDER,
            }
        return {
            "task": task,
            "training_trials": 8,
            "n_blocks": 8,
            "trials_per_block": 16,
            "block_order": DEFAULT_8_BLOCK_ORDER,
        }

    raise ValueError(f"Unsupported task: {task}")


# =============================================================================
# GENERAL HELPERS
# =============================================================================
def get_channels_by_type(raw, ch_type):
    """Return channel names with a given MNE channel type."""
    return [name for name, typ in zip(raw.ch_names, raw.get_channel_types()) if typ == ch_type]


def get_annotation_samples(raw, wanted_desc="stimulus"):
    """Return sample indices of annotations whose description exactly matches wanted_desc.

    Matching is case-insensitive after stripping whitespace. This prevents
    accidentally treating fixation/key-press/block annotations as trials.
    """
    wanted = wanted_desc.strip().lower()
    descriptions = [str(d).strip().lower() for d in raw.annotations.description]
    onsets = np.asarray(raw.annotations.onset, dtype=float)

    matches = [i for i, d in enumerate(descriptions) if d == wanted]
    if not matches:
        available = sorted(set(descriptions))
        raise ValueError(
            f"No annotations exactly matching '{wanted_desc}'. Available descriptions: {available}"
        )

    samples = raw.time_as_index(onsets[matches], use_rounding=True)
    samples = np.asarray(samples, dtype=int) - raw.first_samp
    samples = samples[(samples >= 0) & (samples < raw.n_times)]
    samples = np.unique(samples)
    samples.sort()
    return samples


def get_boundary_samples(raw):
    """Return samples marking concatenation/bad boundaries.

    MNE concatenate_raws normally inserts annotations like BAD boundary and
    EDGE boundary. We use them only to avoid feature windows crossing between
    concatenated task blocks.
    """
    descs = [str(d).strip().lower() for d in raw.annotations.description]
    onsets = np.asarray(raw.annotations.onset, dtype=float)
    boundary_idx = []
    for i, desc in enumerate(descs):
        if "boundary" in desc or desc.startswith("bad") or desc.startswith("edge"):
            boundary_idx.append(i)
    if not boundary_idx:
        return np.array([], dtype=int)

    samples = raw.time_as_index(onsets[boundary_idx], use_rounding=True)
    samples = np.asarray(samples, dtype=int) - raw.first_samp
    samples = samples[(samples >= 0) & (samples < raw.n_times)]
    samples = np.unique(samples)
    samples.sort()
    return samples


def select_test_stimuli(stim_samples, design, stem):
    """Select the TEST stimulus triggers expected by the task design.

    In correctly preprocessed files, the number of stimulus triggers should equal
    n_blocks * trials_per_block. If training stimuli are unexpectedly present,
    they are skipped. If there are extra stimuli, the last expected test stimuli
    are used, with a warning.
    """
    stim_samples = np.asarray(stim_samples, dtype=int)
    expected_test = int(design["n_blocks"] * design["trials_per_block"])
    training = int(design["training_trials"])
    n_stim = len(stim_samples)

    if n_stim == expected_test:
        return stim_samples, "used_all_stimuli"

    if n_stim == expected_test + training:
        return stim_samples[training:], f"skipped_first_{training}_training_stimuli"

    if n_stim > expected_test:
        warnings.warn(
            f"{stem}: found {n_stim} stimulus annotations, expected {expected_test}. "
            f"Using the LAST {expected_test} as test stimuli."
        )
        return stim_samples[-expected_test:], f"used_last_{expected_test}_of_{n_stim}_stimuli"

    raise ValueError(
        f"{stem}: too few stimulus annotations. Found {n_stim}, expected {expected_test}."
    )


def build_trial_table(stim_samples, raw, design, boundary_samples, subject, session, task, stem):
    """Build one row per test trial with block/label/split/window information."""
    n_blocks = int(design["n_blocks"])
    trials_per_block = int(design["trials_per_block"])
    block_order = list(design["block_order"])
    expected = n_blocks * trials_per_block

    if len(stim_samples) != expected:
        raise ValueError(f"Internal mismatch: got {len(stim_samples)} test stimuli, expected {expected}")
    if len(block_order) != n_blocks:
        raise ValueError(f"Block order length {len(block_order)} does not match n_blocks={n_blocks}")

    fs = float(raw.info["sfreq"])
    desired_len = int(round(FEATURE_WINDOW_SEC * fs))
    min_len = int(round(MIN_FEATURE_WINDOW_SEC * fs))

    rows = []
    boundary_samples = np.asarray(boundary_samples, dtype=int)

    for trial_zero, start_sample in enumerate(stim_samples):
        block_idx = trial_zero // trials_per_block + 1
        trial_in_block = trial_zero % trials_per_block + 1
        condition = block_order[block_idx - 1]
        y = 0 if condition == EASY else 1
        split = "train" if block_idx <= 2 else "test"

        planned_end = int(start_sample + desired_len)
        next_boundaries = boundary_samples[boundary_samples > start_sample]
        if next_boundaries.size:
            boundary_end = int(next_boundaries[0])
        else:
            boundary_end = int(raw.n_times)

        end_sample = min(planned_end, boundary_end, int(raw.n_times))
        actual_len = max(0, end_sample - int(start_sample))
        valid_window = bool(actual_len >= min_len)

        rows.append({
            "subject": subject,
            "session": session,
            "task": task,
            "run_stem": stem,
            "trial_index": trial_zero + 1,
            "block": block_idx,
            "trial_in_block": trial_in_block,
            "condition": condition,
            "y": y,
            "split": split,
            "stim_sample": int(start_sample),
            "stim_time_sec": float(start_sample / fs),
            "window_start_sample": int(start_sample),
            "window_end_sample": int(end_sample),
            "window_duration_sec": float(actual_len / fs),
            "window_truncated": bool(actual_len < desired_len),
            "valid_window": valid_window,
        })

    return pd.DataFrame(rows)


def safe_segment(signal, start, end):
    """Slice a 1D signal using clipped integer sample bounds."""
    x = np.asarray(signal, dtype=float).ravel()
    start = max(0, int(start))
    end = min(int(end), x.size)
    if end <= start:
        return np.array([], dtype=float)
    return x[start:end]


def safe_welch(segment, fs, desired_nperseg, desired_noverlap, desired_nfft):
    """Welch PSD that tolerates windows shorter than the old fixed settings."""
    segment = np.asarray(segment, dtype=float).ravel()
    segment = segment[np.isfinite(segment)]
    if segment.size < 4:
        return np.array([], dtype=float), np.array([], dtype=float)

    nperseg = int(min(desired_nperseg, segment.size))
    if nperseg < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    noverlap = int(min(desired_noverlap, max(0, nperseg - 1)))
    nfft = int(max(desired_nfft, nperseg))

    try:
        f, pxx = welch(
            segment,
            fs=float(fs),
            window="hamming",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
        )
        return f, pxx
    except Exception:
        return np.array([], dtype=float), np.array([], dtype=float)


def bandpower_from_psd(pxx, freqs, band):
    """Integrate PSD within a frequency band."""
    pxx = np.asarray(pxx, dtype=float).ravel()
    freqs = np.asarray(freqs, dtype=float).ravel()
    if pxx.size == 0 or freqs.size == 0 or pxx.size != freqs.size:
        return np.nan
    f1, f2 = float(band[0]), float(band[1])
    mask = (freqs >= f1) & (freqs <= f2)
    if not np.any(mask):
        return np.nan
    try:
        return float(np.trapezoid(pxx[mask], freqs[mask]))
    except AttributeError:
        return float(np.trapz(pxx[mask], freqs[mask]))


def safe_lowpass_1hz(segment, fs):
    """Low-pass GSR segment at 1 Hz, with fallback for very short windows."""
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 20 or not np.isfinite(segment).any():
        return segment.copy()
    b, a = butter(4, 1.0 / (float(fs) / 2.0), btype="low", output="ba")
    padlen = 3 * max(len(a), len(b))
    if segment.size <= padlen:
        return segment.copy()
    try:
        return filtfilt(b, a, segment)
    except Exception:
        return segment.copy()


# =============================================================================
# FEATURE EXTRACTION: SAME FEATURE FAMILIES/NAMES AS OLD CODE
# =============================================================================
def get_eeg_feature_names(ch):
    chs = str(ch)
    return [
        f"mean_amplitude_{chs}",
        f"std_amplitude_{chs}",
        f"skewness_{chs}",
        f"kurtosis_ch{chs}",
        f"ptp_amplitude_{chs}",
        f"zero_crossings_{chs}",
        f"delta_power_{chs}",
        f"theta_power_{chs}",
        f"alpha_power_{chs}",
        f"beta_power_{chs}",
        f"gamma_power_{chs}",
        f"total_power_{chs}",
        f"Entropy_value_{chs}",
        f"SampEn_value_{chs}",
    ]


def eeg_features_for_segment(segment, fs):
    """EEG features matching the old code's active outputs.

    The old code intentionally returned NaN placeholders for several features.
    We preserve that structure so the analysis is directly comparable: those
    columns are later reported/dropped as NaN columns.
    """
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 14

    desired_seg_len = int(0.5 * fs)
    desired_overlap = int(desired_seg_len / 2)
    desired_nfft = int(8 * fs)
    f, pxx = safe_welch(segment, fs, desired_seg_len, desired_overlap, desired_nfft)

    mean_amp = np.nan
    std_amp = np.nan
    skewness = np.nan
    kurtosis = np.nan
    ptp_amp = np.nan
    zero_crossings = np.nan
    delta_power = np.nan
    theta_power = bandpower_from_psd(pxx, f, [4, 8])
    alpha_power = bandpower_from_psd(pxx, f, [8, 13])
    beta_power = bandpower_from_psd(pxx, f, [13, 30])
    gamma_power = np.nan
    total_power = np.nan
    apen_value = np.nan
    sampen_value = np.nan

    return [
        mean_amp,
        std_amp,
        skewness,
        kurtosis,
        ptp_amp,
        zero_crossings,
        delta_power,
        theta_power,
        alpha_power,
        beta_power,
        gamma_power,
        total_power,
        apen_value,
        sampen_value,
    ]


def get_ecg_feature_names():
    return [
        "ecg_mean_RR",
        "ecg_std_RR",
        "ecg_mean_HR",
        "ecg_std_HR",
        "ecg_mean_R_amplitude",
        "ecg_std_R_amplitude",
        "ecg_std_QRS_duration",
        "ecg_mean_QRS_duration",
        "ecg_LF_power",
        "ecg_HF_power",
        "ecg_LF_HF_ratio",
        "ecg_Entropy",
        "ecg_SampEn",
    ]


def detect_ecg_peaks_adaptive(segment, fs):
    """Detect ECG R-peaks with a robust fallback for MNE-scaled FIF units.

    The old HDF5 code used height=500. Preprocessed FIF values may be in very
    different units, so this function first tries the old threshold and then
    falls back to a prominence-based detector if needed.
    """
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < int(1.0 * fs) or not np.isfinite(segment).any():
        return np.array([], dtype=int)

    distance = max(1, int(0.4 * fs))

    finite_segment = np.nan_to_num(segment, nan=np.nanmedian(segment))

    # Old-code attempt.
    peaks_old, _ = find_peaks(finite_segment, height=500, distance=distance)
    if peaks_old.size >= 2:
        return peaks_old.astype(int)

    # Robust fallback for scaled data.
    centered = finite_segment - np.nanmedian(finite_segment)
    scale = np.nanstd(centered)
    if not np.isfinite(scale) or scale <= 0:
        return np.array([], dtype=int)

    # Try both polarities because ECG channel polarity may differ.
    peaks_pos, _ = find_peaks(centered, distance=distance, prominence=0.5 * scale)
    peaks_neg, _ = find_peaks(-centered, distance=distance, prominence=0.5 * scale)

    if peaks_neg.size > peaks_pos.size:
        return peaks_neg.astype(int)
    return peaks_pos.astype(int)


def ecg_features_for_segment(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 13

    r_locs = detect_ecg_peaks_adaptive(segment, fs)
    rr_intervals = np.diff(r_locs) / float(fs)

    mean_rr = float(np.nanmean(rr_intervals)) if rr_intervals.size else np.nan
    std_rr = float(np.nanstd(rr_intervals)) if rr_intervals.size else np.nan
    hr = 60.0 / rr_intervals if rr_intervals.size else np.array([])
    mean_hr = float(np.nanmean(hr)) if hr.size else np.nan
    std_hr = float(np.nanstd(hr)) if hr.size else np.nan

    mean_r_amp = np.nan
    std_r_amp = np.nan
    std_qrs = np.nan
    mean_qrs = np.nan

    seg_len = int(2 * fs)
    overlap = int(seg_len / 2)
    nfft = int(8 * fs)
    f, pxx = safe_welch(segment, fs, seg_len, overlap, nfft)
    lf_power = bandpower_from_psd(pxx, f, [0.04, 0.15])
    hf_power = bandpower_from_psd(pxx, f, [0.15, 0.4])
    lf_hf_ratio = lf_power / hf_power if np.isfinite(hf_power) and hf_power > 0 else np.nan

    apen = np.nan
    sampen = np.nan

    return [
        mean_rr,
        std_rr,
        mean_hr,
        std_hr,
        mean_r_amp,
        std_r_amp,
        std_qrs,
        mean_qrs,
        lf_power,
        hf_power,
        lf_hf_ratio,
        apen,
        sampen,
    ]


def get_gsr_feature_names():
    return [
        "gsr_mean_SCL",
        "gsr_std_SCL",
        "gsr_slope_SCL",
        "gsr_SCR_count",
        "gsr_mean_SCR_amplitude",
        "gsr_mean_SCR_latency",
        "gsr_SCR_area",
        "gsr_low_band_power",
        "gsr_high_band_power",
        "gsr_dominant_frequency",
        "gsr_ApEn_value",
        "gsr_SampEn_value",
    ]


def gsr_features_for_segment(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 12

    gsr_signal = np.nan_to_num(segment, nan=np.nanmedian(segment))
    gsr_filtered = safe_lowpass_1hz(gsr_signal, fs)

    mean_scl = float(np.mean(gsr_signal))
    std_scl = float(np.std(gsr_signal))

    time = np.arange(gsr_filtered.size) / float(fs)
    if gsr_filtered.size >= 2:
        try:
            slope_scl = float(np.polyfit(time, gsr_filtered, 1)[0])
        except Exception:
            slope_scl = np.nan
    else:
        slope_scl = np.nan

    locs, _ = find_peaks(gsr_filtered, distance=max(1, int(fs / 2)))
    scr_amplitudes = gsr_filtered[locs] if locs.size else np.array([])
    scr_count = int(locs.size)
    mean_scr_amplitude = float(np.mean(scr_amplitudes)) if scr_count else np.nan
    scr_latencies = np.diff(locs) / float(fs)
    mean_scr_latency = float(np.mean(scr_latencies)) if scr_latencies.size else np.nan
    scr_area = float(np.sum(scr_amplitudes)) if scr_count else 0.0

    low_band_power = np.nan
    high_band_power = np.nan
    dominant_frequency = np.nan
    apen_value = np.nan
    sampen_value = np.nan

    return [
        mean_scl,
        std_scl,
        slope_scl,
        scr_count,
        mean_scr_amplitude,
        mean_scr_latency,
        scr_area,
        low_band_power,
        high_band_power,
        dominant_frequency,
        apen_value,
        sampen_value,
    ]


def get_resp_feature_names():
    return [
        "resp_rate_per_min",
        "resp_inspiration_duration",
        "resp_expiration_duration",
        "resp_respiration_amplitude",
        "resp_rate_variability",
        "resp_amplitude_variability",
        "resp_dominant_frequency",
        "resp_LF_power",
        "resp_HF_power",
        "resp_LF_HF_ratio",
        "resp_ApEn_value",
        "resp_SampEn_value",
    ]


def resp_features_for_segment(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 12

    resp_signal = np.nan_to_num(segment, nan=np.nanmedian(segment))
    min_dist = max(1, int(fs / 0.5))
    peak_locs, _ = find_peaks(resp_signal, distance=min_dist)
    trough_locs, _ = find_peaks(-resp_signal, distance=min_dist)

    if peak_locs.size > trough_locs.size:
        peak_locs = peak_locs[: trough_locs.size]
    elif trough_locs.size > peak_locs.size:
        trough_locs = trough_locs[: peak_locs.size]

    peaks_vals = resp_signal[peak_locs] if peak_locs.size else np.array([])
    trough_vals = resp_signal[trough_locs] if trough_locs.size else np.array([])

    resp_rate = peak_locs.size / (resp_signal.size / float(fs)) if resp_signal.size else 0.0
    resp_rate_per_min = float(resp_rate * 60.0)
    respiration_amplitude = float(np.mean(peaks_vals - trough_vals)) if peak_locs.size else np.nan

    inspiration_duration = np.nan
    expiration_duration = np.nan
    rate_variability = np.nan
    amplitude_variability = np.nan
    dominant_frequency = np.nan
    lf_power = np.nan
    hf_power = np.nan
    lf_hf_ratio = np.nan
    apen_value = np.nan
    sampen_value = np.nan

    return [
        resp_rate_per_min,
        inspiration_duration,
        expiration_duration,
        respiration_amplitude,
        rate_variability,
        amplitude_variability,
        dominant_frequency,
        lf_power,
        hf_power,
        lf_hf_ratio,
        apen_value,
        sampen_value,
    ]


def extract_features_for_trials(raw, trial_df):
    """Extract EEG and physio features for every trial window."""
    fs = float(raw.info["sfreq"])

    eeg_chs = get_channels_by_type(raw, "eeg")
    ecg_chs = get_channels_by_type(raw, "ecg")
    gsr_chs = get_channels_by_type(raw, "gsr")
    resp_chs = get_channels_by_type(raw, "resp")

    if not eeg_chs:
        raise ValueError("No EEG channels found in preprocessed FIF.")

    print(f"  Feature extraction channels: {len(eeg_chs)} EEG, {len(ecg_chs)} ECG, {len(gsr_chs)} GSR, {len(resp_chs)} Resp")

    eeg_feature_blocks = []
    eeg_feature_names = []

    for ch in eeg_chs:
        sig = raw.get_data(picks=[ch]).squeeze() * 1e6  # V → µV; bandpower in V² is ~1e-10, far below lowvar threshold
        ch_features = []
        for _, row in trial_df.iterrows():
            seg = safe_segment(sig, row["window_start_sample"], row["window_end_sample"])
            if not bool(row["valid_window"]):
                ch_features.append([np.nan] * 14)
            else:
                ch_features.append(eeg_features_for_segment(seg, fs))
        eeg_feature_blocks.append(np.asarray(ch_features, dtype=float))
        eeg_feature_names.extend(get_eeg_feature_names(ch))

    X_eeg = np.hstack(eeg_feature_blocks) if eeg_feature_blocks else np.empty((len(trial_df), 0))

    phys_blocks = []
    phys_names = []

    if ecg_chs:
        ch = ecg_chs[0]
        sig = raw.get_data(picks=[ch]).squeeze()
        vals = []
        for _, row in trial_df.iterrows():
            seg = safe_segment(sig, row["window_start_sample"], row["window_end_sample"])
            vals.append(ecg_features_for_segment(seg, fs) if bool(row["valid_window"]) else [np.nan] * 13)
        phys_blocks.append(np.asarray(vals, dtype=float))
        phys_names.extend(get_ecg_feature_names())
    else:
        phys_blocks.append(np.full((len(trial_df), 13), np.nan))
        phys_names.extend(get_ecg_feature_names())

    if resp_chs:
        ch = resp_chs[0]
        sig = raw.get_data(picks=[ch]).squeeze()
        vals = []
        for _, row in trial_df.iterrows():
            seg = safe_segment(sig, row["window_start_sample"], row["window_end_sample"])
            vals.append(resp_features_for_segment(seg, fs) if bool(row["valid_window"]) else [np.nan] * 12)
        phys_blocks.append(np.asarray(vals, dtype=float))
        phys_names.extend(get_resp_feature_names())
    else:
        phys_blocks.append(np.full((len(trial_df), 12), np.nan))
        phys_names.extend(get_resp_feature_names())

    if gsr_chs:
        ch = gsr_chs[0]
        sig = raw.get_data(picks=[ch]).squeeze()
        vals = []
        for _, row in trial_df.iterrows():
            seg = safe_segment(sig, row["window_start_sample"], row["window_end_sample"])
            vals.append(gsr_features_for_segment(seg, fs) if bool(row["valid_window"]) else [np.nan] * 12)
        phys_blocks.append(np.asarray(vals, dtype=float))
        phys_names.extend(get_gsr_feature_names())
    else:
        phys_blocks.append(np.full((len(trial_df), 12), np.nan))
        phys_names.extend(get_gsr_feature_names())

    X_phys = np.hstack(phys_blocks) if phys_blocks else np.empty((len(trial_df), 0))

    eeg_df = pd.DataFrame(X_eeg, columns=eeg_feature_names)
    phys_df = pd.DataFrame(X_phys, columns=phys_names)
    return eeg_df, phys_df


# =============================================================================
# MODELING
# =============================================================================
def fit_transform_features(X_df, train_mask, lowvar_threshold, modality_name):
    """Drop unusable columns and min-max scale using training data.

    NaN columns are dropped if they contain any NaN anywhere, so every trial can
    be predicted. Low-variance and min/max scaling are fit from training trials.
    """
    X = X_df.to_numpy(dtype=float)
    names = list(X_df.columns)
    train_mask = np.asarray(train_mask, dtype=bool)

    report = {
        "modality": modality_name,
        "n_features_original": int(X.shape[1]),
        "dropped_nan": [],
        "dropped_low_variance": [],
        "n_features_kept": 0,
    }

    if X.shape[1] == 0:
        return np.empty((X.shape[0], 0)), [], report

    col_has_nan = np.any(~np.isfinite(X), axis=0)
    report["dropped_nan"] = [names[i] for i in np.where(col_has_nan)[0]]

    X_no_nan = X[:, ~col_has_nan]
    names_no_nan = [n for n, keep in zip(names, ~col_has_nan) if keep]

    if X_no_nan.shape[1] == 0:
        return np.empty((X.shape[0], 0)), [], report

    train_vals = X_no_nan[train_mask]
    std_cols = np.std(train_vals, axis=0)
    lowvar = std_cols < lowvar_threshold
    report["dropped_low_variance"] = [
        {"feature": names_no_nan[i], "train_std": float(std_cols[i])}
        for i in np.where(lowvar)[0]
    ]

    X_keep = X_no_nan[:, ~lowvar]
    names_keep = [n for n, keep in zip(names_no_nan, ~lowvar) if keep]

    if X_keep.shape[1] == 0:
        return np.empty((X.shape[0], 0)), [], report

    train_keep = X_keep[train_mask]
    mn = np.min(train_keep, axis=0)
    rng = np.ptp(train_keep, axis=0)
    rng[rng == 0] = 1.0
    X_norm = (X_keep - mn) / rng

    report["n_features_kept"] = int(X_norm.shape[1])
    report["kept_features"] = names_keep
    return X_norm, names_keep, report


def train_and_test_svm(X_norm, y, train_mask, model_prefix):
    """Train linear/RBF SVMs on train_mask and predict all trials."""
    y = np.asarray(y, dtype=int)
    train_mask = np.asarray(train_mask, dtype=bool)
    test_mask = ~train_mask

    if X_norm.shape[1] == 0:
        raise ValueError(f"{model_prefix}: no usable features after dropping NaN/low-variance columns.")

    X_train = X_norm[train_mask]
    y_train = y[train_mask]
    X_all = X_norm

    if np.unique(y_train).size < 2:
        raise ValueError(f"{model_prefix}: training set has only one class: {np.unique(y_train)}")

    outputs = {}
    models = {
        f"{model_prefix}_svm_linear": SVC(kernel="linear", random_state=RANDOM_STATE),
        f"{model_prefix}_svm_rbf": SVC(kernel="rbf", random_state=RANDOM_STATE),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred_all = model.predict(X_all).astype(int)
        outputs[name] = pred_all

    return outputs


def summarize_predictions(trial_df, prediction_cols):
    """Build run-level and block-level summary tables."""
    y = trial_df["y"].to_numpy(dtype=int)
    is_test = trial_df["split"].to_numpy() == "test"
    is_train = trial_df["split"].to_numpy() == "train"

    run_rows = []
    block_rows = []

    for col in prediction_cols:
        pred = trial_df[col].to_numpy(dtype=int)
        row = {
            "model": col,
            "train_accuracy": float(accuracy_score(y[is_train], pred[is_train])),
            "test_accuracy": float(accuracy_score(y[is_test], pred[is_test])),
            "test_balanced_accuracy": float(balanced_accuracy_score(y[is_test], pred[is_test])),
            "n_train_trials": int(is_train.sum()),
            "n_test_trials": int(is_test.sum()),
        }
        cm = confusion_matrix(y[is_test], pred[is_test], labels=[0, 1])
        row.update({
            "test_cm_easy_pred_easy": int(cm[0, 0]),
            "test_cm_easy_pred_hard": int(cm[0, 1]),
            "test_cm_hard_pred_easy": int(cm[1, 0]),
            "test_cm_hard_pred_hard": int(cm[1, 1]),
        })
        run_rows.append(row)

        for block, block_df in trial_df[trial_df["split"] == "test"].groupby("block"):
            yy = block_df["y"].to_numpy(dtype=int)
            pp = block_df[col].to_numpy(dtype=int)
            block_rows.append({
                "model": col,
                "block": int(block),
                "condition": str(block_df["condition"].iloc[0]),
                "n_trials": int(len(block_df)),
                "accuracy": float(accuracy_score(yy, pp)),
            })

    return pd.DataFrame(run_rows), pd.DataFrame(block_rows)


# =============================================================================
# RUN-LEVEL ANALYSIS
# =============================================================================
def analyze_one_preprocessed_fif(fif_path, output_root):
    fif_path = Path(fif_path)
    subject, session, task, stem = parse_bids_stem(fif_path)
    design = get_task_design(subject, task)

    print("\n" + "=" * 80)
    print(f"Analyzing: {fif_path.name}")
    print(f"Subject={subject}, Session={session}, Task={task}")
    print(f"Design: {design['n_blocks']} blocks x {design['trials_per_block']} trials; order={design['block_order']}")
    print("=" * 80)

    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])

    stim_all = get_annotation_samples(raw, "stimulus")
    stim_test, stim_selection_note = select_test_stimuli(stim_all, design, stem)
    boundary_samples = get_boundary_samples(raw)

    print(f"  Stimulus annotations found: {len(stim_all)}")
    print(f"  Test stimuli used: {len(stim_test)} ({stim_selection_note})")
    print(f"  Boundary annotations found: {len(boundary_samples)}")

    trial_df = build_trial_table(
        stim_samples=stim_test,
        raw=raw,
        design=design,
        boundary_samples=boundary_samples,
        subject=subject,
        session=session,
        task=task,
        stem=stem,
    )

    n_truncated = int(trial_df["window_truncated"].sum())
    if n_truncated:
        print(
            f"  Note: {n_truncated}/{len(trial_df)} feature windows were truncated "
            f"before {FEATURE_WINDOW_SEC:.1f}s, usually to avoid crossing concatenation boundaries."
        )

    eeg_features, phys_features = extract_features_for_trials(raw, trial_df)

    train_mask = trial_df["split"].to_numpy() == "train"
    y = trial_df["y"].to_numpy(dtype=int)

    X_eeg_norm, eeg_kept_names, eeg_report = fit_transform_features(
        eeg_features, train_mask, EEG_LOWVAR_THRESHOLD, "EEG"
    )
    X_phys_norm, phys_kept_names, phys_report = fit_transform_features(
        phys_features, train_mask, PHYSIO_LOWVAR_THRESHOLD, "PHYSIO"
    )

    print(f"  EEG features kept: {len(eeg_kept_names)} / {eeg_features.shape[1]}")
    print(f"  PHYSIO features kept: {len(phys_kept_names)} / {phys_features.shape[1]}")

    predictions = {}
    feature_reports = {
        "eeg": eeg_report,
        "physio": phys_report,
        "design": design,
        "stim_selection_note": stim_selection_note,
        "feature_window_sec": FEATURE_WINDOW_SEC,
        "min_feature_window_sec": MIN_FEATURE_WINDOW_SEC,
    }

    # EEG-only
    try:
        predictions.update(train_and_test_svm(X_eeg_norm, y, train_mask, "eeg"))
    except Exception as exc:
        print(f"  Warning: EEG models failed: {exc}")
        feature_reports["eeg_model_error"] = str(exc)

    # Physio-only
    try:
        predictions.update(train_and_test_svm(X_phys_norm, y, train_mask, "physio"))
    except Exception as exc:
        print(f"  Warning: Physio models failed: {exc}")
        feature_reports["physio_model_error"] = str(exc)

    # Combined EEG + physio
    try:
        if X_eeg_norm.shape[1] == 0 or X_phys_norm.shape[1] == 0:
            raise ValueError("cannot build combined model because EEG or PHYSIO has zero usable features")
        X_both_norm = np.hstack([X_eeg_norm, X_phys_norm])
        predictions.update(train_and_test_svm(X_both_norm, y, train_mask, "combined"))
        feature_reports["combined_n_features"] = int(X_both_norm.shape[1])
    except Exception as exc:
        print(f"  Warning: Combined models failed: {exc}")
        feature_reports["combined_model_error"] = str(exc)

    for col, pred in predictions.items():
        trial_df[col] = pred
        trial_df[f"{col}_correct"] = (trial_df[col].to_numpy(dtype=int) == y).astype(int)

    pred_cols = list(predictions.keys())
    run_summary, block_summary = summarize_predictions(trial_df, pred_cols) if pred_cols else (pd.DataFrame(), pd.DataFrame())

    # Add run identity columns to summaries.
    for df in (run_summary, block_summary):
        if not df.empty:
            df.insert(0, "run_stem", stem)
            df.insert(0, "task", task)
            df.insert(0, "session", session)
            df.insert(0, "subject", subject)

    out_dir = Path(output_root) / subject / session / "eeg" / f"{stem}_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    trial_df.to_csv(out_dir / "trial_metadata_and_predictions.csv", index=False)
    eeg_features.to_csv(out_dir / "features_eeg_raw.csv", index=False)
    phys_features.to_csv(out_dir / "features_physio_raw.csv", index=False)
    run_summary.to_csv(out_dir / "run_summary.csv", index=False)
    block_summary.to_csv(out_dir / "block_summary.csv", index=False)

    with open(out_dir / "feature_report.json", "w", encoding="utf-8") as f:
        json.dump(feature_reports, f, indent=2)

    print(f"  Saved analysis outputs to: {out_dir}")
    if not run_summary.empty:
        print("  Run summary:")
        print(run_summary[["model", "train_accuracy", "test_accuracy", "test_balanced_accuracy"]].to_string(index=False))

    return trial_df, run_summary, block_summary


# =============================================================================
# BATCH ANALYSIS
# =============================================================================
def find_preprocessed_fifs(root):
    root = Path(root)
    return sorted(root.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))


def analyze_all(preprocessed_root=PREPROCESSED_ROOT, output_root=ANALYSIS_OUTPUT_ROOT):
    preprocessed_root = Path(preprocessed_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    fif_files = find_preprocessed_fifs(preprocessed_root)
    if not fif_files:
        raise FileNotFoundError(f"No *_desc-preprocessed_eeg.fif files found under: {preprocessed_root}")

    print(f"Found {len(fif_files)} preprocessed FIF file(s).")

    all_predictions = []
    all_run_summary = []
    all_block_summary = []
    failures = []

    for fif in fif_files:
        try:
            preds, run_sum, block_sum = analyze_one_preprocessed_fif(fif, output_root)
            all_predictions.append(preds)
            if not run_sum.empty:
                all_run_summary.append(run_sum)
            if not block_sum.empty:
                all_block_summary.append(block_sum)
        except Exception as exc:
            print(f"✗ ERROR analyzing {fif}: {exc}")
            failures.append({"file": str(fif), "error": str(exc)})

    if all_predictions:
        pd.concat(all_predictions, ignore_index=True).to_csv(output_root / "all_predictions.csv", index=False)
    if all_run_summary:
        pd.concat(all_run_summary, ignore_index=True).to_csv(output_root / "all_run_summary.csv", index=False)
    if all_block_summary:
        pd.concat(all_block_summary, ignore_index=True).to_csv(output_root / "all_block_summary.csv", index=False)

    if failures:
        with open(output_root / "analysis_failures.json", "w", encoding="utf-8") as f:
            json.dump(failures, f, indent=2)

    print("\n" + "=" * 80)
    print("ANALYSIS SUMMARY")
    print("=" * 80)
    print(f"Total files: {len(fif_files)}")
    print(f"Succeeded:   {len(all_predictions)}")
    print(f"Failed:      {len(failures)}")
    print(f"Output root: {output_root}")



def choose_one_fif_file():
    """Choose one preprocessed FIF file every time the script runs.

    This version intentionally avoids tkinter/file-dialogs, because the GUI
    picker can hang in some Python/Windows/PyCharm setups.

    You can either:
        1) type the number from the detected-file list, or
        2) paste a full path to a *_desc-preprocessed_eeg.fif file.
    """
    root = Path(PREPROCESSED_ROOT)

    fif_files = []
    if root.exists():
        fif_files = sorted(root.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))

    print("\n" + "=" * 80)
    print("CHOOSE ONE PREPROCESSED FIF FILE TO ANALYZE")
    print("=" * 80)
    print(f"Search root: {root}")

    if fif_files:
        print(f"\nFound {len(fif_files)} preprocessed FIF file(s):\n")
        for i, path in enumerate(fif_files, start=1):
            try:
                rel = path.relative_to(root)
            except ValueError:
                rel = path
            print(f"  {i:>3}. {rel}")

        print("\nType a file number, or paste a full FIF path.")
    else:
        print("\nNo *_desc-preprocessed_eeg.fif files were found under the search root.")
        print("Paste the full FIF path manually.")

    while True:
        choice = input("\nAnalyze which FIF file? > ").strip().strip('"')

        if not choice:
            print("Please type a file number or paste a full path.")
            continue

        if choice.isdigit() and fif_files:
            idx = int(choice)
            if 1 <= idx <= len(fif_files):
                fif_path = fif_files[idx - 1]
            else:
                print(f"Invalid number. Choose 1 to {len(fif_files)}, or paste a full path.")
                continue
        else:
            fif_path = Path(choice)

        if not fif_path.exists():
            print(f"File does not exist:\n{fif_path}")
            continue

        if fif_path.suffix.lower() != ".fif":
            print(f"Selected file is not a FIF file:\n{fif_path}")
            continue

        print(f"\nSelected FIF:\n{fif_path}")
        return fif_path


if __name__ == "__main__":
    if not PREPROCESSED_ROOT.exists():
        raise FileNotFoundError(f"PREPROCESSED_ROOT does not exist: {PREPROCESSED_ROOT}")

    ANALYSIS_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    one_fif = choose_one_fif_file()

    analyze_one_preprocessed_fif(one_fif, ANALYSIS_OUTPUT_ROOT)
