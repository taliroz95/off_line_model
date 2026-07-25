"""analysis_generalization_minimal.py

Minimal cross-generalisation analysis for the thesis.

Trains a Linear and an RBF SVM on ALL trials of one preprocessed FIF file
(source) and tests on ALL trials of another (target), classifying Easy vs
High cognitive load.

This is a stripped-down copy of
analysis_generalization_varica_batch_all_computed_feature_plots.py with only
the code needed to (1) build the used features and (2) train/test the SVMs.
All plotting, placeholder (always-NaN) features, and plot-only helpers were
removed. The placeholder features were always dropped by the source-NaN
filter, so the SVM results are unchanged.

Only the features that actually carry values are computed:
    EEG  (per channel): theta_power, alpha_power, beta_power
    Workload EEG (5)  : frontal_theta_power, posterior_alpha_power,
                        low_beta_power, theta_alpha_ratio, engagement_index
    ECG  : mean_RR, std_RR, mean_HR, std_HR, LF_power, HF_power, LF_HF_ratio
    GSR  : mean_SCL, std_SCL, slope_SCL, SCR_count, mean_SCR_amplitude,
           mean_SCR_latency, SCR_area
    RESP : rate_per_min, respiration_amplitude
"""

import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

# =============================================================================
# PATHS / CONSTANTS
# =============================================================================
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_varica")
OUTPUT_ROOT       = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")

FEATURE_WINDOW_SEC     = 8.0
MIN_FEATURE_WINDOW_SEC = 1.0
LOWVAR_THRESHOLD       = 0.01
RANDOM_STATE           = 2

TASK_DISPLAY = {"color": "colors", "nback": "nback", "rotation": "rotation", "switch": "switch"}
TASK_ORDER   = ["color", "nback", "rotation", "switch"]

EASY = "easy"
HARD = "hard"
DEFAULT_8_BLOCK_ORDER     = [EASY, HARD, HARD, EASY, EASY, HARD, HARD, EASY]
EARLY_COLOR_6_BLOCK_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD]

WORKLOAD_FRONTAL_THETA_CHANNELS   = ["Fz", "FCz", "Cz"]
WORKLOAD_POSTERIOR_ALPHA_CHANNELS = ["Pz", "P3", "P4", "POz", "Oz", "O1", "O2"]
WORKLOAD_BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "low_beta": (13.0, 20.0)}


# =============================================================================
# BIDS / TASK DESIGN
# =============================================================================
def parse_bids_stem(path: Path):
    path = Path(path)
    name = path.name
    if name.endswith("_desc-preprocessed_eeg.fif"):
        stem = name[: -len("_desc-preprocessed_eeg.fif")]
    elif name.endswith(".fif"):
        stem = name[:-4]
    else:
        stem = path.stem

    m = re.search(
        r"(?P<subject>sub-\d+)_(?P<session>ses-[A-Za-z0-9]+)_"
        r"task-(?P<task>[^_]+)_run-(?P<run>[^_]+)",
        stem,
    )
    if m is not None:
        return m.group("subject"), m.group("session"), m.group("task").lower(), stem

    subject = session = task = None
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
        raise ValueError(f"Could not infer subject/session/task from path: {path}")
    return subject, session, task, stem


def subject_number(subject: str) -> int:
    m = re.search(r"sub-(\d+)", str(subject))
    if m is None:
        raise ValueError(f"Unexpected subject label: {subject}")
    return int(m.group(1))


def get_task_design(subject: str, task: str):
    subj_num = subject_number(subject)
    task = task.lower()
    if task == "switch":
        return {"training_trials": 24, "n_blocks": 8, "trials_per_block": 40, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "nback":
        return {"training_trials": 22, "n_blocks": 8, "trials_per_block": 40, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "rotation":
        return {"training_trials": 12, "n_blocks": 8, "trials_per_block": 12, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "color":
        if subj_num <= 3:
            return {"training_trials": 8, "n_blocks": 6, "trials_per_block": 20, "block_order": EARLY_COLOR_6_BLOCK_ORDER}
        return {"training_trials": 8, "n_blocks": 8, "trials_per_block": 16, "block_order": DEFAULT_8_BLOCK_ORDER}
    raise ValueError(f"Unsupported task: {task}")


# =============================================================================
# SIGNAL / ANNOTATION HELPERS
# =============================================================================
def get_channels_by_type(raw, ch_type):
    return [name for name, typ in zip(raw.ch_names, raw.get_channel_types()) if typ == ch_type]


def get_annotation_samples(raw, wanted_desc="stimulus"):
    wanted = wanted_desc.strip().lower()
    descriptions = [str(d).strip().lower() for d in raw.annotations.description]
    onsets = np.asarray(raw.annotations.onset, dtype=float)
    matches = [i for i, d in enumerate(descriptions) if d == wanted]
    if not matches:
        available = sorted(set(descriptions))
        raise ValueError(f"No annotations exactly matching '{wanted_desc}'. Available: {available}")
    samples = raw.time_as_index(onsets[matches], use_rounding=True)
    samples = np.asarray(samples, dtype=int) - raw.first_samp
    samples = samples[(samples >= 0) & (samples < raw.n_times)]
    samples = np.unique(samples)
    samples.sort()
    return samples


def get_boundary_samples(raw):
    descs = [str(d).strip().lower() for d in raw.annotations.description]
    onsets = np.asarray(raw.annotations.onset, dtype=float)
    idx = [i for i, d in enumerate(descs) if "boundary" in d or d.startswith("bad") or d.startswith("edge")]
    if not idx:
        return np.array([], dtype=int)
    samples = raw.time_as_index(onsets[idx], use_rounding=True)
    samples = np.asarray(samples, dtype=int) - raw.first_samp
    samples = samples[(samples >= 0) & (samples < raw.n_times)]
    samples = np.unique(samples)
    samples.sort()
    return samples


def select_test_stimuli(stim_samples, design, stem):
    stim_samples = np.asarray(stim_samples, dtype=int)
    expected_test = int(design["n_blocks"] * design["trials_per_block"])
    training      = int(design["training_trials"])
    n_stim        = len(stim_samples)
    if n_stim == expected_test:
        return stim_samples
    if n_stim == expected_test + training:
        return stim_samples[training:]
    if n_stim > expected_test:
        warnings.warn(f"{stem}: {n_stim} stimuli found, expected {expected_test}. Using last {expected_test}.")
        return stim_samples[-expected_test:]
    raise ValueError(f"{stem}: too few stimulus annotations. Found {n_stim}, expected {expected_test}.")


def build_trial_table(stim_samples, raw, design, boundary_samples, subject, session, task, stem):
    trials_per_block = int(design["trials_per_block"])
    block_order      = list(design["block_order"])
    fs               = float(raw.info["sfreq"])
    desired_len      = int(round(FEATURE_WINDOW_SEC * fs))
    min_len          = int(round(MIN_FEATURE_WINDOW_SEC * fs))
    boundary_samples = np.asarray(boundary_samples, dtype=int)

    rows = []
    for trial_zero, start_sample in enumerate(stim_samples):
        block_idx = trial_zero // trials_per_block + 1
        condition = block_order[block_idx - 1]
        y         = 0 if condition == EASY else 1

        planned_end     = int(start_sample + desired_len)
        next_boundaries = boundary_samples[boundary_samples > start_sample]
        boundary_end    = int(next_boundaries[0]) if next_boundaries.size else int(raw.n_times)
        end_sample      = min(planned_end, boundary_end, int(raw.n_times))
        actual_len      = max(0, end_sample - int(start_sample))

        rows.append({
            "subject": subject, "session": session, "task": task, "run_stem": stem,
            "condition": condition, "y": y,
            "window_start_sample": int(start_sample),
            "window_end_sample": int(end_sample),
            "valid_window": bool(actual_len >= min_len),
        })
    return pd.DataFrame(rows)


def safe_segment(signal, start, end):
    x = np.asarray(signal, dtype=float).ravel()
    start = max(0, int(start))
    end   = min(int(end), x.size)
    if end <= start:
        return np.array([], dtype=float)
    return x[start:end]


def safe_welch(segment, fs, desired_nperseg, desired_noverlap, desired_nfft):
    segment = np.asarray(segment, dtype=float).ravel()
    segment = segment[np.isfinite(segment)]
    if segment.size < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    nperseg = int(min(desired_nperseg, segment.size))
    if nperseg < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    noverlap = int(min(desired_noverlap, max(0, nperseg - 1)))
    nfft     = int(max(desired_nfft, nperseg))
    try:
        f, pxx = welch(segment, fs=float(fs), window="hamming", nperseg=nperseg, noverlap=noverlap, nfft=nfft)
        return f, pxx
    except Exception:
        return np.array([], dtype=float), np.array([], dtype=float)


def bandpower_from_psd(pxx, freqs, band, strict_upper=False):
    pxx   = np.asarray(pxx,   dtype=float).ravel()
    freqs = np.asarray(freqs, dtype=float).ravel()
    if pxx.size == 0 or freqs.size == 0 or pxx.size != freqs.size:
        return np.nan
    if strict_upper:
        mask = (freqs >= float(band[0])) & (freqs < float(band[1]))
    else:
        mask = (freqs >= float(band[0])) & (freqs <= float(band[1]))
    if not np.any(mask):
        return np.nan
    try:
        return float(np.trapezoid(pxx[mask], freqs[mask]))
    except AttributeError:
        return float(np.trapz(pxx[mask], freqs[mask]))


def safe_lowpass_1hz(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 20 or not np.isfinite(segment).any():
        return segment.copy()
    b, a   = butter(4, 1.0 / (float(fs) / 2.0), btype="low", output="ba")
    padlen = 3 * max(len(a), len(b))
    if segment.size <= padlen:
        return segment.copy()
    try:
        return filtfilt(b, a, segment)
    except Exception:
        return segment.copy()


# =============================================================================
# WORKLOAD EEG FEATURES
# =============================================================================
def _match_channels_case_insensitive(available_channels, requested_names):
    lookup = {str(name).lower(): name for name in available_channels}
    matched = []
    for req in requested_names:
        orig = lookup.get(str(req).lower())
        if orig is not None and orig not in matched:
            matched.append(orig)
    return matched


def workload_welch_psd(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    segment = segment[np.isfinite(segment)]
    if segment.size < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    nperseg = int(min(int(2.0 * fs), segment.size))
    if nperseg < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    noverlap = int(nperseg * 0.5)
    nfft     = int(max(int(8.0 * fs), nperseg))
    try:
        f, pxx = welch(segment, fs=float(fs), window="hamming", detrend="constant",
                       scaling="density", nperseg=nperseg, noverlap=noverlap, nfft=nfft)
        return f, pxx
    except Exception:
        return np.array([], dtype=float), np.array([], dtype=float)


def _safe_finite_mean(values):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def compute_workload_features_for_trials(raw, trial_df):
    fs      = float(raw.info["sfreq"])
    eeg_chs = get_channels_by_type(raw, "eeg")
    frontal_chs   = _match_channels_case_insensitive(eeg_chs, WORKLOAD_FRONTAL_THETA_CHANNELS)
    posterior_chs = _match_channels_case_insensitive(eeg_chs, WORKLOAD_POSTERIOR_ALPHA_CHANNELS)
    eeg_signals   = {ch: raw.get_data(picks=[ch]).squeeze() * 1e6 for ch in eeg_chs}

    frontal_theta_vals, posterior_alpha_vals, low_beta_vals = [], [], []
    theta_alpha_ratio_vals, engagement_vals = [], []

    for _, row in trial_df.iterrows():
        if not bool(row["valid_window"]) or not eeg_chs:
            frontal_theta_vals.append(np.nan)
            posterior_alpha_vals.append(np.nan)
            low_beta_vals.append(np.nan)
            theta_alpha_ratio_vals.append(np.nan)
            engagement_vals.append(np.nan)
            continue

        start, end = int(row["window_start_sample"]), int(row["window_end_sample"])
        per_ch_theta, per_ch_alpha, per_ch_low_beta = {}, {}, {}
        for ch in eeg_chs:
            seg = safe_segment(eeg_signals[ch], start, end)
            f, pxx = workload_welch_psd(seg, fs)
            per_ch_theta[ch]    = bandpower_from_psd(pxx, f, WORKLOAD_BANDS["theta"],    strict_upper=True)
            per_ch_alpha[ch]    = bandpower_from_psd(pxx, f, WORKLOAD_BANDS["alpha"],    strict_upper=True)
            per_ch_low_beta[ch] = bandpower_from_psd(pxx, f, WORKLOAD_BANDS["low_beta"], strict_upper=True)

        frontal_theta   = _safe_finite_mean([per_ch_theta[ch] for ch in frontal_chs]) if frontal_chs else np.nan
        posterior_alpha = _safe_finite_mean([per_ch_alpha[ch] for ch in posterior_chs]) if posterior_chs else np.nan
        low_beta_global = _safe_finite_mean([per_ch_low_beta[ch] for ch in eeg_chs])
        global_theta    = _safe_finite_mean([per_ch_theta[ch] for ch in eeg_chs])
        global_alpha    = _safe_finite_mean([per_ch_alpha[ch] for ch in eeg_chs])

        if np.isfinite(posterior_alpha) and posterior_alpha > 0 and np.isfinite(frontal_theta):
            theta_alpha_ratio = frontal_theta / posterior_alpha
        else:
            theta_alpha_ratio = np.nan

        if np.isfinite(global_alpha) and np.isfinite(global_theta) and np.isfinite(low_beta_global):
            denom = global_alpha + global_theta
            engagement = low_beta_global / denom if (np.isfinite(denom) and denom > 0) else np.nan
        else:
            engagement = np.nan

        frontal_theta_vals.append(frontal_theta)
        posterior_alpha_vals.append(posterior_alpha)
        low_beta_vals.append(low_beta_global)
        theta_alpha_ratio_vals.append(theta_alpha_ratio)
        engagement_vals.append(engagement)

    return pd.DataFrame({
        "workload_frontal_theta_power":   frontal_theta_vals,
        "workload_posterior_alpha_power": posterior_alpha_vals,
        "workload_low_beta_power":        low_beta_vals,
        "workload_theta_alpha_ratio":     theta_alpha_ratio_vals,
        "workload_engagement_index":      engagement_vals,
    })


# =============================================================================
# FEATURE EXTRACTION (computed features only)
# =============================================================================
def eeg_bands_for_segment(segment, fs):
    """theta [4,8], alpha [8,13], beta [13,30] band power for one EEG segment."""
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan, np.nan, np.nan]
    f, pxx = safe_welch(segment, fs, int(0.5 * fs), int(0.25 * fs), int(8 * fs))
    return [bandpower_from_psd(pxx, f, [4, 8]),
            bandpower_from_psd(pxx, f, [8, 13]),
            bandpower_from_psd(pxx, f, [13, 30])]


def detect_ecg_peaks_adaptive(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < int(1.0 * fs) or not np.isfinite(segment).any():
        return np.array([], dtype=int)
    distance = max(1, int(0.4 * fs))
    finite_segment = np.nan_to_num(segment, nan=np.nanmedian(segment))
    peaks_old, _ = find_peaks(finite_segment, height=500, distance=distance)
    if peaks_old.size >= 2:
        return peaks_old.astype(int)
    centered = finite_segment - np.nanmedian(finite_segment)
    scale    = np.nanstd(centered)
    if not np.isfinite(scale) or scale <= 0:
        return np.array([], dtype=int)
    peaks_pos, _ = find_peaks( centered, distance=distance, prominence=0.5 * scale)
    peaks_neg, _ = find_peaks(-centered, distance=distance, prominence=0.5 * scale)
    return (peaks_neg if peaks_neg.size > peaks_pos.size else peaks_pos).astype(int)


def ecg_features_for_segment(segment, fs):
    """ecg: mean_RR, std_RR, mean_HR, std_HR, LF_power, HF_power, LF_HF_ratio."""
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 7
    r_locs       = detect_ecg_peaks_adaptive(segment, fs)
    rr_intervals = np.diff(r_locs) / float(fs)
    mean_rr  = float(np.nanmean(rr_intervals)) if rr_intervals.size else np.nan
    std_rr   = float(np.nanstd(rr_intervals))  if rr_intervals.size else np.nan
    hr       = 60.0 / rr_intervals              if rr_intervals.size else np.array([])
    mean_hr  = float(np.nanmean(hr))            if hr.size else np.nan
    std_hr   = float(np.nanstd(hr))             if hr.size else np.nan
    f, pxx   = safe_welch(segment, fs, int(2 * fs), int(fs), int(8 * fs))
    lf_power = bandpower_from_psd(pxx, f, [0.04, 0.15])
    hf_power = bandpower_from_psd(pxx, f, [0.15, 0.40])
    lf_hf    = lf_power / hf_power if np.isfinite(hf_power) and hf_power > 0 else np.nan
    return [mean_rr, std_rr, mean_hr, std_hr, lf_power, hf_power, lf_hf]


def gsr_features_for_segment(segment, fs):
    """gsr: mean_SCL, std_SCL, slope_SCL, SCR_count, mean_SCR_amplitude,
    mean_SCR_latency, SCR_area."""
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 7
    gsr_signal   = np.nan_to_num(segment, nan=np.nanmedian(segment))
    gsr_filtered = safe_lowpass_1hz(gsr_signal, fs)
    mean_scl = float(np.mean(gsr_signal))
    std_scl  = float(np.std(gsr_signal))
    time     = np.arange(gsr_filtered.size) / float(fs)
    try:
        slope_scl = float(np.polyfit(time, gsr_filtered, 1)[0]) if gsr_filtered.size >= 2 else np.nan
    except Exception:
        slope_scl = np.nan
    locs, _        = find_peaks(gsr_filtered, distance=max(1, int(fs / 2)))
    scr_amplitudes = gsr_filtered[locs] if locs.size else np.array([])
    scr_count      = int(locs.size)
    mean_scr_amp   = float(np.mean(scr_amplitudes)) if scr_count else np.nan
    scr_latencies  = np.diff(locs) / float(fs)
    mean_scr_lat   = float(np.mean(scr_latencies)) if scr_latencies.size else np.nan
    scr_area       = float(np.sum(scr_amplitudes)) if scr_count else 0.0
    return [mean_scl, std_scl, slope_scl, scr_count, mean_scr_amp, mean_scr_lat, scr_area]


def resp_features_for_segment(segment, fs):
    """resp: rate_per_min, respiration_amplitude."""
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 2
    resp_signal = np.nan_to_num(segment, nan=np.nanmedian(segment))
    min_dist    = max(1, int(fs / 0.5))
    peak_locs,   _ = find_peaks( resp_signal, distance=min_dist)
    trough_locs, _ = find_peaks(-resp_signal, distance=min_dist)
    n = min(peak_locs.size, trough_locs.size)
    peak_locs, trough_locs = peak_locs[:n], trough_locs[:n]
    peaks_vals  = resp_signal[peak_locs]   if n else np.array([])
    trough_vals = resp_signal[trough_locs] if n else np.array([])
    resp_rate_per_min     = float(n / (resp_signal.size / float(fs)) * 60.0) if resp_signal.size else 0.0
    respiration_amplitude = float(np.mean(peaks_vals - trough_vals)) if n else np.nan
    return [resp_rate_per_min, respiration_amplitude]


def extract_features_for_trials(raw, trial_df):
    fs       = float(raw.info["sfreq"])
    eeg_chs  = get_channels_by_type(raw, "eeg")
    ecg_chs  = get_channels_by_type(raw, "ecg")
    gsr_chs  = get_channels_by_type(raw, "gsr")
    resp_chs = get_channels_by_type(raw, "resp")
    if not eeg_chs:
        raise ValueError("No EEG channels found in preprocessed FIF.")

    n_trials = len(trial_df)

    # ---- EEG band powers (theta/alpha/beta per channel) ----
    eeg_blocks, eeg_names = [], []
    for ch in eeg_chs:
        sig  = raw.get_data(picks=[ch]).squeeze() * 1e6   # V -> uV
        rows = [eeg_bands_for_segment(safe_segment(sig, r["window_start_sample"], r["window_end_sample"]), fs)
                if r["valid_window"] else [np.nan] * 3
                for _, r in trial_df.iterrows()]
        eeg_blocks.append(np.asarray(rows, dtype=float))
        eeg_names += [f"theta_power_{ch}", f"alpha_power_{ch}", f"beta_power_{ch}"]
    eeg_df = pd.DataFrame(np.hstack(eeg_blocks), columns=eeg_names)

    # ---- Workload EEG features ----
    workload_df = compute_workload_features_for_trials(raw, trial_df)
    workload_df.index = eeg_df.index
    eeg_df = pd.concat([eeg_df, workload_df], axis=1)

    # ---- Physiological features ----
    def physio_block(chs, fn, names, n_nan):
        if chs:
            sig  = raw.get_data(picks=[chs[0]]).squeeze()
            vals = [fn(safe_segment(sig, r["window_start_sample"], r["window_end_sample"]), fs)
                    if r["valid_window"] else [np.nan] * n_nan
                    for _, r in trial_df.iterrows()]
            block = np.asarray(vals, dtype=float)
        else:
            block = np.full((n_trials, n_nan), np.nan)
        return block, names

    ecg_names  = ["ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR",
                  "ecg_LF_power", "ecg_HF_power", "ecg_LF_HF_ratio"]
    resp_names = ["resp_rate_per_min", "resp_respiration_amplitude"]
    gsr_names  = ["gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL", "gsr_SCR_count",
                  "gsr_mean_SCR_amplitude", "gsr_mean_SCR_latency", "gsr_SCR_area"]

    blocks, names = [], []
    for chs, fn, nm, n_nan in [(ecg_chs, ecg_features_for_segment, ecg_names, 7),
                               (resp_chs, resp_features_for_segment, resp_names, 2),
                               (gsr_chs, gsr_features_for_segment, gsr_names, 7)]:
        b, nm = physio_block(chs, fn, nm, n_nan)
        blocks.append(b)
        names += nm
    phys_df = pd.DataFrame(np.hstack(blocks), columns=names)

    return eeg_df, phys_df


# =============================================================================
# CROSS-GENERALISATION
# =============================================================================
def make_file_label(subject, session, task):
    disp = TASK_DISPLAY.get(task, task)
    num  = str(subject_number(subject)).zfill(2)
    ses  = session.replace("ses-", "")
    return f"{disp}_{num}{ses}"


def load_file_data(fif_path):
    fif_path = Path(fif_path)
    subject, session, task, stem = parse_bids_stem(fif_path)
    design = get_task_design(subject, task)
    label  = make_file_label(subject, session, task)

    print(f"  Loading {fif_path.name}  [{label}]")
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")

    stim_all   = get_annotation_samples(raw, "stimulus")
    stim_test  = select_test_stimuli(stim_all, design, stem)
    boundaries = get_boundary_samples(raw)

    trial_df = build_trial_table(stim_test, raw, design, boundaries, subject, session, task, stem)
    eeg_df, phys_df = extract_features_for_trials(raw, trial_df)
    y = trial_df["y"].to_numpy(dtype=int)

    n_valid = int(trial_df["valid_window"].sum())
    print(f"    {len(trial_df)} trials ({n_valid} valid)  |  "
          f"{eeg_df.shape[1]} EEG + {phys_df.shape[1]} physio features")

    return {"path": fif_path, "label": label, "subject": subject, "session": session,
            "task": task, "eeg_df": eeg_df, "phys_df": phys_df, "y": y}


def _prepare(X_src, X_tgt, feature_names, lowvar_thresh):
    """Drop source NaN cols, drop low-variance source cols, fill target NaN with
    source mean, z-score on source. Returns (X_src_norm, X_tgt_norm, kept_names,
    n_dropped_nonfinite, n_dropped_lowvar)."""
    feature_names = list(feature_names)
    X_src = np.asarray(X_src, dtype=float)
    X_tgt = np.asarray(X_tgt, dtype=float)
    n_features = len(feature_names)

    nan_mask = np.any(~np.isfinite(X_src), axis=0)
    n_dropped_nonfinite = int(nan_mask.sum())
    keep_nan = ~nan_mask
    X_s = X_src[:, keep_nan].copy()
    X_t = X_tgt[:, keep_nan].copy()
    names_after_nan = [feature_names[i] for i in range(n_features) if keep_nan[i]]
    if X_s.shape[1] == 0:
        return None, None, [], n_dropped_nonfinite, 0

    lv = np.std(X_s, axis=0) < lowvar_thresh
    n_dropped_lowvar = int(lv.sum())
    keep_lv = ~lv
    X_s = X_s[:, keep_lv]
    X_t = X_t[:, keep_lv]
    kept_names = [names_after_nan[i] for i in range(len(names_after_nan)) if keep_lv[i]]
    if X_s.shape[1] == 0:
        return None, None, [], n_dropped_nonfinite, n_dropped_lowvar

    src_means = np.mean(X_s, axis=0)
    for j in range(X_t.shape[1]):
        bad = ~np.isfinite(X_t[:, j])
        if bad.any():
            X_t[bad, j] = src_means[j]

    scaler = StandardScaler()
    X_s_norm = scaler.fit_transform(X_s)
    X_t_norm = scaler.transform(X_t)
    return X_s_norm, X_t_norm, kept_names, n_dropped_nonfinite, n_dropped_lowvar


def cross_generalize_pair(data_A, data_B):
    """Train Linear + RBF SVM on all of A, test on all of B."""
    X_A_df = pd.concat([data_A["eeg_df"], data_A["phys_df"]], axis=1)
    X_B_df = pd.concat([data_B["eeg_df"], data_B["phys_df"]], axis=1)
    common = [c for c in X_A_df.columns if c in X_B_df.columns]
    if not common:
        return {"error": "no common features between source and target"}

    X_A_raw = X_A_df[common].to_numpy(dtype=float)
    X_B_raw = X_B_df[common].to_numpy(dtype=float)
    y_A, y_B = data_A["y"], data_B["y"]

    X_A_norm, X_B_norm, kept_names, n_nonfinite, n_lowvar = _prepare(
        X_A_raw, X_B_raw, common, LOWVAR_THRESHOLD)

    if X_A_norm is None:
        return {"error": "no usable features after NaN/low-var drop",
                "n_dropped_nonfinite": n_nonfinite, "n_dropped_lowvar": n_lowvar}
    if len(np.unique(y_A)) < 2:
        return {"error": "source has only one class label"}

    out = {"n_features": int(X_A_norm.shape[1]), "kept_features": kept_names,
           "n_dropped_nonfinite": n_nonfinite, "n_dropped_lowvar": n_lowvar}
    for kernel, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
        clf = SVC(kernel=kernel, random_state=RANDOM_STATE, **kw)
        clf.fit(X_A_norm, y_A)
        pred = clf.predict(X_B_norm)
        out[f"{kernel}_accuracy"]          = float(accuracy_score(y_B, pred))
        out[f"{kernel}_balanced_accuracy"] = float(balanced_accuracy_score(y_B, pred))
    return out


def _sort_data(all_data):
    def key(d):
        return (TASK_ORDER.index(d["task"]) if d["task"] in TASK_ORDER else 99,
                subject_number(d["subject"]), d["session"])
    return sorted(all_data, key=key)


# =============================================================================
# RUNNERS
# =============================================================================
def run_one_pair(fif_A, fif_B):
    print("\nLoading source (train) file:")
    data_A = load_file_data(fif_A)
    print("Loading target (test) file:")
    data_B = load_file_data(fif_B)

    print(f"\n  Source : {data_A['label']}  ({len(data_A['y'])} trials)")
    print(f"  Target : {data_B['label']}  ({len(data_B['y'])} trials)")

    result = cross_generalize_pair(data_A, data_B)

    print(f"\n{'='*60}\nRESULTS\n{'='*60}")
    if "error" in result:
        print(f"  ERROR: {result['error']}")
    else:
        print(f"  Features used         : {result['n_features']}")
        print(f"  Dropped (non-finite)  : {result['n_dropped_nonfinite']}")
        print(f"  Dropped (low-variance): {result['n_dropped_lowvar']}")
        print(f"  Linear SVM  - accuracy: {result['linear_accuracy']:.3f}   "
              f"balanced: {result['linear_balanced_accuracy']:.3f}")
        print(f"  RBF SVM     - accuracy: {result['rbf_accuracy']:.3f}   "
              f"balanced: {result['rbf_balanced_accuracy']:.3f}")
        print(f"\n  Kept feature names ({len(result['kept_features'])}):")
        for fn in result["kept_features"]:
            print(f"    - {fn}")
    return result


def run_all_pairs(output_root=OUTPUT_ROOT):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    fifs = sorted(PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if not fifs:
        raise FileNotFoundError(f"No preprocessed FIF files found under: {PREPROCESSED_ROOT}")

    print(f"\nFound {len(fifs)} preprocessed FIF files. Loading and extracting features...")
    all_data = []
    for fif in fifs:
        try:
            all_data.append(load_file_data(fif))
        except Exception as exc:
            print(f"  WARNING: {fif.name}: {exc}")
    if len(all_data) < 2:
        raise RuntimeError(f"Need at least 2 loadable files; only {len(all_data)} succeeded.")

    all_data = _sort_data(all_data)
    labels   = [d["label"] for d in all_data]
    n        = len(all_data)
    print(f"\nRunning {n}x{n} = {n*n} ordered pairs...")

    lin_mat = np.full((n, n), np.nan)
    rbf_mat = np.full((n, n), np.nan)
    records = []
    for i, d_A in enumerate(all_data):
        for j, d_B in enumerate(all_data):
            res = cross_generalize_pair(d_A, d_B)
            if "error" not in res:
                lin_mat[i, j] = res["linear_balanced_accuracy"]
                rbf_mat[i, j] = res["rbf_balanced_accuracy"]
            records.append({
                "source": d_A["label"], "target": d_B["label"],
                "n_features": res.get("n_features", 0),
                "linear_accuracy": res.get("linear_accuracy", np.nan),
                "linear_balanced_accuracy": res.get("linear_balanced_accuracy", np.nan),
                "rbf_accuracy": res.get("rbf_accuracy", np.nan),
                "rbf_balanced_accuracy": res.get("rbf_balanced_accuracy", np.nan),
                "error": res.get("error", ""),
            })
        print(f"  Row {i+1:>3}/{n}  {d_A['label']}")

    pd.DataFrame(records).to_csv(output_root / "all_pairs.csv", index=False)
    pd.DataFrame(lin_mat, index=labels, columns=labels).to_csv(output_root / "matrix_linear_bal_acc.csv")
    pd.DataFrame(rbf_mat, index=labels, columns=labels).to_csv(output_root / "matrix_rbf_bal_acc.csv")

    # Off-diagonal = true cross-generalisation (train and test are different files)
    off = ~np.eye(n, dtype=bool)
    print(f"\n{'='*60}\nSUMMARY (off-diagonal mean balanced accuracy)\n{'='*60}")
    print(f"  Linear SVM : {np.nanmean(lin_mat[off]):.3f}")
    print(f"  RBF SVM    : {np.nanmean(rbf_mat[off]):.3f}")
    print(f"\nSaved per-pair CSV + matrices to: {output_root}")


def _pick_fif_files():
    root = PREPROCESSED_ROOT
    fifs = sorted(root.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif")) if root.exists() else []
    print(f"\n{'='*60}\nCHOOSE TWO FIF FILES\nRoot: {root}\n{'='*60}")
    for i, p in enumerate(fifs, 1):
        try:
            rel = p.relative_to(root)
        except ValueError:
            rel = p
        print(f"  {i:>3}. {rel}")

    def pick_one(prompt):
        while True:
            choice = input(prompt).strip().strip('"')
            if not choice:
                continue
            if choice.isdigit() and fifs:
                idx = int(choice)
                if 1 <= idx <= len(fifs):
                    return fifs[idx - 1]
                print(f"  Choose 1-{len(fifs)}")
                continue
            p = Path(choice)
            if p.exists() and p.suffix.lower() == ".fif":
                return p
            print("  File not found or not a FIF.")

    return pick_one("Source (train) file - number or path > "), \
           pick_one("Target (test)   file - number or path > ")


if __name__ == "__main__":
    import sys
    if not PREPROCESSED_ROOT.exists():
        print(f"PREPROCESSED_ROOT not found: {PREPROCESSED_ROOT}")
        sys.exit(1)

    print(f"\n{'='*60}\nCROSS-GENERALISATION ANALYSIS (minimal)\n{'='*60}")
    mode = input("Analyze [1] one specific pair  or  [2] all pairs (full matrix)? > ").strip()
    if mode == "2":
        run_all_pairs(OUTPUT_ROOT)
    else:
        fif_A, fif_B = _pick_fif_files()
        run_one_pair(fif_A, fif_B)
