"""analysis_generalization_varica_batch_all_computed_feature_plots_first_sessions.py

Cross-generalisation analysis for preprocessed multimodal CogLoad FIF files,
with workload EEG features AND group plots for EVERY computed (non-placeholder)
feature. Batch mode is restricted to FIRST-SESSION files only.

This is a copy of analysis_generalization_varica_batch_all_computed_feature_plots.py
with the following additional changes:
  * load_file_data() now prints CANDIDATE column counts (not "features used").
  * cross_generalize_pair() returns n_candidate_common_features in every
    result (success and error cases).
  * One-pair mode prints and saves n_candidate_common_features alongside the
    after-drop feature counts.
  * all_pairs.csv now includes the n_candidate_common_features column.
  * Batch mode (run_all_pairs) is restricted to first-session files only,
    via filter_first_session_files().

Original additions inherited from the previous copy:
  * Five EEG cognitive-load workload features per trial (unchanged):
        - workload_frontal_theta_power
        - workload_posterior_alpha_power
        - workload_low_beta_power
        - workload_theta_alpha_ratio
        - workload_engagement_index
  * The workload-only Easy vs High plotting is REPLACED with a general
    plotting system that produces Easy vs High plots for every computed
    (non-placeholder) feature actually present in the loaded data:
        EEG     : theta_power_*, alpha_power_*, beta_power_*, workload_*
        ECG     : ecg_mean_RR, ecg_std_RR, ecg_mean_HR, ecg_std_HR,
                  ecg_LF_power, ecg_HF_power, ecg_LF_HF_ratio
        GSR     : gsr_mean_SCL, gsr_std_SCL, gsr_slope_SCL,
                  gsr_SCR_count, gsr_mean_SCR_amplitude,
                  gsr_mean_SCR_latency, gsr_SCR_area
        RESP    : resp_rate_per_min, resp_respiration_amplitude
    All hard-coded placeholder feature names (e.g. mean_amplitude_*,
    skewness_*, delta_power_*, ecg_Entropy, gsr_low_band_power,
    resp_LF_power, etc.) are excluded.
  * Plots go to OUTPUT_ROOT / "all_computed_feature_plots".
  * A computed_features_plotted_summary.csv records which features were
    plotted and, for those that were not, the reason.

At start-up you are asked:
  [1] one specific pair  -> train on ALL trials from file A, test on ALL trials from file B
  [2] all ordered pairs  -> full N x N cross-generalisation matrix saved as CSV + heatmap PNG

Feature pipeline (per pair):
  * Common features between source and target are kept.
  * Columns with any NaN/non-finite value in the SOURCE are dropped.
  * Low-variance source columns are dropped.
  * Remaining NaN in TARGET are filled with the source column mean.
  * Z-score normalisation is fit on the source and applied to both.
  * Linear SVM (C=1) and RBF SVM (C=1, gamma='scale') are trained on ALL source trials
    and evaluated on ALL target trials.

Reads:  batch_preprocessed_data_varica/
Writes: cross_generalisation_varica/
"""

import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")               # non-interactive; plots saved as PNG
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    import seaborn as sns
    _HAVE_SEABORN = True
except ImportError:
    _HAVE_SEABORN = False

warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

# =============================================================================
# PATHS
# =============================================================================
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_varica")
OUTPUT_ROOT       = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica_first_sessions_only")

# =============================================================================
# CONSTANTS
# =============================================================================
FEATURE_WINDOW_SEC      = 8.0
MIN_FEATURE_WINDOW_SEC  = 1.0
EEG_LOWVAR_THRESHOLD    = 0.1
PHYSIO_LOWVAR_THRESHOLD = 0.01
RANDOM_STATE            = 2

TASK_DISPLAY = {"color": "colors", "nback": "nback", "rotation": "rotation", "switch": "switch"}
TASK_ORDER   = ["color", "nback", "rotation", "switch"]

EASY = "easy"
HARD = "hard"
DEFAULT_8_BLOCK_ORDER     = [EASY, HARD, HARD, EASY, EASY, HARD, HARD, EASY]
EARLY_COLOR_6_BLOCK_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD]

# -----------------------------------------------------------------------------
# Workload feature constants (added)
# -----------------------------------------------------------------------------
WORKLOAD_FRONTAL_THETA_CHANNELS = ["Fz", "FCz", "Cz"]
WORKLOAD_POSTERIOR_ALPHA_CHANNELS = ["Pz", "P3", "P4", "POz", "Oz", "O1", "O2"]

WORKLOAD_BANDS = {
    "theta":    (4.0,  8.0),
    "alpha":    (8.0,  13.0),
    "low_beta": (13.0, 20.0),
}

WORKLOAD_FEATURE_NAMES = [
    "workload_frontal_theta_power",
    "workload_posterior_alpha_power",
    "workload_low_beta_power",
    "workload_theta_alpha_ratio",
    "workload_engagement_index",
]

WORKLOAD_FEATURE_TITLES = {
    "workload_frontal_theta_power":   "Frontal theta power",
    "workload_posterior_alpha_power": "Posterior alpha power",
    "workload_low_beta_power":        "Low-beta power (13-20 Hz)",
    "workload_theta_alpha_ratio":     "Theta / Alpha ratio",
    "workload_engagement_index":      "Engagement index  beta / (alpha + theta)",
}

# -----------------------------------------------------------------------------
# Placeholder feature lists (added)
#
# These features are produced as NaN/None placeholders by the current feature
# extraction code; they hold no real values, so they must not appear in the
# Easy vs High-load plots.
# -----------------------------------------------------------------------------
EEG_PLACEHOLDER_PREFIXES = (
    "mean_amplitude_",
    "std_amplitude_",
    "skewness_",
    "kurtosis_ch",
    "ptp_amplitude_",
    "zero_crossings_",
    "delta_power_",
    "gamma_power_",
    "total_power_",
    "Entropy_value_",
    "SampEn_value_",
)

# These EEG prefixes ARE actually computed (used for modality classification).
EEG_NON_PLACEHOLDER_PREFIXES = (
    "theta_power_",
    "alpha_power_",
    "beta_power_",
)

NON_EEG_PLACEHOLDER_FEATURES = {
    # ECG placeholders
    "ecg_mean_R_amplitude",
    "ecg_std_R_amplitude",
    "ecg_std_QRS_duration",
    "ecg_mean_QRS_duration",
    "ecg_Entropy",
    "ecg_SampEn",
    # GSR placeholders
    "gsr_low_band_power",
    "gsr_high_band_power",
    "gsr_dominant_frequency",
    "gsr_ApEn_value",
    "gsr_SampEn_value",
    # Respiration placeholders
    "resp_inspiration_duration",
    "resp_expiration_duration",
    "resp_rate_variability",
    "resp_amplitude_variability",
    "resp_dominant_frequency",
    "resp_LF_power",
    "resp_HF_power",
    "resp_LF_HF_ratio",
    "resp_ApEn_value",
    "resp_SampEn_value",
}

ALL_COMPUTED_FEATURE_PLOT_DIR_NAME = "all_computed_feature_plots"


# =============================================================================
# BIDS / TASK DESIGN HELPERS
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
        r"(?P<subject>sub-\d+)_"
        r"(?P<session>ses-[A-Za-z0-9]+)_"
        r"task-(?P<task>[^_]+)_"
        r"run-(?P<run>[^_]+)",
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
        return {"task": task, "training_trials": 24, "n_blocks": 8,
                "trials_per_block": 40, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "nback":
        return {"task": task, "training_trials": 22, "n_blocks": 8,
                "trials_per_block": 40, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "rotation":
        return {"task": task, "training_trials": 12, "n_blocks": 8,
                "trials_per_block": 12, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "color":
        if subj_num <= 3:
            return {"task": task, "training_trials": 8, "n_blocks": 6,
                    "trials_per_block": 20, "block_order": EARLY_COLOR_6_BLOCK_ORDER}
        return {"task": task, "training_trials": 8, "n_blocks": 8,
                "trials_per_block": 16, "block_order": DEFAULT_8_BLOCK_ORDER}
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
        return stim_samples, "used_all_stimuli"
    if n_stim == expected_test + training:
        return stim_samples[training:], f"skipped_first_{training}_training_stimuli"
    if n_stim > expected_test:
        warnings.warn(f"{stem}: {n_stim} stimuli found, expected {expected_test}. Using last {expected_test}.")
        return stim_samples[-expected_test:], f"used_last_{expected_test}_of_{n_stim}_stimuli"
    raise ValueError(f"{stem}: too few stimulus annotations. Found {n_stim}, expected {expected_test}.")


def build_trial_table(stim_samples, raw, design, boundary_samples, subject, session, task, stem):
    trials_per_block = int(design["trials_per_block"])
    block_order     = list(design["block_order"])
    fs              = float(raw.info["sfreq"])
    desired_len     = int(round(FEATURE_WINDOW_SEC * fs))
    min_len         = int(round(MIN_FEATURE_WINDOW_SEC * fs))
    boundary_samples = np.asarray(boundary_samples, dtype=int)

    rows = []
    for trial_zero, start_sample in enumerate(stim_samples):
        block_idx      = trial_zero // trials_per_block + 1
        trial_in_block = trial_zero % trials_per_block + 1
        condition      = block_order[block_idx - 1]
        y              = 0 if condition == EASY else 1
        split          = "train" if block_idx <= 2 else "test"

        planned_end     = int(start_sample + desired_len)
        next_boundaries = boundary_samples[boundary_samples > start_sample]
        boundary_end    = int(next_boundaries[0]) if next_boundaries.size else int(raw.n_times)
        end_sample      = min(planned_end, boundary_end, int(raw.n_times))
        actual_len      = max(0, end_sample - int(start_sample))

        rows.append({
            "subject": subject, "session": session, "task": task, "run_stem": stem,
            "trial_index": trial_zero + 1,
            "block": block_idx, "trial_in_block": trial_in_block,
            "condition": condition, "y": y, "split": split,
            "stim_sample": int(start_sample),
            "stim_time_sec": float(start_sample / fs),
            "window_start_sample": int(start_sample),
            "window_end_sample": int(end_sample),
            "window_duration_sec": float(actual_len / fs),
            "window_truncated": bool(actual_len < desired_len),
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
    nperseg  = int(min(desired_nperseg, segment.size))
    if nperseg < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    noverlap = int(min(desired_noverlap, max(0, nperseg - 1)))
    nfft     = int(max(desired_nfft, nperseg))
    try:
        f, pxx = welch(segment, fs=float(fs), window="hamming",
                       nperseg=nperseg, noverlap=noverlap, nfft=nfft)
        return f, pxx
    except Exception:
        return np.array([], dtype=float), np.array([], dtype=float)


def bandpower_from_psd(pxx, freqs, band):
    pxx   = np.asarray(pxx,   dtype=float).ravel()
    freqs = np.asarray(freqs, dtype=float).ravel()
    if pxx.size == 0 or freqs.size == 0 or pxx.size != freqs.size:
        return np.nan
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
    b, a    = butter(4, 1.0 / (float(fs) / 2.0), btype="low", output="ba")
    padlen  = 3 * max(len(a), len(b))
    if segment.size <= padlen:
        return segment.copy()
    try:
        return filtfilt(b, a, segment)
    except Exception:
        return segment.copy()


# =============================================================================
# WORKLOAD-FEATURE HELPERS (added)
# =============================================================================
def _match_channels_case_insensitive(available_channels, requested_names):
    """Return ORIGINAL channel names from available_channels that case-insensitively
    match any name in requested_names. The original casing is preserved so callers
    can pass these names straight back to MNE.
    """
    lookup = {str(name).lower(): name for name in available_channels}
    matched = []
    for req in requested_names:
        orig = lookup.get(str(req).lower())
        if orig is not None and orig not in matched:
            matched.append(orig)
    return matched


def workload_welch_psd(segment, fs):
    """Welch PSD using the workload feature-specific configuration.

    nperseg  = min(int(2.0 * fs), len(segment))
    noverlap = int(nperseg * 0.5)
    nfft     = max(int(8.0 * fs), nperseg)
    window='hamming', detrend='constant', scaling='density'

    Returns (f, pxx). On failure or insufficient samples returns empty arrays.
    """
    segment = np.asarray(segment, dtype=float).ravel()
    segment = segment[np.isfinite(segment)]
    if segment.size < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    nperseg = int(min(int(2.0 * fs), segment.size))
    if nperseg < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    noverlap = int(nperseg * 0.5)
    nfft = int(max(int(8.0 * fs), nperseg))
    try:
        f, pxx = welch(segment, fs=float(fs), window="hamming",
                       detrend="constant", scaling="density",
                       nperseg=nperseg, noverlap=noverlap, nfft=nfft)
        return f, pxx
    except Exception:
        return np.array([], dtype=float), np.array([], dtype=float)


def workload_bandpower(pxx, freqs, band):
    """Trapezoidal integration of PSD over [band_low, band_high) Hz.

    The upper bound is STRICT (< band_high) so the bands are contiguous:
    theta=[4,8), alpha=[8,13), low_beta=[13,20).
    """
    pxx   = np.asarray(pxx,   dtype=float).ravel()
    freqs = np.asarray(freqs, dtype=float).ravel()
    if pxx.size == 0 or freqs.size == 0 or pxx.size != freqs.size:
        return np.nan
    mask = (freqs >= float(band[0])) & (freqs < float(band[1]))
    if not np.any(mask):
        return np.nan
    try:
        return float(np.trapezoid(pxx[mask], freqs[mask]))
    except AttributeError:
        return float(np.trapz(pxx[mask], freqs[mask]))


def _safe_finite_mean(values):
    """Mean of finite values; NaN if no finite values are present."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def compute_workload_features_for_trials(raw, trial_df):
    """Compute the five EEG workload features per trial.

    Bands (Hz, half-open at upper bound):
      theta=[4,8), alpha=[8,13), low_beta=[13,20)

    Features:
      workload_frontal_theta_power     mean theta across available frontal channels
      workload_posterior_alpha_power   mean alpha across available posterior channels
      workload_low_beta_power          mean low-beta across all EEG channels
      workload_theta_alpha_ratio       frontal_theta / posterior_alpha
      workload_engagement_index        global_low_beta / (global_alpha + global_theta)
    """
    fs = float(raw.info["sfreq"])
    eeg_chs = get_channels_by_type(raw, "eeg")

    frontal_chs   = _match_channels_case_insensitive(eeg_chs, WORKLOAD_FRONTAL_THETA_CHANNELS)
    posterior_chs = _match_channels_case_insensitive(eeg_chs, WORKLOAD_POSTERIOR_ALPHA_CHANNELS)

    if not eeg_chs:
        print("    WARNING: no EEG channels available; "
              "all workload features will be NaN for this file.")
    if not frontal_chs:
        print(f"    WARNING: no frontal theta channels available (needed any of "
              f"{WORKLOAD_FRONTAL_THETA_CHANNELS}); workload_frontal_theta_power "
              f"will be NaN for this file.")
    if not posterior_chs:
        print(f"    WARNING: no posterior alpha channels available (needed any of "
              f"{WORKLOAD_POSTERIOR_ALPHA_CHANNELS}); workload_posterior_alpha_power "
              f"will be NaN for this file.")

    eeg_signals = {ch: raw.get_data(picks=[ch]).squeeze() * 1e6 for ch in eeg_chs}

    frontal_theta_vals     = []
    posterior_alpha_vals   = []
    low_beta_vals          = []
    theta_alpha_ratio_vals = []
    engagement_vals        = []

    for _, row in trial_df.iterrows():
        if not bool(row["valid_window"]) or not eeg_chs:
            frontal_theta_vals.append(np.nan)
            posterior_alpha_vals.append(np.nan)
            low_beta_vals.append(np.nan)
            theta_alpha_ratio_vals.append(np.nan)
            engagement_vals.append(np.nan)
            continue

        start = int(row["window_start_sample"])
        end   = int(row["window_end_sample"])

        per_ch_theta    = {}
        per_ch_alpha    = {}
        per_ch_low_beta = {}

        for ch in eeg_chs:
            seg = safe_segment(eeg_signals[ch], start, end)
            f, pxx = workload_welch_psd(seg, fs)
            per_ch_theta[ch]    = workload_bandpower(pxx, f, WORKLOAD_BANDS["theta"])
            per_ch_alpha[ch]    = workload_bandpower(pxx, f, WORKLOAD_BANDS["alpha"])
            per_ch_low_beta[ch] = workload_bandpower(pxx, f, WORKLOAD_BANDS["low_beta"])

        frontal_theta = (_safe_finite_mean([per_ch_theta[ch] for ch in frontal_chs])
                         if frontal_chs else np.nan)
        posterior_alpha = (_safe_finite_mean([per_ch_alpha[ch] for ch in posterior_chs])
                           if posterior_chs else np.nan)
        low_beta_global = _safe_finite_mean([per_ch_low_beta[ch] for ch in eeg_chs])

        global_theta = _safe_finite_mean([per_ch_theta[ch] for ch in eeg_chs])
        global_alpha = _safe_finite_mean([per_ch_alpha[ch] for ch in eeg_chs])

        if np.isfinite(posterior_alpha) and posterior_alpha > 0 and np.isfinite(frontal_theta):
            theta_alpha_ratio = frontal_theta / posterior_alpha
        else:
            theta_alpha_ratio = np.nan

        if (np.isfinite(global_alpha) and np.isfinite(global_theta)
                and np.isfinite(low_beta_global)):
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
# FEATURE EXTRACTION
# =============================================================================
def get_eeg_feature_names(ch):
    chs = str(ch)
    return [
        f"mean_amplitude_{chs}", f"std_amplitude_{chs}", f"skewness_{chs}",
        f"kurtosis_ch{chs}", f"ptp_amplitude_{chs}", f"zero_crossings_{chs}",
        f"delta_power_{chs}", f"theta_power_{chs}", f"alpha_power_{chs}",
        f"beta_power_{chs}", f"gamma_power_{chs}", f"total_power_{chs}",
        f"Entropy_value_{chs}", f"SampEn_value_{chs}",
    ]


def eeg_features_for_segment(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 14
    desired_seg_len = int(0.5 * fs)
    desired_overlap = int(desired_seg_len / 2)
    desired_nfft    = int(8 * fs)
    f, pxx = safe_welch(segment, fs, desired_seg_len, desired_overlap, desired_nfft)
    return [
        np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,    # time-domain placeholders
        np.nan,                                              # delta placeholder
        bandpower_from_psd(pxx, f, [4,  8]),                # theta
        bandpower_from_psd(pxx, f, [8,  13]),               # alpha
        bandpower_from_psd(pxx, f, [13, 30]),               # beta
        np.nan, np.nan, np.nan, np.nan,                     # gamma/total/entropy placeholders
    ]


def get_ecg_feature_names():
    return [
        "ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR",
        "ecg_mean_R_amplitude", "ecg_std_R_amplitude",
        "ecg_std_QRS_duration", "ecg_mean_QRS_duration",
        "ecg_LF_power", "ecg_HF_power", "ecg_LF_HF_ratio",
        "ecg_Entropy", "ecg_SampEn",
    ]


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
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 13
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
    return [mean_rr, std_rr, mean_hr, std_hr,
            np.nan, np.nan, np.nan, np.nan,
            lf_power, hf_power, lf_hf, np.nan, np.nan]


def get_gsr_feature_names():
    return [
        "gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL",
        "gsr_SCR_count", "gsr_mean_SCR_amplitude", "gsr_mean_SCR_latency", "gsr_SCR_area",
        "gsr_low_band_power", "gsr_high_band_power", "gsr_dominant_frequency",
        "gsr_ApEn_value", "gsr_SampEn_value",
    ]


def gsr_features_for_segment(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 12
    gsr_signal   = np.nan_to_num(segment, nan=np.nanmedian(segment))
    gsr_filtered = safe_lowpass_1hz(gsr_signal, fs)
    mean_scl = float(np.mean(gsr_signal))
    std_scl  = float(np.std(gsr_signal))
    time     = np.arange(gsr_filtered.size) / float(fs)
    try:
        slope_scl = float(np.polyfit(time, gsr_filtered, 1)[0]) if gsr_filtered.size >= 2 else np.nan
    except Exception:
        slope_scl = np.nan
    locs, _         = find_peaks(gsr_filtered, distance=max(1, int(fs / 2)))
    scr_amplitudes  = gsr_filtered[locs] if locs.size else np.array([])
    scr_count       = int(locs.size)
    mean_scr_amp    = float(np.mean(scr_amplitudes)) if scr_count else np.nan
    scr_latencies   = np.diff(locs) / float(fs)
    mean_scr_lat    = float(np.mean(scr_latencies)) if scr_latencies.size else np.nan
    scr_area        = float(np.sum(scr_amplitudes)) if scr_count else 0.0
    return [mean_scl, std_scl, slope_scl, scr_count, mean_scr_amp, mean_scr_lat, scr_area,
            np.nan, np.nan, np.nan, np.nan, np.nan]


def get_resp_feature_names():
    return [
        "resp_rate_per_min", "resp_inspiration_duration", "resp_expiration_duration",
        "resp_respiration_amplitude", "resp_rate_variability", "resp_amplitude_variability",
        "resp_dominant_frequency", "resp_LF_power", "resp_HF_power", "resp_LF_HF_ratio",
        "resp_ApEn_value", "resp_SampEn_value",
    ]


def resp_features_for_segment(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 12
    resp_signal  = np.nan_to_num(segment, nan=np.nanmedian(segment))
    min_dist     = max(1, int(fs / 0.5))
    peak_locs,   _ = find_peaks( resp_signal, distance=min_dist)
    trough_locs, _ = find_peaks(-resp_signal, distance=min_dist)
    n = min(peak_locs.size, trough_locs.size)
    peak_locs   = peak_locs[:n]
    trough_locs = trough_locs[:n]
    peaks_vals  = resp_signal[peak_locs]  if n else np.array([])
    trough_vals = resp_signal[trough_locs] if n else np.array([])
    resp_rate_per_min      = float(n / (resp_signal.size / float(fs)) * 60.0) if resp_signal.size else 0.0
    respiration_amplitude  = float(np.mean(peaks_vals - trough_vals)) if n else np.nan
    return [resp_rate_per_min, np.nan, np.nan, respiration_amplitude,
            np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]


def extract_features_for_trials(raw, trial_df):
    fs      = float(raw.info["sfreq"])
    eeg_chs  = get_channels_by_type(raw, "eeg")
    ecg_chs  = get_channels_by_type(raw, "ecg")
    gsr_chs  = get_channels_by_type(raw, "gsr")
    resp_chs = get_channels_by_type(raw, "resp")

    if not eeg_chs:
        raise ValueError("No EEG channels found in preprocessed FIF.")

    eeg_blocks = []
    eeg_names  = []
    for ch in eeg_chs:
        sig  = raw.get_data(picks=[ch]).squeeze() * 1e6   # V -> uV
        rows = []
        for _, row in trial_df.iterrows():
            seg = safe_segment(sig, row["window_start_sample"], row["window_end_sample"])
            rows.append(eeg_features_for_segment(seg, fs) if row["valid_window"] else [np.nan] * 14)
        eeg_blocks.append(np.asarray(rows, dtype=float))
        eeg_names.extend(get_eeg_feature_names(ch))

    X_eeg = np.hstack(eeg_blocks) if eeg_blocks else np.empty((len(trial_df), 0))
    eeg_df = pd.DataFrame(X_eeg, columns=eeg_names)

    # ---- Workload EEG features (added) ----
    workload_df = compute_workload_features_for_trials(raw, trial_df)
    workload_df.index = eeg_df.index
    eeg_df = pd.concat([eeg_df, workload_df], axis=1)

    phys_blocks = []
    phys_names  = []

    if ecg_chs:
        sig  = raw.get_data(picks=[ecg_chs[0]]).squeeze()
        vals = [ecg_features_for_segment(safe_segment(sig, r["window_start_sample"], r["window_end_sample"]), fs)
                if r["valid_window"] else [np.nan] * 13
                for _, r in trial_df.iterrows()]
        phys_blocks.append(np.asarray(vals, dtype=float))
    else:
        phys_blocks.append(np.full((len(trial_df), 13), np.nan))
    phys_names.extend(get_ecg_feature_names())

    if resp_chs:
        sig  = raw.get_data(picks=[resp_chs[0]]).squeeze()
        vals = [resp_features_for_segment(safe_segment(sig, r["window_start_sample"], r["window_end_sample"]), fs)
                if r["valid_window"] else [np.nan] * 12
                for _, r in trial_df.iterrows()]
        phys_blocks.append(np.asarray(vals, dtype=float))
    else:
        phys_blocks.append(np.full((len(trial_df), 12), np.nan))
    phys_names.extend(get_resp_feature_names())

    if gsr_chs:
        sig  = raw.get_data(picks=[gsr_chs[0]]).squeeze()
        vals = [gsr_features_for_segment(safe_segment(sig, r["window_start_sample"], r["window_end_sample"]), fs)
                if r["valid_window"] else [np.nan] * 12
                for _, r in trial_df.iterrows()]
        phys_blocks.append(np.asarray(vals, dtype=float))
    else:
        phys_blocks.append(np.full((len(trial_df), 12), np.nan))
    phys_names.extend(get_gsr_feature_names())

    X_phys = np.hstack(phys_blocks)
    return eeg_df, pd.DataFrame(X_phys, columns=phys_names)


# =============================================================================
# CROSS-GENERALISATION
# =============================================================================
def make_file_label(subject, session, task):
    """E.g. ('sub-002', 'ses-a', 'color') -> 'colors_02a'."""
    disp = TASK_DISPLAY.get(task, task)
    num  = str(subject_number(subject)).zfill(2)
    ses  = session.replace("ses-", "")
    return f"{disp}_{num}{ses}"


def load_file_data(fif_path):
    """Load a preprocessed FIF and extract features for all test trials.

    Returns a dict that ALSO contains 'trial_df' so downstream code (plotting)
    can use trial_df['condition'] directly.
    """
    fif_path = Path(fif_path)
    subject, session, task, stem = parse_bids_stem(fif_path)
    design = get_task_design(subject, task)
    label  = make_file_label(subject, session, task)

    print(f"  Loading {fif_path.name}  [{label}]")
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")

    stim_all  = get_annotation_samples(raw, "stimulus")
    stim_test, _ = select_test_stimuli(stim_all, design, stem)
    boundaries    = get_boundary_samples(raw)

    trial_df = build_trial_table(stim_test, raw, design, boundaries,
                                 subject, session, task, stem)
    eeg_df, phys_df = extract_features_for_trials(raw, trial_df)
    y = trial_df["y"].to_numpy(dtype=int)

    n_valid           = int(trial_df["valid_window"].sum())
    n_eeg_candidate   = int(eeg_df.shape[1])
    n_phys_candidate  = int(phys_df.shape[1])
    n_total_candidate = n_eeg_candidate + n_phys_candidate
    print(f"    {len(trial_df)} trials ({n_valid} valid)  |  "
          f"candidate columns extracted: {n_eeg_candidate} EEG + "
          f"{n_phys_candidate} physio = {n_total_candidate} total")
    print("    Final SVM feature counts are pair-specific and are reported "
          "after source non-finite and low-variance dropping.")

    return {
        "path": fif_path, "label": label,
        "subject": subject, "session": session, "task": task, "stem": stem,
        "eeg_df": eeg_df, "phys_df": phys_df, "y": y,
        "trial_df": trial_df,
    }


def _prepare(X_src, X_tgt, feature_names, lowvar_thresh):
    """Drop NaN/non-finite source cols, drop low-variance source cols, fill
    NaN/non-finite target cells with source mean, z-score on source.

    Returns
    -------
    X_src_norm, X_tgt_norm : np.ndarray or None
        Normalised arrays, or (None, None) if no usable columns remain.
    kept_feature_names : list[str]
        Feature names that survived both drops.
    dropped_nonfinite_feature_names : list[str]
        Feature names dropped because the source column contained
        None / NaN / +inf / -inf.
    dropped_lowvar_feature_names : list[str]
        Feature names dropped because the source-column std was below
        lowvar_thresh after the non-finite drop.
    """
    feature_names = list(feature_names)
    n_features = len(feature_names)

    if X_src.shape[1] != n_features:
        raise ValueError(
            f"feature_names length ({n_features}) does not match X_src column "
            f"count ({X_src.shape[1]})"
        )

    X_src = np.asarray(X_src, dtype=float)
    X_tgt = np.asarray(X_tgt, dtype=float)

    # np.isfinite treats NaN, +inf, -inf as non-finite. Cells that were
    # originally None become NaN after astype(float), which is also non-finite.
    nan_mask = np.any(~np.isfinite(X_src), axis=0)
    dropped_nonfinite = [feature_names[i] for i in range(n_features) if nan_mask[i]]

    keep_nan = ~nan_mask
    X_s = X_src[:, keep_nan].copy()
    X_t = X_tgt[:, keep_nan].copy()
    names_after_nan = [feature_names[i] for i in range(n_features) if keep_nan[i]]

    if X_s.shape[1] == 0:
        return None, None, [], dropped_nonfinite, []

    lv = np.std(X_s, axis=0) < lowvar_thresh
    dropped_lowvar = [names_after_nan[i] for i in range(len(names_after_nan)) if lv[i]]
    keep_lv = ~lv
    X_s = X_s[:, keep_lv]
    X_t = X_t[:, keep_lv]
    kept_names = [names_after_nan[i] for i in range(len(names_after_nan)) if keep_lv[i]]

    if X_s.shape[1] == 0:
        return None, None, [], dropped_nonfinite, dropped_lowvar

    src_means = np.mean(X_s, axis=0)
    for j in range(X_t.shape[1]):
        bad = ~np.isfinite(X_t[:, j])
        if bad.any():
            X_t[bad, j] = src_means[j]

    scaler = StandardScaler()
    X_s_norm = scaler.fit_transform(X_s)
    X_t_norm = scaler.transform(X_t)
    return X_s_norm, X_t_norm, kept_names, dropped_nonfinite, dropped_lowvar


def cross_generalize_pair(data_A, data_B):
    """Train linear+RBF SVM on all of A, test on all of B. Returns metrics dict.

    The returned dict always contains 'n_candidate_common_features': the count
    of feature columns that exist in BOTH source and target before any source
    non-finite or low-variance drop. 'n_features' is the count AFTER those
    drops. The two values are distinct on purpose.
    """
    X_A_df = pd.concat([data_A["eeg_df"], data_A["phys_df"]], axis=1)
    X_B_df = pd.concat([data_B["eeg_df"], data_B["phys_df"]], axis=1)

    common = [c for c in X_A_df.columns if c in X_B_df.columns]
    n_candidate_common_features = int(len(common))

    if not common:
        return {
            "error": "no common features between source and target",
            "n_candidate_common_features": n_candidate_common_features,
            "n_features": 0,
            "kept_features": [],
            "n_dropped_nonfinite": 0,
            "n_dropped_lowvar": 0,
        }

    X_A_raw = X_A_df[common].to_numpy(dtype=float)
    X_B_raw = X_B_df[common].to_numpy(dtype=float)
    y_A, y_B = data_A["y"], data_B["y"]

    X_A_norm, X_B_norm, kept_names, dropped_nonfinite, dropped_lowvar = _prepare(
        X_A_raw, X_B_raw, common, PHYSIO_LOWVAR_THRESHOLD
    )

    if X_A_norm is None:
        return {
            "error": "no usable features after NaN/low-var drop",
            "n_candidate_common_features": n_candidate_common_features,
            "n_features": 0,
            "kept_features": [],
            "n_dropped_nonfinite": len(dropped_nonfinite),
            "n_dropped_lowvar": len(dropped_lowvar),
        }
    if len(np.unique(y_A)) < 2:
        return {
            "error": "source has only one class label",
            "n_candidate_common_features": n_candidate_common_features,
            "n_features": int(X_A_norm.shape[1]),
            "kept_features": kept_names,
            "n_dropped_nonfinite": len(dropped_nonfinite),
            "n_dropped_lowvar": len(dropped_lowvar),
        }

    out = {
        "n_candidate_common_features": n_candidate_common_features,
        "n_features": int(X_A_norm.shape[1]),
        "kept_features": kept_names,
        "n_dropped_nonfinite": len(dropped_nonfinite),
        "n_dropped_lowvar": len(dropped_lowvar),
    }
    for kernel, kw in [("linear", {"C": 1.0}),
                       ("rbf",    {"C": 1.0, "gamma": "scale"})]:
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


def _plot_matrix(matrix, labels, title, out_path, vmin=0.4, vmax=1.0):
    n      = len(labels)
    fig_w  = max(10, n * 0.22)
    fig_h  = max(7,  n * 0.18)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    if _HAVE_SEABORN:
        sns.heatmap(matrix, ax=ax, xticklabels=labels, yticklabels=labels,
                    cmap="jet", vmin=vmin, vmax=vmax, linewidths=0,
                    cbar_kws={"shrink": 0.5, "label": "balanced accuracy"})
    else:
        im = ax.imshow(matrix, cmap="jet", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=6)
        plt.colorbar(im, ax=ax, shrink=0.5, label="balanced accuracy")

    # Draw task-group separator lines
    prev = None
    for k, lbl in enumerate(labels):
        cur = lbl.split("_")[0]
        if prev is not None and cur != prev:
            ax.axhline(k, color="black", linewidth=1.5)
            ax.axvline(k, color="black", linewidth=1.5)
        prev = cur

    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel("data",  fontsize=10)
    ax.set_ylabel("model", fontsize=10)
    ax.tick_params(axis="x", labelsize=6, rotation=90)
    ax.tick_params(axis="y", labelsize=6, rotation=0)

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# =============================================================================
# GENERAL "ALL COMPUTED FEATURE" GROUP PLOTS (added)
# =============================================================================
def _is_placeholder_feature(name):
    """Return True if `name` matches one of the hard-coded placeholder
    patterns produced by the current feature extraction code.
    """
    s = str(name)
    if s in NON_EEG_PLACEHOLDER_FEATURES:
        return True
    for prefix in EEG_PLACEHOLDER_PREFIXES:
        if s.startswith(prefix):
            return True
    return False


def _get_feature_modality(name):
    """Return modality label for a feature: 'EEG' / 'ECG' / 'GSR' / 'RESP' /
    'UNKNOWN'.

    Workload EEG features (workload_*) and EEG channel features
    (theta_power_*, alpha_power_*, beta_power_*, and the EEG placeholder
    families) are classified as EEG. Anything that does not match any known
    pattern returns 'UNKNOWN'.
    """
    s = str(name)
    if s.startswith("ecg_"):
        return "ECG"
    if s.startswith("gsr_"):
        return "GSR"
    if s.startswith("resp_"):
        return "RESP"
    if s.startswith("workload_"):
        return "EEG"
    for prefix in EEG_NON_PLACEHOLDER_PREFIXES:
        if s.startswith(prefix):
            return "EEG"
    for prefix in EEG_PLACEHOLDER_PREFIXES:
        if s.startswith(prefix):
            return "EEG"
    return "UNKNOWN"


def _sanitize_feature_name_for_filename(name):
    """Make a feature name safe to use inside a Windows/Unix file path."""
    s = str(name)
    s = s.replace("/", "_over_")
    s = s.replace(" ", "_")
    # Remove characters that are invalid in Windows file names.
    s = re.sub(r'[<>:"\\|?*]', "_", s)
    # Collapse repeated underscores.
    s = re.sub(r"_+", "_", s)
    return s.strip("_") or "feature"


def get_computed_feature_names_for_plotting(all_data):
    """Return a sorted list of computed (non-placeholder) feature names that
    have at least one finite value across all loaded files.

    Features are gathered from both eeg_df and phys_df of every loaded file.
    Hard-coded placeholder feature names are excluded.
    """
    name_to_has_finite = {}

    for d in all_data:
        for df_key in ("eeg_df", "phys_df"):
            df = d.get(df_key)
            if df is None or len(df.columns) == 0:
                continue
            for col in df.columns:
                if _is_placeholder_feature(col):
                    continue
                try:
                    vals = df[col].to_numpy(dtype=float)
                except Exception:
                    # If the column cannot be cast to float, ignore it.
                    continue
                has_finite = bool(np.any(np.isfinite(vals))) if vals.size else False
                name_to_has_finite[col] = name_to_has_finite.get(col, False) or has_finite

    computed = sorted(name for name, hf in name_to_has_finite.items() if hf)
    return computed


def plot_all_computed_features_easy_vs_high(all_data, output_root):
    """Save within-file z-scored Easy vs High load bar plots, one PNG per
    computed (non-placeholder) feature, with one 2x2 subplot per task.

    Normalisation is per file: for each file, all finite valid-trial values of
    the feature are z-scored within the file. Then easy/hard means are
    computed. Bars show mean across files; error bars are SEM across files;
    thin lines connect each file's easy and high points so the within-file
    difference is visible.

    Files where the within-file std is 0 / NaN / non-finite are skipped for
    that feature. Features with no plottable file-level data have an empty
    'no valid data' subplot for every task and are recorded as not plotted
    in the summary CSV.
    """
    output_root = Path(output_root)
    plot_dir = output_root / ALL_COMPUTED_FEATURE_PLOT_DIR_NAME
    plot_dir.mkdir(parents=True, exist_ok=True)

    computed_features = get_computed_feature_names_for_plotting(all_data)
    n_detected = len(computed_features)
    print(f"  Detected {n_detected} computed non-placeholder features.")

    csv_rows = []
    summary_rows = []
    plotted_count = 0

    for feat in computed_features:
        modality = _get_feature_modality(feat)
        entries = {task: [] for task in TASK_ORDER}

        for d in all_data:
            task = d.get("task")
            if task not in TASK_ORDER:
                continue
            trial_df = d.get("trial_df")
            eeg_df   = d.get("eeg_df")
            phys_df  = d.get("phys_df")
            if trial_df is None:
                continue
            if "condition" not in trial_df.columns or "valid_window" not in trial_df.columns:
                continue

            df = None
            if eeg_df is not None and feat in eeg_df.columns:
                df = eeg_df
            elif phys_df is not None and feat in phys_df.columns:
                df = phys_df
            if df is None or len(df) == 0 or len(df) != len(trial_df):
                continue

            try:
                vals = df[feat].to_numpy(dtype=float)
            except Exception:
                continue
            conditions = trial_df["condition"].astype(str).str.strip().str.lower().to_numpy()
            valid      = trial_df["valid_window"].to_numpy(dtype=bool)

            finite_mask = np.isfinite(vals)
            mask_all    = valid & finite_mask
            all_vals    = vals[mask_all]
            if all_vals.size < 2:
                continue

            mean_file = float(np.mean(all_vals))
            std_file  = float(np.std(all_vals, ddof=0))
            if not np.isfinite(std_file) or std_file == 0:
                continue

            z_vals = (vals - mean_file) / std_file
            easy_mask = mask_all & (conditions == EASY)
            hard_mask = mask_all & (conditions == HARD)
            easy_z = z_vals[easy_mask]
            hard_z = z_vals[hard_mask]
            if easy_z.size == 0 or hard_z.size == 0:
                continue

            easy_mean_z = float(np.mean(easy_z))
            hard_mean_z = float(np.mean(hard_z))

            entries[task].append({
                "label":      d.get("label", ""),
                "subject":    d.get("subject", ""),
                "session":    d.get("session", ""),
                "easy_mean":  easy_mean_z,
                "hard_mean":  hard_mean_z,
                "n_easy":     int(easy_z.size),
                "n_hard":     int(hard_z.size),
            })
            csv_rows.append({
                "feature":         feat,
                "modality":        modality,
                "task":            task,
                "subject":         d.get("subject", ""),
                "session":         d.get("session", ""),
                "label":           d.get("label", ""),
                "condition":       "Easy",
                "normalized_mean": easy_mean_z,
                "n_trials_used":   int(easy_z.size),
            })
            csv_rows.append({
                "feature":         feat,
                "modality":        modality,
                "task":            task,
                "subject":         d.get("subject", ""),
                "session":         d.get("session", ""),
                "label":           d.get("label", ""),
                "condition":       "High load",
                "normalized_mean": hard_mean_z,
                "n_trials_used":   int(hard_z.size),
            })

        n_files_valid     = sum(len(entries[t]) for t in TASK_ORDER)
        n_tasks_with_data = sum(1 for t in TASK_ORDER if entries[t])

        if n_files_valid == 0:
            summary_rows.append({
                "feature":  feat,
                "modality": modality,
                "plotted":  False,
                "reason_if_not_plotted":
                    "no file had finite values with positive within-file variance "
                    "for both easy and hard trials",
                "n_files_with_valid_easy_and_high": 0,
                "n_tasks_with_valid_data":          0,
            })
            continue

        try:
            fig, axes = plt.subplots(2, 2, figsize=(11, 8))
            axes_flat = axes.ravel()
            for ax_idx, task in enumerate(TASK_ORDER):
                ax = axes_flat[ax_idx]
                file_entries = entries[task]
                if not file_entries:
                    ax.text(0.5, 0.5, "no valid data",
                            ha="center", va="center",
                            transform=ax.transAxes,
                            fontsize=11, color="dimgray")
                    ax.set_title(f"{TASK_DISPLAY.get(task, task)}")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    continue

                easy_means = np.array([e["easy_mean"] for e in file_entries], dtype=float)
                hard_means = np.array([e["hard_mean"] for e in file_entries], dtype=float)
                n          = easy_means.size

                mean_easy = float(np.mean(easy_means))
                mean_hard = float(np.mean(hard_means))
                sem_easy  = float(np.std(easy_means, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                sem_hard  = float(np.std(hard_means, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

                x_pos = np.array([0, 1])
                ax.bar(x_pos, [mean_easy, mean_hard],
                       yerr=[sem_easy, sem_hard],
                       color=["#4C9F70", "#C0392B"], alpha=0.55,
                       edgecolor="black", capsize=5, width=0.55, zorder=2)

                for entry in file_entries:
                    ax.plot([0, 1], [entry["easy_mean"], entry["hard_mean"]],
                            color="gray", alpha=0.6, linewidth=0.8,
                            marker="o", markersize=4, zorder=3)

                ax.axhline(0.0, color="black", linewidth=0.5, alpha=0.4, zorder=1)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(["Easy", "High load"])
                ax.set_ylabel("Within-file z-scored feature value")
                ax.set_title(f"{TASK_DISPLAY.get(task, task)}  (n={n})")
                ax.grid(True, axis="y", alpha=0.25)

            title = WORKLOAD_FEATURE_TITLES.get(feat, f"{feat} ({modality})")
            fig.suptitle(title, fontsize=13)
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            safe_name = _sanitize_feature_name_for_filename(feat)
            out_png = plot_dir / f"{safe_name}_easy_vs_high_by_task.png"
            fig.savefig(str(out_png), dpi=150, bbox_inches="tight")
            plt.close(fig)
            plotted_count += 1
            summary_rows.append({
                "feature":  feat,
                "modality": modality,
                "plotted":  True,
                "reason_if_not_plotted":            "",
                "n_files_with_valid_easy_and_high": n_files_valid,
                "n_tasks_with_valid_data":          n_tasks_with_data,
            })
        except Exception as exc:
            plt.close("all")
            summary_rows.append({
                "feature":  feat,
                "modality": modality,
                "plotted":  False,
                "reason_if_not_plotted":            f"plot rendering failed: {exc}",
                "n_files_with_valid_easy_and_high": n_files_valid,
                "n_tasks_with_valid_data":          n_tasks_with_data,
            })

    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(
            plot_dir / "normalized_easy_vs_high_all_computed_feature_values.csv",
            index=False,
        )
    pd.DataFrame(summary_rows).to_csv(
        plot_dir / "computed_features_plotted_summary.csv",
        index=False,
    )

    print(f"  Detected {n_detected} computed non-placeholder features.")
    print(f"  Successfully saved plots for {plotted_count} features.")
    print(f"  All computed feature plots saved to: {plot_dir}")


# =============================================================================
# HIGH-LEVEL RUNNERS
# =============================================================================
def run_one_pair(fif_A, fif_B, output_root=None):
    """Load two files, train on A, test on B, print and optionally save results."""
    print(f"\n{'='*72}")
    print("Loading source (train) file:")
    data_A = load_file_data(fif_A)
    print("Loading target (test) file:")
    data_B = load_file_data(fif_B)

    print(f"\n  Source : {data_A['label']}  ({len(data_A['y'])} trials)")
    print(f"  Target : {data_B['label']}  ({len(data_B['y'])} trials)")
    print("  Running cross-generalisation...")

    result = cross_generalize_pair(data_A, data_B)

    print(f"\n{'='*72}")
    print("RESULTS")
    print(f"{'='*72}")
    if "error" in result:
        print(f"  ERROR: {result['error']}")
        print(f"  Candidate common features : {result.get('n_candidate_common_features', 0)}")
        print(f"  Features used             : {result.get('n_features', 0)}")
        print(f"  Dropped (non-finite)      : {result.get('n_dropped_nonfinite', 0)}")
        print(f"  Dropped (low-variance)    : {result.get('n_dropped_lowvar', 0)}")
    else:
        kept = result.get("kept_features", [])
        print(f"  Candidate common features : {result.get('n_candidate_common_features', 0)}  "
              f"(before source NaN/low-var drop)")
        print(f"  Features used             : {result['n_features']}  "
              f"(after source NaN/low-var drop)")
        print(f"  Dropped (non-finite)      : {result.get('n_dropped_nonfinite', 0)}")
        print(f"  Dropped (low-variance)    : {result.get('n_dropped_lowvar', 0)}")
        print(f"  Linear SVM  - accuracy: {result['linear_accuracy']:.3f}   "
              f"balanced accuracy: {result['linear_balanced_accuracy']:.3f}")
        print(f"  RBF SVM     - accuracy: {result['rbf_accuracy']:.3f}   "
              f"balanced accuracy: {result['rbf_balanced_accuracy']:.3f}")
        print(f"\n  Kept feature names ({len(kept)}):")
        for fn in kept:
            print(f"    - {fn}")

    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        fname = f"pair_{data_A['label']}_to_{data_B['label']}.csv"
        pair_record = {
            "source":                      data_A["label"],
            "target":                      data_B["label"],
            "n_candidate_common_features": result.get("n_candidate_common_features", 0),
            "n_features":                  result.get("n_features", 0),
            "n_dropped_nonfinite":         result.get("n_dropped_nonfinite", 0),
            "n_dropped_lowvar":            result.get("n_dropped_lowvar", 0),
            "kept_features":               ";".join(result.get("kept_features", [])),
            "linear_accuracy":             result.get("linear_accuracy", np.nan),
            "linear_balanced_accuracy":    result.get("linear_balanced_accuracy", np.nan),
            "rbf_accuracy":                result.get("rbf_accuracy", np.nan),
            "rbf_balanced_accuracy":       result.get("rbf_balanced_accuracy", np.nan),
            "error":                       result.get("error", ""),
        }
        pd.DataFrame([pair_record]).to_csv(output_root / fname, index=False)
        print(f"  CSV saved: {output_root / fname}")

    return result


def _session_sort_key(session_label):
    """Natural-ish sort key for a 'ses-<token>' label.

    The 'ses-' prefix is stripped, then the remainder is split into runs of
    digits and non-digits so that ses-2 sorts before ses-10, while ses-a still
    sorts before ses-b. This means ses-a < ses-b, ses-1 < ses-2 < ses-10.
    """
    s = str(session_label or "")
    if s.startswith("ses-"):
        s = s[len("ses-"):]
    s = s.lower()
    parts = re.findall(r"\d+|\D+", s)
    key = []
    for part in parts:
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part))
    return tuple(key)


def filter_first_session_files(fifs):
    """Keep only the first-session FIF file for each (subject, task) pair.

    "First session" means the session whose label sorts first under
    _session_sort_key (ses-a before ses-b; ses-1 before ses-10). If a
    subject-task has only one session, that file is kept. Files that fail
    parse_bids_stem are dropped and recorded.

    Returns
    -------
    kept : list[pathlib.Path]
        Sorted list of first-session FIF paths.
    skipped : list[pathlib.Path]
        FIF files that were not the first session for their (subject, task).
    parse_failed : list[tuple[pathlib.Path, str]]
        FIF files whose subject/session/task could not be parsed.
    """
    by_group = {}
    parse_failed = []

    for fif in fifs:
        try:
            subject, session, task, _stem = parse_bids_stem(Path(fif))
        except Exception as exc:
            parse_failed.append((Path(fif), str(exc)))
            continue
        key = (subject, task)
        by_group.setdefault(key, []).append((session, Path(fif)))

    kept = []
    skipped = []
    for (subject, task), items in by_group.items():
        items_sorted = sorted(items, key=lambda x: _session_sort_key(x[0]))
        first_session, first_path = items_sorted[0]
        kept.append(first_path)
        for _ses, p in items_sorted[1:]:
            skipped.append(p)

    kept    = sorted(kept,    key=lambda p: str(p))
    skipped = sorted(skipped, key=lambda p: str(p))
    return kept, skipped, parse_failed


def run_all_pairs(output_root=OUTPUT_ROOT):
    """Load FIRST-SESSION FIF files only, run all N x N ordered pairs, save
    matrix + heatmaps + computed-feature plots.

    Batch mode is restricted to the first session per (subject, task), as
    defined by filter_first_session_files().
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    fifs_all = sorted(PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if not fifs_all:
        raise FileNotFoundError(f"No preprocessed FIF files found under: {PREPROCESSED_ROOT}")

    fifs, skipped_files, parse_failed = filter_first_session_files(fifs_all)

    print(f"\nFound {len(fifs_all)} preprocessed FIF files before first-session filtering.")
    print(f"Keeping {len(fifs)} first-session FIF files only.")
    print(f"Skipped {len(skipped_files)} non-first-session FIF files.")
    if parse_failed:
        print(f"  WARNING: {len(parse_failed)} file(s) could not be parsed and were dropped:")
        for p, exc in parse_failed:
            print(f"    {p}: {exc}")

    if skipped_files:
        try:
            (output_root / "skipped_non_first_session_files.txt").write_text(
                "\n".join(str(p) for p in skipped_files)
            )
            print(f"  Skipped-file list saved: {output_root / 'skipped_non_first_session_files.txt'}")
        except Exception as exc:
            print(f"  WARNING: could not save skipped-file list: {exc}")

    if not fifs:
        raise RuntimeError("No first-session FIF files remain after filtering.")

    print("Step 1/2 - Loading and extracting features from first-session files...")

    all_data, failed_load = [], []
    for fif in fifs:
        try:
            all_data.append(load_file_data(fif))
        except Exception as exc:
            print(f"  WARNING: {fif.name}: {exc}")
            failed_load.append(str(fif))

    if len(all_data) < 2:
        raise RuntimeError(f"Need at least 2 loadable files; only {len(all_data)} succeeded.")

    all_data = _sort_data(all_data)
    labels   = [d["label"] for d in all_data]
    n        = len(all_data)

    print(f"\nStep 2/2 - Running {n}x{n} = {n*n} ordered pairs (first sessions only)...")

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
                "source":                      d_A["label"],
                "target":                      d_B["label"],
                "n_candidate_common_features": res.get("n_candidate_common_features", 0),
                "n_features":                  res.get("n_features", 0),
                "n_dropped_nonfinite":         res.get("n_dropped_nonfinite", 0),
                "n_dropped_lowvar":            res.get("n_dropped_lowvar", 0),
                "kept_features":               ";".join(res.get("kept_features", [])),
                "linear_accuracy":             res.get("linear_accuracy", np.nan),
                "linear_balanced_accuracy":    res.get("linear_balanced_accuracy", np.nan),
                "rbf_accuracy":                res.get("rbf_accuracy", np.nan),
                "rbf_balanced_accuracy":       res.get("rbf_balanced_accuracy", np.nan),
                "error":                       res.get("error", ""),
            })
        print(f"  Row {i+1:>3}/{n}  {d_A['label']}")

    # Save CSVs
    pd.DataFrame(records).to_csv(output_root / "all_pairs.csv", index=False)
    pd.DataFrame(lin_mat, index=labels, columns=labels).to_csv(
        output_root / "matrix_linear_bal_acc.csv")
    pd.DataFrame(rbf_mat, index=labels, columns=labels).to_csv(
        output_root / "matrix_rbf_bal_acc.csv")

    # Save heatmaps
    _plot_matrix(lin_mat, labels, "cross session/subj/task - Linear SVM",
                 output_root / "heatmap_linear.png")
    _plot_matrix(rbf_mat, labels, "cross session/subj/task - RBF SVM",
                 output_root / "heatmap_rbf.png")

    # Save Easy vs High-load group plots for every computed (non-placeholder)
    # feature (EEG, ECG, GSR, RESP) actually present in the loaded data.
    print("\nGenerating all computed feature Easy vs High-load plots...")
    try:
        plot_all_computed_features_easy_vs_high(all_data, output_root)
    except Exception as exc:
        print(f"  WARNING: computed feature plotting failed: {exc}")

    if failed_load:
        (output_root / "load_failures.txt").write_text("\n".join(failed_load))

    print(f"\nDone.  {n} first-session files loaded, {len(failed_load)} failed.")
    print(f"Outputs: {output_root}")


# =============================================================================
# TERMINAL FILE PICKER
# =============================================================================
def _pick_fif_files():
    """Interactive terminal picker returning (fif_A, fif_B)."""
    root = PREPROCESSED_ROOT
    fifs = sorted(root.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif")) if root.exists() else []

    print(f"\n{'='*72}\nCHOOSE TWO FIF FILES\nRoot: {root}\n{'='*72}")
    if fifs:
        for i, p in enumerate(fifs, 1):
            try:
                rel = p.relative_to(root)
            except ValueError:
                rel = p
            print(f"  {i:>3}. {rel}")
        print()
    else:
        print("No FIF files found. Paste full paths.")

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
            if not p.exists():
                print("  File not found.")
                continue
            if p.suffix.lower() != ".fif":
                print("  Not a FIF file.")
                continue
            return p

    fif_A = pick_one("Source (train) file - number or path > ")
    fif_B = pick_one("Target (test)   file - number or path > ")
    return fif_A, fif_B


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import sys

    if not PREPROCESSED_ROOT.exists():
        print(f"PREPROCESSED_ROOT not found: {PREPROCESSED_ROOT}")
        sys.exit(1)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*72}")
    print("CROSS-GENERALISATION ANALYSIS - VARICA BATCH PREPROCESSED FILES")
    print("(workload EEG features + Easy vs High-load plots for ALL computed features)")
    print("(BATCH MODE: first-session files only)")
    print(f"{'='*72}")
    mode = input("Analyze [1] one specific pair  or  [2] all pairs (full matrix)? > ").strip()

    if mode == "2":
        run_all_pairs(OUTPUT_ROOT)
    else:
        fif_A, fif_B = _pick_fif_files()
        run_one_pair(fif_A, fif_B, OUTPUT_ROOT)


duration = 5

print(duration)

