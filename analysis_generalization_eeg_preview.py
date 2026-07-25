"""analysis_generalization.py

Cross-generalisation analysis for preprocessed multimodal CogLoad FIF files.

At start-up you are asked:
  [1] one specific pair  → train on ALL trials from file A, test on ALL trials from file B
  [2] all ordered pairs  → full N×N cross-generalisation matrix saved as CSV + heatmap PNG

Feature pipeline (per pair):
  • Common features between source and target are kept.
  • Columns with any NaN in the SOURCE are dropped.
  • Remaining NaN in TARGET are filled with the source column mean.
  • Z-score normalisation is fit on the source and applied to both.
  • Linear SVM (C=1) and RBF SVM (C=1, gamma='scale') are trained on ALL source trials
    and evaluated on ALL target trials.

Outputs (mode 2):
  cross_generalisation/
    all_pairs.csv                    — one row per (source, target) pair
    matrix_linear_bal_acc.csv        — N×N balanced-accuracy matrix, linear SVM
    matrix_rbf_bal_acc.csv           — N×N balanced-accuracy matrix, RBF SVM
    heatmap_linear.png               — heatmap coloured 0.4–1.0
    heatmap_rbf.png
"""

import re
import warnings
from pathlib import Path

import matplotlib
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
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\preprocessed_data")
OUTPUT_ROOT       = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation")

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
        sig  = raw.get_data(picks=[ch]).squeeze() * 1e6   # V → µV
        rows = []
        for _, row in trial_df.iterrows():
            seg = safe_segment(sig, row["window_start_sample"], row["window_end_sample"])
            rows.append(eeg_features_for_segment(seg, fs) if row["valid_window"] else [np.nan] * 14)
        eeg_blocks.append(np.asarray(rows, dtype=float))
        eeg_names.extend(get_eeg_feature_names(ch))

    X_eeg = np.hstack(eeg_blocks) if eeg_blocks else np.empty((len(trial_df), 0))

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
    return (pd.DataFrame(X_eeg,  columns=eeg_names),
            pd.DataFrame(X_phys, columns=phys_names))


# =============================================================================
# CROSS-GENERALISATION
# =============================================================================
def make_file_label(subject, session, task):
    """E.g. ('sub-002', 'ses-a', 'color') → 'colors_02a'."""
    disp = TASK_DISPLAY.get(task, task)
    num  = str(subject_number(subject)).zfill(2)
    ses  = session.replace("ses-", "")
    return f"{disp}_{num}{ses}"


def load_file_data(fif_path):
    """Load a preprocessed FIF and extract features for all test trials."""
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

    n_valid = int(trial_df["valid_window"].sum())
    print(f"    {len(trial_df)} trials ({n_valid} valid)  |  "
          f"{eeg_df.shape[1]} EEG + {phys_df.shape[1]} physio features")

    return {
        "path": fif_path, "label": label,
        "subject": subject, "session": session, "task": task, "stem": stem,
        "eeg_df": eeg_df, "phys_df": phys_df, "y": y,
    }


def _prepare(X_src, X_tgt, lowvar_thresh):
    """Drop NaN/low-var cols (from src), fill NaN in tgt, z-score normalise on src."""
    nan_mask = np.any(~np.isfinite(X_src), axis=0)
    X_s = X_src[:, ~nan_mask].copy()
    X_t = X_tgt[:, ~nan_mask].copy()
    if X_s.shape[1] == 0:
        return None, None

    lv  = np.std(X_s, axis=0) < lowvar_thresh
    X_s = X_s[:, ~lv]
    X_t = X_t[:, ~lv]
    if X_s.shape[1] == 0:
        return None, None

    src_means = np.mean(X_s, axis=0)
    for j in range(X_t.shape[1]):
        bad = ~np.isfinite(X_t[:, j])
        if bad.any():
            X_t[bad, j] = src_means[j]

    scaler = StandardScaler()
    return scaler.fit_transform(X_s), scaler.transform(X_t)


def cross_generalize_pair(data_A, data_B):
    """Train linear+RBF SVM on all of A, test on all of B. Returns metrics dict."""
    X_A_df = pd.concat([data_A["eeg_df"], data_A["phys_df"]], axis=1)
    X_B_df = pd.concat([data_B["eeg_df"], data_B["phys_df"]], axis=1)

    common = [c for c in X_A_df.columns if c in X_B_df.columns]
    if not common:
        return {"error": "no common features between source and target"}

    X_A_raw = X_A_df[common].to_numpy(dtype=float)
    X_B_raw = X_B_df[common].to_numpy(dtype=float)
    y_A, y_B = data_A["y"], data_B["y"]

    X_A_norm, X_B_norm = _prepare(X_A_raw, X_B_raw, PHYSIO_LOWVAR_THRESHOLD)
    if X_A_norm is None:
        return {"error": "no usable features after NaN/low-var drop"}
    if len(np.unique(y_A)) < 2:
        return {"error": "source has only one class label"}

    out = {"n_features": int(X_A_norm.shape[1])}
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
    else:
        print(f"  Features used  : {result['n_features']}")
        print(f"  Linear SVM  — accuracy: {result['linear_accuracy']:.3f}   "
              f"balanced accuracy: {result['linear_balanced_accuracy']:.3f}")
        print(f"  RBF SVM     — accuracy: {result['rbf_accuracy']:.3f}   "
              f"balanced accuracy: {result['rbf_balanced_accuracy']:.3f}")

    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        fname = f"pair_{data_A['label']}_to_{data_B['label']}.csv"
        pd.DataFrame([{"source": data_A["label"], "target": data_B["label"],
                       **{k: v for k, v in result.items() if k != "error"}}]
                     ).to_csv(output_root / fname, index=False)
        print(f"  CSV saved: {output_root / fname}")

    return result


def run_all_pairs(output_root=OUTPUT_ROOT):
    """Load all FIF files once, run all N×N ordered pairs, save matrix + heatmaps."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    fifs = sorted(PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if not fifs:
        raise FileNotFoundError(f"No preprocessed FIF files found under: {PREPROCESSED_ROOT}")

    print(f"\nFound {len(fifs)} preprocessed FIF files.")
    print("Step 1/2 — Loading and extracting features from all files...")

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

    print(f"\nStep 2/2 — Running {n}×{n} = {n*n} ordered pairs...")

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
                **{k: v for k, v in res.items() if k != "error"},
                "error": res.get("error", ""),
            })
        print(f"  Row {i+1:>3}/{n}  {d_A['label']}")

    # Save CSVs
    pd.DataFrame(records).to_csv(output_root / "all_pairs.csv", index=False)
    pd.DataFrame(lin_mat, index=labels, columns=labels).to_csv(
        output_root / "matrix_linear_bal_acc.csv")
    pd.DataFrame(rbf_mat, index=labels, columns=labels).to_csv(
        output_root / "matrix_rbf_bal_acc.csv")

    # Save heatmaps
    _plot_matrix(lin_mat, labels, "cross session/subj/task — Linear SVM",
                 output_root / "heatmap_linear.png")
    _plot_matrix(rbf_mat, labels, "cross session/subj/task — RBF SVM",
                 output_root / "heatmap_rbf.png")

    if failed_load:
        (output_root / "load_failures.txt").write_text("\n".join(failed_load))

    print(f"\nDone.  {n} files loaded, {len(failed_load)} failed.")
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
                print(f"  Choose 1–{len(fifs)}")
                continue
            p = Path(choice)
            if not p.exists():
                print("  File not found.")
                continue
            if p.suffix.lower() != ".fif":
                print("  Not a FIF file.")
                continue
            return p

    fif_A = pick_one("Source (train) file — number or path > ")
    fif_B = pick_one("Target (test)   file — number or path > ")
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
    print("CROSS-GENERALISATION ANALYSIS")
    print(f"{'='*72}")
    mode = input("Analyze [1] one specific pair  or  [2] all pairs (full matrix)? > ").strip()

    if mode == "2":
        run_all_pairs(OUTPUT_ROOT)
    else:
        fif_A, fif_B = _pick_fif_files()

        for fif_path, role in [(fif_A, "Source (train)"), (fif_B, "Target (test)")]:
            print(f"\nLoading EEG preview — {role}: {fif_path.name} ...")
            raw_preview = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")
            raw_preview.plot(
                picks='eeg',
                title=f"{role}  |  {fif_path.name}",
                block=True,
            )
            del raw_preview

        run_one_pair(fif_A, fif_B, OUTPUT_ROOT)
