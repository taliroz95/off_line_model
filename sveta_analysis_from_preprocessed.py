"""
sveta_analysis_from_preprocessed.py

Cognitive-load analysis from preprocessed MNE FIF files.
Matches the methodology described in Sveta's analysis document.

Does NOT preprocess — expects FIF files from OfflinePreprocessing_ClaudeCode_cleaned.py.

EEG features (49 per channel):
  Time-domain  (6): mean, std, skewness, kurtosis, ptp, zero-crossings
  Spectral     (8): delta/theta/alpha/beta/gamma/total bandpower + theta/alpha + beta/(theta+alpha)
  Nonlinear    (3): ApEn, SampEn (signal downsampled to 4 Hz), Higuchi FD
  Wavelet     (25): db4 10-level DWT — approx mean + D5-D10 (mean/var/energy/entropy each)
  Hilbert      (7): theta/alpha/beta log-mean-power + slope + log-theta/alpha-ratio

ECG  features (12): mean/std RR, mean/std HR, mean/std R-amplitude, mean/std QRS,
                    LF/HF/ratio (Welch on RR tachogram), SampEn of RR series
GSR  features (13): mean/std SCL, slope, SCR count/amplitude/latency/area,
                    low/high bandpower, dominant freq, ApEn, SampEn, Higuchi FD
Resp features (13): rate, insp/exp duration, amplitude, rate/amp variability,
                    dominant freq, LF/HF/ratio, ApEn, SampEn, Higuchi FD

Trial windows (start = stim_onset - 0.5 s):
  EEG      → next stim onset  (last trial of block → block boundary)
  ECG      → stim[+2] onset   (last 2 trials of block → block boundary)
  GSR/Resp → stim[+3] onset   (last 3 trials of block → block boundary)

Nested CV  (leave-block-pair-out outer / 5-fold inner):
  Per outer fold (training data only):
    1. Drop NaN columns
    2. Drop low-variance columns (std < LOW_VAR_THRESH = 0.01)
    3. Welch t-test pre-screening → keep top PRESCREENING_N (~600)
    4. LASSO with 5-fold CV → non-zero coeff features, capped at LASSO_MAX_FEATURES (60)
    5. Union with 23 predefined CONSTANT_FEATURES
    6. Z-score normalisation (fit on training only, apply to test)
  Linear SVM: C in {0.01, 0.1, 1, 10}
  RBF SVM:   C in {0.1, 1, 10}, gamma_scale in {0.1, 1, 10}  (gamma = scale/n_features)
  Inner 5-fold CV tunes hyperparameters (feature selection repeated per inner fold).
  Kernel family with higher mean outer balanced accuracy is chosen.
"""

import json
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter, filtfilt, find_peaks, welch, hilbert
from scipy.stats import ttest_ind
from sklearn.linear_model import LassoCV
from sklearn.metrics import balanced_accuracy_score, accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

# =============================================================================
# PATHS  (edit as needed)
# =============================================================================
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\preprocessed_data")
OUTPUT_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\sveta_analysis")

# =============================================================================
# PIPELINE CONSTANTS
# =============================================================================
PRE_STIM_SEC = 0.5      # seconds before stimulus onset where each window starts
ECG_TRAIL    = 2        # ECG window extends N stim periods forward within block
GSR_TRAIL    = 3        # GSR/Resp window extends N stim periods forward within block

LOW_VAR_THRESH     = 0.01
PRESCREENING_N     = 600
LASSO_MAX_FEATURES = 60
INNER_FOLDS        = 5
RANDOM_STATE       = 42

# 23 predefined features always included regardless of LASSO selection.
# Names follow the pattern  "{feature_type}_{channel_name}"  (same as generated names).
# ADJUST THIS LIST to match Sveta's exact constant-feature set.
CONSTANT_FEATURES = [
    "theta_power_Fz",  "alpha_power_Fz",  "beta_power_Fz",
    "theta_power_F3",  "alpha_power_F3",  "beta_power_F3",
    "theta_power_F4",  "alpha_power_F4",  "beta_power_F4",
    "beta_power_Cz",   "beta_power_C3",   "beta_power_C4",
    "alpha_power_Pz",  "alpha_power_P3",  "alpha_power_P4",
    "theta_alpha_ratio_Fz",        "theta_alpha_ratio_Cz",
    "beta_theta_alpha_ratio_Fz",
    "SampEn_Fz",  "SampEn_Cz",  "SampEn_Pz",
    "gamma_power_Fz",  "gamma_power_Cz",
]

# Task designs (key used internally)
_TASK_DESIGNS = {
    "nback":      {"n_blocks": 8, "tpb": 40,
                   "order": ["easy","hard","hard","easy","easy","hard","hard","easy"]},
    "switch":     {"n_blocks": 8, "tpb": 40,
                   "order": ["easy","hard","hard","easy","easy","hard","hard","easy"]},
    "rotation":   {"n_blocks": 8, "tpb": 12,
                   "order": ["easy","hard","hard","easy","easy","hard","hard","easy"]},
    "color_8x16": {"n_blocks": 8, "tpb": 16,
                   "order": ["easy","hard","hard","easy","easy","hard","hard","easy"]},
    "color_6x20": {"n_blocks": 6, "tpb": 20,
                   "order": ["easy","hard","hard","easy","easy","hard"]},
}

# =============================================================================
# BIDS HELPERS
# =============================================================================
def parse_bids_stem(path):
    path = Path(path)
    name = path.name
    stem = name[: -len("_desc-preprocessed_eeg.fif")] if name.endswith("_desc-preprocessed_eeg.fif") else path.stem
    m = re.search(r"(?P<sub>sub-\d+)_(?P<ses>ses-[A-Za-z0-9]+)_task-(?P<task>[^_]+)_run-(?P<run>[^_]+)", stem)
    if m:
        return m.group("sub"), m.group("ses"), m.group("task").lower(), stem
    raise ValueError(f"Cannot parse BIDS stem from: {path}")


def get_design(subject, task):
    subj_num = int(re.search(r"\d+", subject).group())
    task = task.lower()
    if task == "color":
        key = "color_6x20" if subj_num <= 3 else "color_8x16"
    else:
        key = task
    if key not in _TASK_DESIGNS:
        raise ValueError(f"Unknown task key: {key}")
    d = _TASK_DESIGNS[key]
    return d["n_blocks"], d["tpb"], d["order"]


# =============================================================================
# NONLINEAR FEATURE FUNCTIONS
# =============================================================================
def _approx_entropy(x, m=2, r_coeff=0.2):
    x = np.asarray(x, dtype=float).ravel()
    N = x.size
    if N < 2 * (m + 1):
        return np.nan
    tol = r_coeff * x.std(ddof=0)
    if tol == 0:
        return np.nan
    def _phi_v(m_):
        templates = np.array([x[i:i + m_] for i in range(N - m_)])
        C = np.zeros(N - m_)
        for i in range(N - m_):
            d = np.max(np.abs(templates - templates[i]), axis=1)
            C[i] = np.mean(d <= tol)
        return np.mean(np.log(C + 1e-100))
    try:
        phi_m  = _phi_v(m)
        phi_m1 = _phi_v(m + 1)
        return phi_m - phi_m1
    except Exception:
        return np.nan


def _sample_entropy(x, m=2, r_coeff=0.2):
    x = np.asarray(x, dtype=float).ravel()
    N = x.size
    if N < 2 * (m + 2):
        return np.nan
    tol = r_coeff * x.std(ddof=0)
    if tol == 0:
        return np.nan
    def _count(m_):
        cnt = 0
        for i in range(N - m_):
            xi = x[i:i + m_]
            for j in range(i + 1, N - m_):
                if np.max(np.abs(x[j:j + m_] - xi)) < tol:
                    cnt += 1
        return cnt
    try:
        A = _count(m + 1)
        B = _count(m)
        if B == 0:
            return np.nan
        return -np.log(A / B)
    except Exception:
        return np.nan


def _higuchi_fd(x, kmax=10):
    x = np.asarray(x, dtype=float).ravel()
    N = x.size
    if N < 2 * kmax + 1:
        return np.nan
    L_vals, k_vals = [], []
    for k in range(1, kmax + 1):
        Lk = []
        for m in range(1, k + 1):
            idxs = np.arange(m - 1, N, k)
            n = len(idxs)
            if n < 2:
                continue
            Lmk = np.sum(np.abs(np.diff(x[idxs]))) * (N - 1) / (k * (n - 1) * k)
            Lk.append(Lmk)
        if Lk and np.mean(Lk) > 0:
            L_vals.append(np.mean(Lk))
            k_vals.append(k)
    if len(L_vals) < 2:
        return np.nan
    try:
        slope, _ = np.polyfit(np.log(k_vals), np.log(L_vals), 1)
        return -slope
    except Exception:
        return np.nan


def _safe_entropy(fn, x, **kw):
    try:
        v = fn(x, **kw)
        return float(v) if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def _wavelet_entropy(c):
    c = np.asarray(c, dtype=float)
    E = np.sum(c ** 2)
    if E == 0:
        return np.nan
    p = c ** 2 / E
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _safe_butter_bandpass(sig, fs, fl, fh, order=4):
    sig = np.asarray(sig, dtype=float)
    nyq = fs / 2.0
    if fl >= nyq or fh >= nyq or fl <= 0:
        return np.full_like(sig, np.nan)
    padlen = 3 * order * 2
    if sig.size <= padlen:
        return np.full_like(sig, np.nan)
    try:
        b, a = butter(order, [fl / nyq, fh / nyq], btype="band")
        return filtfilt(b, a, sig)
    except Exception:
        return np.full_like(sig, np.nan)


def _safe_welch(x, fs, nperseg, noverlap, nfft):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return np.array([]), np.array([])
    nperseg = int(min(nperseg, x.size))
    if nperseg < 4:
        return np.array([]), np.array([])
    noverlap = int(min(noverlap, nperseg - 1))
    nfft = int(max(nfft, nperseg))
    try:
        return welch(x, fs=float(fs), window="hamming", nperseg=nperseg,
                     noverlap=noverlap, nfft=nfft)
    except Exception:
        return np.array([]), np.array([])


def _bandpower_from_psd(pxx, freqs, band):
    pxx = np.asarray(pxx); freqs = np.asarray(freqs)
    if pxx.size == 0 or freqs.size == 0:
        return np.nan
    mask = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(mask):
        return np.nan
    return float(np.trapezoid(pxx[mask], freqs[mask]))


# =============================================================================
# EEG FEATURE NAMES  (49 per channel)
# =============================================================================
def eeg_feature_names(ch):
    n = str(ch)
    names = [
        # Time-domain (6)
        f"mean_amplitude_{n}", f"std_amplitude_{n}", f"skewness_{n}",
        f"kurtosis_{n}", f"ptp_amplitude_{n}", f"zero_crossings_{n}",
        # Spectral (8)
        f"delta_power_{n}", f"theta_power_{n}", f"alpha_power_{n}",
        f"beta_power_{n}", f"gamma_power_{n}", f"total_power_{n}",
        f"theta_alpha_ratio_{n}", f"beta_theta_alpha_ratio_{n}",
        # Nonlinear (3)
        f"ApEn_{n}", f"SampEn_{n}", f"FD_{n}",
        # Wavelet (25): approx + 6 detail levels × 4
        f"wavelet_approx_mean_{n}",
        f"d5_mean_{n}", f"d5_var_{n}", f"d5_energy_{n}", f"d5_entropy_{n}",
        f"d6_mean_{n}", f"d6_var_{n}", f"d6_energy_{n}", f"d6_entropy_{n}",
        f"d7_mean_{n}", f"d7_var_{n}", f"d7_energy_{n}", f"d7_entropy_{n}",
        f"d8_mean_{n}", f"d8_var_{n}", f"d8_energy_{n}", f"d8_entropy_{n}",
        f"d9_mean_{n}", f"d9_var_{n}", f"d9_energy_{n}", f"d9_entropy_{n}",
        f"d10_mean_{n}", f"d10_var_{n}", f"d10_energy_{n}", f"d10_entropy_{n}",
        # Hilbert (7)
        f"hilbert_theta_logmean_{n}", f"hilbert_theta_slope_{n}",
        f"hilbert_alpha_logmean_{n}", f"hilbert_alpha_slope_{n}",
        f"hilbert_beta_logmean_{n}",  f"hilbert_beta_slope_{n}",
        f"hilbert_log_theta_alpha_ratio_{n}",
    ]
    assert len(names) == 49, f"Expected 49 EEG features, got {len(names)}"
    return names


def eeg_features_for_segment(seg, fs):
    seg = np.asarray(seg, dtype=float).ravel()
    if seg.size < 10 or not np.isfinite(seg).any():
        return [np.nan] * 49

    # --- Time-domain ---
    mean_a = float(np.mean(seg))
    std_a  = float(np.std(seg, ddof=0))
    if std_a > 0:
        skew = float(np.mean(((seg - mean_a) / std_a) ** 3))
        kurt = float(np.mean(((seg - mean_a) / std_a) ** 4))
    else:
        skew, kurt = np.nan, np.nan
    ptp = float(seg.max() - seg.min())
    zc  = int(np.sum(seg[:-1] * seg[1:] < 0))

    # --- Spectral ---
    nperseg  = int(0.5 * fs)
    noverlap = nperseg // 2
    nfft     = int(8 * fs)
    f, pxx = _safe_welch(seg, fs, nperseg, noverlap, nfft)
    delta = _bandpower_from_psd(pxx, f, [0.2, 4.0])
    theta = _bandpower_from_psd(pxx, f, [4.0, 8.0])
    alpha = _bandpower_from_psd(pxx, f, [8.0, 13.0])
    beta  = _bandpower_from_psd(pxx, f, [13.0, 30.0])
    gamma = _bandpower_from_psd(pxx, f, [30.0, 45.0])
    total = _bandpower_from_psd(pxx, f, [0.2, 45.0])
    th_al = (theta / alpha) if (np.isfinite(alpha) and alpha > 0) else np.nan
    be_th_al = (beta / (theta + alpha)) if (np.isfinite(theta) and np.isfinite(alpha)
                                            and (theta + alpha) > 0) else np.nan

    # --- Nonlinear (signal downsampled to 4 Hz) ---
    ds = max(1, int(fs / 4))
    seg_down = seg[::ds]
    apen   = _safe_entropy(_approx_entropy, seg_down)
    sampen = _safe_entropy(_sample_entropy, seg_down)
    fd     = _safe_entropy(_higuchi_fd, seg)   # FD on full signal

    # --- Wavelet: db4, 10 levels ---
    try:
        coeffs = pywt.wavedec(seg, "db4", level=10)
    except Exception:
        coeffs = []
    approx_mean = float(np.mean(coeffs[0])) if coeffs else np.nan
    # Detail levels: coeffs[1]=D10, coeffs[2]=D9, ..., coeffs[6]=D5
    wav_feats = []
    for lvl_idx in range(1, 7):    # indices 1-6 → D10 to D5
        if lvl_idx < len(coeffs):
            c = coeffs[lvl_idx]
            wav_feats += [
                float(np.mean(c)),
                float(np.var(c, ddof=0)),
                float(np.sum(c ** 2)),
                _wavelet_entropy(c),
            ]
        else:
            wav_feats += [np.nan] * 4

    # --- Hilbert: theta, alpha, beta ---
    hil_feats = []
    for (fl, fh) in [(4.0, 8.0), (8.0, 13.0), (13.0, 30.0)]:
        filtered = _safe_butter_bandpass(seg, fs, fl, fh)
        if not np.isfinite(filtered).any():
            hil_feats += [np.nan, np.nan]
            continue
        analytic = hilbert(np.nan_to_num(filtered))
        inst_pow = np.abs(analytic) ** 2
        log_mean = float(np.log(np.mean(inst_pow) + 1e-100))
        t = np.arange(inst_pow.size) / fs
        try:
            slope = float(np.polyfit(t, inst_pow, 1)[0])
        except Exception:
            slope = np.nan
        hil_feats += [log_mean, slope]

    # Log theta/alpha ratio (from Hilbert instantaneous powers)
    log_theta_mean = hil_feats[0]
    log_alpha_mean = hil_feats[2]
    log_th_al = (log_theta_mean - log_alpha_mean) if (np.isfinite(log_theta_mean)
                                                       and np.isfinite(log_alpha_mean)) else np.nan

    out = (
        [mean_a, std_a, skew, kurt, ptp, zc]                     # 6
        + [delta, theta, alpha, beta, gamma, total, th_al, be_th_al]  # 8
        + [apen, sampen, fd]                                      # 3
        + [approx_mean] + wav_feats                               # 1 + 24 = 25
        + hil_feats + [log_th_al]                                 # 6 + 1 = 7
    )
    assert len(out) == 49
    return out


# =============================================================================
# ECG FEATURE NAMES & EXTRACTION  (12)
# =============================================================================
def ecg_feature_names():
    return [
        "ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR",
        "ecg_mean_R_amplitude", "ecg_std_R_amplitude",
        "ecg_mean_QRS_duration", "ecg_std_QRS_duration",
        "ecg_LF_power", "ecg_HF_power", "ecg_LF_HF_ratio",
        "ecg_SampEn_RR",
    ]


def _detect_r_peaks(seg, fs):
    seg = np.asarray(seg, dtype=float).ravel()
    if seg.size < int(fs):
        return np.array([], dtype=int)
    dist = max(1, int(0.4 * fs))
    finite_seg = np.nan_to_num(seg, nan=float(np.nanmedian(seg)))
    # Try fixed threshold first (raw ADC units)
    peaks, _ = find_peaks(finite_seg, height=500, distance=dist)
    if peaks.size >= 2:
        return peaks
    # Adaptive: prominence-based, both polarities
    centered = finite_seg - np.nanmedian(finite_seg)
    scale = np.nanstd(centered)
    if not (np.isfinite(scale) and scale > 0):
        return np.array([], dtype=int)
    prom = 0.5 * scale
    peaks_pos, _ = find_peaks(centered,  distance=dist, prominence=prom)
    peaks_neg, _ = find_peaks(-centered, distance=dist, prominence=prom)
    return peaks_neg if peaks_neg.size > peaks_pos.size else peaks_pos


def ecg_features_for_segment(seg, fs):
    seg = np.asarray(seg, dtype=float).ravel()
    if seg.size < 4 or not np.isfinite(seg).any():
        return [np.nan] * 12

    r_locs = _detect_r_peaks(seg, fs)
    rr = np.diff(r_locs) / float(fs)
    mean_rr = float(np.nanmean(rr))  if rr.size else np.nan
    std_rr  = float(np.nanstd(rr))   if rr.size else np.nan
    hr = 60.0 / rr if rr.size else np.array([])
    mean_hr = float(np.nanmean(hr)) if hr.size else np.nan
    std_hr  = float(np.nanstd(hr))  if hr.size else np.nan

    # R-amplitude
    r_amps = seg[r_locs] if r_locs.size else np.array([])
    mean_ramp = float(np.mean(r_amps)) if r_amps.size else np.nan
    std_ramp  = float(np.std(r_amps))  if r_amps.size else np.nan

    # QRS duration: Q and S around each R
    qrs_durs = []
    for R in r_locs:
        q_start = max(0, R - int(0.04 * fs)); q_end = R
        s_start = R; s_end = min(seg.size, R + int(0.04 * fs))
        if q_end > q_start and s_end > s_start:
            q = q_start + np.argmin(seg[q_start:q_end])
            s = s_start + np.argmin(seg[s_start:s_end])
            qrs_durs.append((s - q) / float(fs))
    qrs_durs = np.array(qrs_durs)
    mean_qrs = float(np.mean(qrs_durs)) if qrs_durs.size else np.nan
    std_qrs  = float(np.std(qrs_durs))  if qrs_durs.size else np.nan

    # LF/HF on RR tachogram (interpolated to 4 Hz)
    lf_power = hf_power = lf_hf = np.nan
    if rr.size >= 4:
        try:
            t_rr  = np.cumsum(rr) - rr[0]
            t_uni = np.arange(0, t_rr[-1], 1.0 / 4.0)
            rr_uni = np.interp(t_uni, t_rr, rr)
            nperseg  = min(len(rr_uni), int(2 * 4))
            f_rr, pxx_rr = _safe_welch(rr_uni, 4.0, nperseg, nperseg // 2, int(8 * 4))
            lf_power = _bandpower_from_psd(pxx_rr, f_rr, [0.04, 0.15])
            hf_power = _bandpower_from_psd(pxx_rr, f_rr, [0.15, 0.40])
            lf_hf = (lf_power / hf_power) if (np.isfinite(hf_power) and hf_power > 0) else np.nan
        except Exception:
            pass

    # Sample entropy of RR series
    sampen_rr = _safe_entropy(_sample_entropy, rr) if rr.size >= 6 else np.nan

    return [mean_rr, std_rr, mean_hr, std_hr,
            mean_ramp, std_ramp, mean_qrs, std_qrs,
            lf_power, hf_power, lf_hf, sampen_rr]


# =============================================================================
# GSR FEATURE NAMES & EXTRACTION  (13)
# =============================================================================
def gsr_feature_names():
    return [
        "gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL",
        "gsr_SCR_count", "gsr_mean_SCR_amplitude", "gsr_mean_SCR_latency", "gsr_SCR_area",
        "gsr_low_band_power", "gsr_high_band_power", "gsr_dominant_frequency",
        "gsr_ApEn", "gsr_SampEn", "gsr_FD",
    ]


def _safe_lp1hz(seg, fs):
    seg = np.asarray(seg, dtype=float).ravel()
    if seg.size < 20 or not np.isfinite(seg).any():
        return seg.copy()
    b, a = butter(4, 1.0 / (float(fs) / 2.0), btype="low")
    padlen = 3 * max(len(a), len(b))
    if seg.size <= padlen:
        return seg.copy()
    try:
        return filtfilt(b, a, seg)
    except Exception:
        return seg.copy()


def gsr_features_for_segment(seg, fs):
    seg = np.asarray(seg, dtype=float).ravel()
    if seg.size < 4 or not np.isfinite(seg).any():
        return [np.nan] * 13

    raw = np.nan_to_num(seg, nan=float(np.nanmedian(seg)))
    filt = _safe_lp1hz(raw, fs)

    mean_scl = float(np.mean(raw))
    std_scl  = float(np.std(raw, ddof=0))

    t = np.arange(filt.size) / float(fs)
    slope = float(np.polyfit(t, filt, 1)[0]) if filt.size >= 2 else np.nan

    locs, _ = find_peaks(filt, distance=max(1, int(fs / 2)))
    scr_amps = filt[locs] if locs.size else np.array([])
    scr_count = int(locs.size)
    mean_scr_amp = float(np.mean(scr_amps)) if scr_count else np.nan
    scr_lat = np.diff(locs) / float(fs)
    mean_lat = float(np.mean(scr_lat)) if scr_lat.size else np.nan
    scr_area = float(np.sum(scr_amps)) if scr_count else 0.0

    # Spectral
    nperseg = int(min(filt.size, 2 * fs))
    f, pxx = _safe_welch(filt, fs, nperseg, nperseg // 2, int(8 * fs))
    low_bp = _bandpower_from_psd(pxx, f, [0.05, 0.20])
    high_bp = _bandpower_from_psd(pxx, f, [0.20, 0.50])
    dom_f = float(f[np.nanargmax(pxx)]) if pxx.size else np.nan

    # Nonlinear
    ds = max(1, int(fs / 8))
    seg_down = filt[::ds]
    apen   = _safe_entropy(_approx_entropy, seg_down)
    sampen = _safe_entropy(_sample_entropy, seg_down)
    fd     = _safe_entropy(_higuchi_fd, seg_down)

    return [mean_scl, std_scl, slope, scr_count, mean_scr_amp, mean_lat, scr_area,
            low_bp, high_bp, dom_f, apen, sampen, fd]


# =============================================================================
# RESPIRATION FEATURE NAMES & EXTRACTION  (13)
# =============================================================================
def resp_feature_names():
    return [
        "resp_rate_per_min", "resp_inspiration_duration", "resp_expiration_duration",
        "resp_amplitude", "resp_rate_variability", "resp_amplitude_variability",
        "resp_dominant_frequency", "resp_LF_power", "resp_HF_power", "resp_LF_HF_ratio",
        "resp_ApEn", "resp_SampEn", "resp_FD",
    ]


def resp_features_for_segment(seg, fs):
    seg = np.asarray(seg, dtype=float).ravel()
    if seg.size < 4 or not np.isfinite(seg).any():
        return [np.nan] * 13

    raw = np.nan_to_num(seg, nan=float(np.nanmedian(seg)))
    min_dist = max(1, int(fs / 0.5))
    peak_locs,   _ = find_peaks(raw,  distance=min_dist)
    trough_locs, _ = find_peaks(-raw, distance=min_dist)

    n = min(peak_locs.size, trough_locs.size)
    peak_locs   = peak_locs[:n]
    trough_locs = trough_locs[:n]

    peak_vals   = raw[peak_locs]   if n else np.array([])
    trough_vals = raw[trough_locs] if n else np.array([])

    rate = (peak_locs.size / (raw.size / float(fs))) * 60.0 if raw.size else 0.0

    if peak_locs.size > 1:
        ipd = np.diff(peak_locs) / float(fs)
        insp_dur  = float(np.mean(ipd))
        rate_var  = float(np.std(ipd) / (np.mean(ipd) + 1e-12))
    else:
        insp_dur = rate_var = np.nan

    if trough_locs.size > 1:
        trd = np.diff(trough_locs) / float(fs)
        exp_dur = float(np.mean(trd))
    else:
        exp_dur = np.nan

    amp_vals = peak_vals - trough_vals if n else np.array([])
    amplitude  = float(np.mean(amp_vals)) if amp_vals.size else np.nan
    amp_var    = float(np.std(amp_vals) / (np.mean(amp_vals) + 1e-12)) if amp_vals.size > 1 else np.nan

    # Spectral
    nperseg = int(min(raw.size, 2 * fs))
    f, pxx = _safe_welch(raw, fs, nperseg, nperseg // 2, int(8 * fs))
    mask = (f >= 0.1) & (f <= 0.5)
    dom_f = float(f[mask][np.nanargmax(pxx[mask])]) if np.any(mask) else np.nan
    lf_power = _bandpower_from_psd(pxx, f, [0.1, 0.2])
    hf_power = _bandpower_from_psd(pxx, f, [0.2, 0.5])
    lf_hf = (lf_power / hf_power) if (np.isfinite(hf_power) and hf_power > 0) else np.nan

    # Nonlinear
    ds = max(1, int(fs / 8))
    seg_down = raw[::ds]
    apen   = _safe_entropy(_approx_entropy, seg_down)
    sampen = _safe_entropy(_sample_entropy, seg_down)
    fd     = _safe_entropy(_higuchi_fd, seg_down)

    return [rate, insp_dur, exp_dur, amplitude, rate_var, amp_var,
            dom_f, lf_power, hf_power, lf_hf, apen, sampen, fd]


# =============================================================================
# ANNOTATION / BOUNDARY HELPERS
# =============================================================================
def _get_annotation_samples(raw, desc="stimulus"):
    wanted = desc.strip().lower()
    descs  = [str(d).strip().lower() for d in raw.annotations.description]
    onsets = np.asarray(raw.annotations.onset, dtype=float)
    idx = [i for i, d in enumerate(descs) if d == wanted]
    if not idx:
        raise ValueError(f"No annotation '{desc}'. Available: {sorted(set(descs))}")
    samps = raw.time_as_index(onsets[idx], use_rounding=True)
    samps = np.asarray(samps, dtype=int) - raw.first_samp
    samps = samps[(samps >= 0) & (samps < raw.n_times)]
    samps = np.unique(samps)
    samps.sort()
    return samps


def _get_boundary_samples(raw):
    descs  = [str(d).strip().lower() for d in raw.annotations.description]
    onsets = np.asarray(raw.annotations.onset, dtype=float)
    idx = [i for i, d in enumerate(descs) if "boundary" in d or d.startswith("bad")]
    if not idx:
        return np.array([], dtype=int)
    samps = raw.time_as_index(onsets[idx], use_rounding=True)
    samps = np.asarray(samps, dtype=int) - raw.first_samp
    samps = samps[(samps >= 0) & (samps < raw.n_times)]
    samps = np.unique(samps)
    samps.sort()
    return samps


# =============================================================================
# TRIAL TABLE  (block-aware windows)
# =============================================================================
def build_trial_table(raw, subject, session, task, stem):
    """Build one row per test trial with per-modality window bounds."""
    n_blocks, tpb, block_order = get_design(subject, task)
    fs = float(raw.info["sfreq"])
    pre_samp = int(round(PRE_STIM_SEC * fs))

    all_stims = _get_annotation_samples(raw, "stimulus")
    boundaries = _get_boundary_samples(raw)

    expected = n_blocks * tpb
    if len(all_stims) == expected:
        stims = all_stims
    elif len(all_stims) > expected:
        stims = all_stims[-expected:]
    else:
        raise ValueError(f"{stem}: {len(all_stims)} stimuli, expected {expected}")

    # Block-end samples: boundary after each block's last trial, or raw.n_times
    block_ends = []
    for b in range(n_blocks):
        last_stim = stims[(b + 1) * tpb - 1]
        following = boundaries[boundaries > last_stim]
        block_ends.append(int(following[0]) if following.size else int(raw.n_times))

    rows = []
    for trial_zero in range(expected):
        block_idx     = trial_zero // tpb          # 0-based
        trial_in_blk  = trial_zero % tpb           # 0-based within block
        condition     = block_order[block_idx]
        y             = 0 if condition == "easy" else 1
        block_pair    = block_idx // 2             # 0-based pair index (for CV)

        start_samp = int(stims[trial_zero]) - pre_samp
        start_samp = max(0, start_samp)
        blk_end    = block_ends[block_idx]

        # EEG window: current stim → next stim within block, else block end
        next_in_blk = trial_in_blk + 1
        if next_in_blk < tpb:
            eeg_end = int(stims[block_idx * tpb + next_in_blk])
        else:
            eeg_end = blk_end

        # ECG window: current stim → stim[+ECG_TRAIL] within block, else block end
        ecg_next = trial_in_blk + ECG_TRAIL
        if ecg_next < tpb:
            ecg_end = int(stims[block_idx * tpb + ecg_next])
        else:
            ecg_end = blk_end

        # GSR/Resp window: current stim → stim[+GSR_TRAIL] within block, else block end
        gsr_next = trial_in_blk + GSR_TRAIL
        if gsr_next < tpb:
            gsr_end = int(stims[block_idx * tpb + gsr_next])
        else:
            gsr_end = blk_end

        rows.append({
            "subject": subject, "session": session, "task": task, "stem": stem,
            "trial_index": trial_zero + 1,
            "block": block_idx + 1,
            "trial_in_block": trial_in_blk + 1,
            "block_pair": block_pair,
            "condition": condition,
            "y": y,
            "stim_sample": int(stims[trial_zero]),
            "eeg_start": start_samp, "eeg_end": eeg_end,
            "ecg_start": start_samp, "ecg_end": ecg_end,
            "gsr_start": start_samp, "gsr_end": gsr_end,
        })

    return pd.DataFrame(rows)


# =============================================================================
# FEATURE ASSEMBLY
# =============================================================================
def _safe_seg(sig, start, end):
    x = np.asarray(sig, dtype=float).ravel()
    start = max(0, int(start))
    end   = min(int(end), x.size)
    if end <= start:
        return np.array([], dtype=float)
    return x[start:end]


def _ch_type_names(raw, mne_type):
    return [n for n, t in zip(raw.ch_names, raw.get_channel_types()) if t == mne_type]


def extract_all_features(raw, trial_df):
    """Return (eeg_df, phys_df) with one row per trial."""
    fs = float(raw.info["sfreq"])
    eeg_chs  = _ch_type_names(raw, "eeg")
    ecg_chs  = _ch_type_names(raw, "ecg")
    gsr_chs  = _ch_type_names(raw, "gsr")
    resp_chs = _ch_type_names(raw, "resp")

    if not eeg_chs:
        raise ValueError("No EEG channels found in FIF.")

    print(f"    EEG:{len(eeg_chs)}  ECG:{len(ecg_chs)}  GSR:{len(gsr_chs)}  Resp:{len(resp_chs)}")

    # --- EEG features (49 per channel, data in µV) ---
    eeg_blocks = []
    eeg_names  = []
    for ch in eeg_chs:
        sig = raw.get_data(picks=[ch]).squeeze() * 1e6  # V → µV
        rows = []
        for _, row in trial_df.iterrows():
            seg = _safe_seg(sig, row["eeg_start"], row["eeg_end"])
            rows.append(eeg_features_for_segment(seg, fs))
        eeg_blocks.append(np.array(rows, dtype=float))
        eeg_names.extend(eeg_feature_names(ch))
    X_eeg = np.hstack(eeg_blocks)

    # --- Physio features ---
    phys_blocks = []
    phys_names  = []

    # ECG
    if ecg_chs:
        sig = raw.get_data(picks=[ecg_chs[0]]).squeeze()
        rows = [ecg_features_for_segment(_safe_seg(sig, r["ecg_start"], r["ecg_end"]), fs)
                for _, r in trial_df.iterrows()]
    else:
        rows = [[np.nan] * 12] * len(trial_df)
    phys_blocks.append(np.array(rows, dtype=float))
    phys_names.extend(ecg_feature_names())

    # GSR
    if gsr_chs:
        sig = raw.get_data(picks=[gsr_chs[0]]).squeeze()
        rows = [gsr_features_for_segment(_safe_seg(sig, r["gsr_start"], r["gsr_end"]), fs)
                for _, r in trial_df.iterrows()]
    else:
        rows = [[np.nan] * 13] * len(trial_df)
    phys_blocks.append(np.array(rows, dtype=float))
    phys_names.extend(gsr_feature_names())

    # Respiration
    if resp_chs:
        sig = raw.get_data(picks=[resp_chs[0]]).squeeze()
        rows = [resp_features_for_segment(_safe_seg(sig, r["gsr_start"], r["gsr_end"]), fs)
                for _, r in trial_df.iterrows()]
    else:
        rows = [[np.nan] * 13] * len(trial_df)
    phys_blocks.append(np.array(rows, dtype=float))
    phys_names.extend(resp_feature_names())

    X_phys = np.hstack(phys_blocks)

    # Combine EEG + physio into one matrix
    X_all   = np.hstack([X_eeg, X_phys])
    all_names = eeg_names + phys_names

    eeg_df  = pd.DataFrame(X_eeg,  columns=eeg_names)
    phys_df = pd.DataFrame(X_phys, columns=phys_names)
    full_df = pd.DataFrame(X_all,  columns=all_names)
    return eeg_df, phys_df, full_df, all_names


# =============================================================================
# FEATURE SELECTION  (run on training data only)
# =============================================================================
def select_features(X_train, y_train, feature_names, available_constant):
    """
    Returns selected column indices (into X_train) and their names.
    Steps: NaN-drop → low-var → t-test prescreening → LASSO → union with constants.
    """
    names = list(feature_names)
    n_feat = X_train.shape[1]

    # 1. Drop NaN columns
    nan_mask = np.any(~np.isfinite(X_train), axis=0)
    keep = ~nan_mask
    X = X_train[:, keep]
    kept_names = [names[i] for i in range(n_feat) if keep[i]]
    orig_idx   = np.where(keep)[0]

    if X.shape[1] == 0:
        return np.array([], dtype=int), []

    # 2. Drop low-variance columns
    std_mask = np.std(X, axis=0, ddof=0) >= LOW_VAR_THRESH
    X = X[:, std_mask]
    orig_idx   = orig_idx[std_mask]
    kept_names = [kept_names[i] for i in range(len(kept_names)) if std_mask[i]]

    if X.shape[1] == 0:
        return np.array([], dtype=int), []

    # 3. Welch t-test prescreening → top PRESCREENING_N
    t_stats = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        easy = X[y_train == 0, j]
        hard = X[y_train == 1, j]
        if easy.size < 2 or hard.size < 2:
            t_stats[j] = 0.0
            continue
        t, _ = ttest_ind(easy, hard, equal_var=False)
        t_stats[j] = 0.0 if not np.isfinite(t) else abs(t)

    n_pre = min(PRESCREENING_N, X.shape[1])
    pre_idx = np.argsort(t_stats)[-n_pre:]
    X_pre = X[:, pre_idx]
    orig_idx_pre   = orig_idx[pre_idx]
    kept_names_pre = [kept_names[i] for i in pre_idx]

    # 4. LASSO with 5-fold CV
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_pre)
    try:
        lasso = LassoCV(cv=5, max_iter=20000, n_jobs=1, random_state=RANDOM_STATE)
        lasso.fit(X_scaled, y_train.astype(float))
        nonzero = np.abs(lasso.coef_) > 1e-10
        lasso_local_idx = np.where(nonzero)[0]
    except Exception:
        lasso_local_idx = np.array([], dtype=int)

    # Fallback: top features by correlation if LASSO selects nothing
    if lasso_local_idx.size == 0:
        corrs = np.array([abs(float(np.corrcoef(X_pre[:, j], y_train)[0, 1]))
                          if np.std(X_pre[:, j]) > 0 else 0.0
                          for j in range(X_pre.shape[1])])
        lasso_local_idx = np.argsort(corrs)[-LASSO_MAX_FEATURES:]

    # Cap at LASSO_MAX_FEATURES
    if lasso_local_idx.size > LASSO_MAX_FEATURES:
        # Keep those with highest |coeff|
        coeff_abs = np.abs(lasso.coef_[lasso_local_idx]) if lasso_local_idx.size > 0 else np.array([])
        if coeff_abs.size > 0:
            top = np.argsort(coeff_abs)[-LASSO_MAX_FEATURES:]
            lasso_local_idx = lasso_local_idx[top]
        else:
            lasso_local_idx = lasso_local_idx[:LASSO_MAX_FEATURES]

    lasso_orig_idx = orig_idx_pre[lasso_local_idx]
    lasso_names    = [kept_names_pre[i] for i in lasso_local_idx]

    # 5. Add predefined constant features (if available and not NaN/lowvar)
    const_orig_idx = []
    const_names    = []
    for cname in available_constant:
        if cname in names:
            col_j = names.index(cname)
            if col_j < n_feat and col_j in orig_idx:
                # check it's not NaN or low-var
                local = np.where(orig_idx == col_j)[0]
                if local.size:
                    const_orig_idx.append(col_j)
                    const_names.append(cname)

    # Union
    all_orig = np.union1d(lasso_orig_idx, np.array(const_orig_idx, dtype=int))
    all_names_sel = list({n: None for n in lasso_names + const_names}.keys())  # preserve order, dedup

    return all_orig.astype(int), all_names_sel


# =============================================================================
# INNER CV  (hyperparameter tuning with feature selection repeated per fold)
# =============================================================================
def _inner_cv(X_train, y_train, feature_names, available_constant):
    """Return best (C, kernel) for linear SVM and best (C, gamma_scale) for RBF."""
    skf = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    lin_C_vals  = [0.01, 0.1, 1.0, 10.0]
    rbf_C_vals  = [0.1, 1.0, 10.0]
    rbf_gs_vals = [0.1, 1.0, 10.0]

    lin_scores  = {C: [] for C in lin_C_vals}
    rbf_scores  = {(C, gs): [] for C in rbf_C_vals for gs in rbf_gs_vals}

    for train_idx, val_idx in skf.split(X_train, y_train):
        Xi_tr, yi_tr = X_train[train_idx], y_train[train_idx]
        Xi_va, yi_va = X_train[val_idx],   y_train[val_idx]

        sel_idx, _ = select_features(Xi_tr, yi_tr, feature_names, available_constant)
        if sel_idx.size == 0:
            for C in lin_C_vals:
                lin_scores[C].append(0.5)
            for key in rbf_scores:
                rbf_scores[key].append(0.5)
            continue

        sc = StandardScaler()
        Xs_tr = sc.fit_transform(Xi_tr[:, sel_idx])
        Xs_va = sc.transform(Xi_va[:, sel_idx])
        n_sel = Xs_tr.shape[1]

        for C in lin_C_vals:
            clf = SVC(kernel="linear", C=C, random_state=RANDOM_STATE)
            clf.fit(Xs_tr, yi_tr)
            lin_scores[C].append(balanced_accuracy_score(yi_va, clf.predict(Xs_va)))

        for C in rbf_C_vals:
            for gs in rbf_gs_vals:
                gamma = gs / max(n_sel, 1)
                clf = SVC(kernel="rbf", C=C, gamma=gamma, random_state=RANDOM_STATE)
                clf.fit(Xs_tr, yi_tr)
                rbf_scores[(C, gs)].append(balanced_accuracy_score(yi_va, clf.predict(Xs_va)))

    best_lin_C  = max(lin_C_vals,  key=lambda C: np.mean(lin_scores[C]))
    best_rbf_Cg = max(rbf_scores.keys(), key=lambda k: np.mean(rbf_scores[k]))
    return best_lin_C, best_rbf_Cg


# =============================================================================
# NESTED LEAVE-BLOCK-PAIR-OUT CV
# =============================================================================
def run_nested_cv(X, y, trial_df, feature_names, available_constant):
    """
    Outer: leave one block pair out.
    Inner: 5-fold for hyperparameter tuning.
    Returns per-trial predictions and per-fold metrics.
    """
    pairs = sorted(trial_df["block_pair"].unique())
    n_pairs = len(pairs)

    pred_lin = np.full(len(trial_df), np.nan)
    pred_rbf = np.full(len(trial_df), np.nan)
    fold_results = []

    for held_pair in pairs:
        test_mask  = (trial_df["block_pair"] == held_pair).to_numpy()
        train_mask = ~test_mask

        X_tr, y_tr = X[train_mask], y[train_mask]
        X_te, y_te = X[test_mask],  y[test_mask]

        print(f"    Outer fold: hold-out pair {held_pair+1}/{n_pairs}  "
              f"(train={train_mask.sum()}, test={test_mask.sum()})")

        # Feature selection on training data only
        sel_idx, sel_names = select_features(X_tr, y_tr, feature_names, available_constant)
        print(f"      Selected {len(sel_idx)} features")

        if sel_idx.size == 0:
            print("      WARNING: no features selected — fold skipped")
            fold_results.append({"held_pair": held_pair, "n_features": 0,
                                  "lin_bal_acc": np.nan, "rbf_bal_acc": np.nan})
            continue

        # Z-score: fit on train, apply to test
        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(X_tr[:, sel_idx])
        Xs_te = scaler.transform(X_te[:, sel_idx])
        n_sel = Xs_tr.shape[1]

        # Inner CV for hyperparameter selection
        best_lin_C, (best_rbf_C, best_rbf_gs) = _inner_cv(
            X_tr, y_tr, feature_names, available_constant)
        print(f"      Best linear C={best_lin_C}  "
              f"Best RBF C={best_rbf_C}, gamma_scale={best_rbf_gs}")

        # Train on full outer training set
        clf_lin = SVC(kernel="linear", C=best_lin_C, random_state=RANDOM_STATE)
        clf_lin.fit(Xs_tr, y_tr)
        p_lin = clf_lin.predict(Xs_te)

        clf_rbf = SVC(kernel="rbf", C=best_rbf_C,
                      gamma=best_rbf_gs / max(n_sel, 1), random_state=RANDOM_STATE)
        clf_rbf.fit(Xs_tr, y_tr)
        p_rbf = clf_rbf.predict(Xs_te)

        pred_lin[test_mask] = p_lin
        pred_rbf[test_mask] = p_rbf

        ba_lin = balanced_accuracy_score(y_te, p_lin)
        ba_rbf = balanced_accuracy_score(y_te, p_rbf)
        print(f"      LinSVM bal-acc={ba_lin:.3f}  RBF bal-acc={ba_rbf:.3f}")

        fold_results.append({
            "held_pair": held_pair,
            "n_features": int(n_sel),
            "lin_bal_acc": float(ba_lin),
            "rbf_bal_acc": float(ba_rbf),
            "best_lin_C": best_lin_C,
            "best_rbf_C": best_rbf_C,
            "best_rbf_gs": best_rbf_gs,
            "selected_features": sel_names,
        })

    return pred_lin, pred_rbf, fold_results


# =============================================================================
# FINAL DEPLOYMENT MODEL  (trained on all data)
# =============================================================================
def train_final_model(X, y, feature_names, available_constant, kernel, best_C, best_gs=None):
    """Train on ALL data — normalisation + feature selection + SVM."""
    sel_idx, sel_names = select_features(X, y, feature_names, available_constant)
    if sel_idx.size == 0:
        return None, None, sel_names

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X[:, sel_idx])
    n_sel = Xs.shape[1]

    if kernel == "linear":
        clf = SVC(kernel="linear", C=best_C, random_state=RANDOM_STATE)
    else:
        clf = SVC(kernel="rbf", C=best_C,
                  gamma=best_gs / max(n_sel, 1), random_state=RANDOM_STATE)
    clf.fit(Xs, y)

    model = {
        "scaler": scaler,
        "sel_idx": sel_idx,
        "sel_names": sel_names,
        "clf": clf,
        "kernel": kernel,
        "C": best_C,
        "gamma_scale": best_gs,
    }
    return model, Xs, sel_names


# =============================================================================
# PER-FILE ANALYSIS
# =============================================================================
def analyze_one_fif(fif_path, output_root):
    fif_path = Path(fif_path)
    subject, session, task, stem = parse_bids_stem(fif_path)

    print(f"\n{'='*72}")
    print(f"  {fif_path.name}")
    print(f"  Subject={subject}  Session={session}  Task={task}")
    print(f"{'='*72}")

    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")
    fs  = float(raw.info["sfreq"])
    print(f"  fs={fs} Hz  channels={len(raw.ch_names)}  duration={raw.n_times/fs:.1f}s")

    # Build trial table
    trial_df = build_trial_table(raw, subject, session, task, stem)
    print(f"  Trials: {len(trial_df)}  "
          f"(blocks: {trial_df['block'].nunique()}, pairs: {trial_df['block_pair'].nunique()})")

    # Extract features
    print("  Extracting features...")
    eeg_df, phys_df, full_df, feat_names = extract_all_features(raw, trial_df)
    print(f"  Feature matrix: {full_df.shape[0]} trials × {full_df.shape[1]} features")

    X = full_df.to_numpy(dtype=float)
    y = trial_df["y"].to_numpy(dtype=int)

    # Determine which constant features are present in this dataset
    available_constant = [f for f in CONSTANT_FEATURES if f in feat_names]
    print(f"  Constant features available: {len(available_constant)}/{len(CONSTANT_FEATURES)}")

    # Nested CV
    print("  Running nested leave-block-pair-out CV...")
    pred_lin, pred_rbf, fold_results = run_nested_cv(
        X, y, trial_df, feat_names, available_constant)

    # Overall metrics
    valid = np.isfinite(pred_lin)
    if valid.sum() > 0:
        ba_lin = balanced_accuracy_score(y[valid], pred_lin[valid].astype(int))
        ba_rbf = balanced_accuracy_score(y[valid], pred_rbf[valid].astype(int))
        ac_lin = accuracy_score(y[valid], pred_lin[valid].astype(int))
        ac_rbf = accuracy_score(y[valid], pred_rbf[valid].astype(int))
    else:
        ba_lin = ba_rbf = ac_lin = ac_rbf = np.nan

    print(f"\n  RESULTS:")
    print(f"    Linear SVM  — accuracy={ac_lin:.3f}  balanced_accuracy={ba_lin:.3f}")
    print(f"    RBF    SVM  — accuracy={ac_rbf:.3f}  balanced_accuracy={ba_rbf:.3f}")

    # Choose kernel family
    fold_df = pd.DataFrame(fold_results)
    mean_lin_ba = float(fold_df["lin_bal_acc"].mean()) if "lin_bal_acc" in fold_df.columns else np.nan
    mean_rbf_ba = float(fold_df["rbf_bal_acc"].mean()) if "rbf_bal_acc" in fold_df.columns else np.nan
    chosen_kernel = "rbf" if mean_rbf_ba >= mean_lin_ba else "linear"
    print(f"    Chosen kernel: {chosen_kernel} (lin_ba={mean_lin_ba:.3f}, rbf_ba={mean_rbf_ba:.3f})")

    # Best hyperparameters from fold that had highest bal-acc
    if chosen_kernel == "linear":
        best_row = fold_df.loc[fold_df["lin_bal_acc"].idxmax()]
        best_C, best_gs = float(best_row.get("best_lin_C", 1.0)), None
    else:
        best_row = fold_df.loc[fold_df["rbf_bal_acc"].idxmax()]
        best_C  = float(best_row.get("best_rbf_C", 1.0))
        best_gs = float(best_row.get("best_rbf_gs", 1.0))

    # Train final model on all data
    print("  Training final model on all data...")
    final_model, _, final_feat_names = train_final_model(
        X, y, feat_names, available_constant, chosen_kernel, best_C, best_gs)

    # Final model performance on all data (train-set score — optimistic by design)
    if final_model is not None and len(final_feat_names) > 0:
        Xs_all   = final_model["scaler"].transform(X[:, final_model["sel_idx"]])
        preds_all = final_model["clf"].predict(Xs_all)
        final_acc = float(accuracy_score(y, preds_all))
        final_ba  = float(balanced_accuracy_score(y, preds_all))
        cm = confusion_matrix(y, preds_all, labels=[0, 1])
        print(f"\n  FINAL MODEL ({chosen_kernel.upper()} SVM, C={best_C}"
              + (f", gamma_scale={best_gs}" if best_gs is not None else "") + "):")
        print(f"    Features selected : {len(final_feat_names)}")
        print(f"    Train accuracy    : {final_acc:.3f}")
        print(f"    Train bal-accuracy: {final_ba:.3f}")
        print("    Confusion matrix (rows=true, cols=pred):")
        print(f"      Easy→Easy={cm[0,0]}  Easy→Hard={cm[0,1]}")
        print(f"      Hard→Easy={cm[1,0]}  Hard→Hard={cm[1,1]}")
        print(f"    (Trained on all {len(y)} trials — figures are optimistic)")
        print("\n  CV SUMMARY (honest out-of-sample estimates):")
        for fr in fold_results:
            pair = fr.get("held_pair", "?")
            print(f"    Block-pair {pair+1}: "
                  f"LinSVM={fr.get('lin_bal_acc', float('nan')):.3f}  "
                  f"RBF={fr.get('rbf_bal_acc', float('nan')):.3f}  "
                  f"({fr.get('n_features', '?')} features)")
        print(f"  Mean CV bal-accuracy: LinSVM={mean_lin_ba:.3f}  RBF={mean_rbf_ba:.3f}")
    else:
        print("  WARNING: final model could not be trained (no features selected).")
        final_acc = final_ba = np.nan

    # Attach predictions to trial table
    trial_df["pred_linear"] = np.where(np.isfinite(pred_lin), pred_lin.astype(int), -1)
    trial_df["pred_rbf"]    = np.where(np.isfinite(pred_rbf), pred_rbf.astype(int), -1)
    trial_df["correct_linear"] = (trial_df["pred_linear"] == trial_df["y"]).astype(int)
    trial_df["correct_rbf"]    = (trial_df["pred_rbf"]    == trial_df["y"]).astype(int)

    # Save outputs
    out_dir = Path(output_root) / subject / session / "eeg" / f"{stem}_sveta_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    trial_df.to_csv(out_dir / "trial_predictions.csv", index=False)
    eeg_df.to_csv(out_dir / "features_eeg.csv", index=False)
    phys_df.to_csv(out_dir / "features_physio.csv", index=False)
    fold_df.drop(columns=["selected_features"], errors="ignore").to_csv(
        out_dir / "fold_results.csv", index=False)

    summary = {
        "subject": subject, "session": session, "task": task, "stem": stem,
        "n_trials": int(len(trial_df)),
        "n_features_total": int(full_df.shape[1]),
        "linear_accuracy": float(ac_lin),    "linear_bal_accuracy": float(ba_lin),
        "rbf_accuracy":    float(ac_rbf),    "rbf_bal_accuracy":    float(ba_rbf),
        "chosen_kernel": chosen_kernel,
        "final_n_features": int(len(final_feat_names)) if final_feat_names else 0,
        "fold_mean_lin_ba": float(mean_lin_ba),
        "fold_mean_rbf_ba": float(mean_rbf_ba),
    }
    with open(out_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save feature selection details per fold
    for i, fr in enumerate(fold_results):
        sf = fr.get("selected_features", [])
        if sf:
            pd.DataFrame({"feature": sf}).to_csv(
                out_dir / f"fold{i}_selected_features.csv", index=False)

    print(f"  Saved to: {out_dir}")
    return summary, trial_df, final_model


# =============================================================================
# CROSS-SESSION / CROSS-TASK GENERALISATION
# =============================================================================
def cross_generalisation(participant_summaries, output_root):
    """
    For each participant: for each source (task, session) trained model,
    apply to every other (task, session) dataset.
    Writes a transfer matrix CSV per participant.
    """
    from collections import defaultdict
    by_subj = defaultdict(list)
    for entry in participant_summaries:
        by_subj[entry["subject"]].append(entry)

    all_transfer = []
    for subj, entries in by_subj.items():
        if len(entries) < 2:
            continue
        for src in entries:
            if src.get("final_model") is None:
                continue
            model = src["final_model"]
            for tgt in entries:
                if tgt is src:
                    continue
                # Load target features
                tgt_dir = (Path(output_root) / tgt["subject"] / tgt["session"]
                           / "eeg" / f"{tgt['stem']}_sveta_analysis")
                feat_path = tgt_dir / "features_eeg.csv"
                phys_path = tgt_dir / "features_physio.csv"
                if not feat_path.exists() or not phys_path.exists():
                    continue
                eeg_tgt  = pd.read_csv(feat_path).to_numpy(dtype=float)
                phys_tgt = pd.read_csv(phys_path).to_numpy(dtype=float)
                X_tgt = np.hstack([eeg_tgt, phys_tgt])

                pred_path = tgt_dir / "trial_predictions.csv"
                trial_tgt = pd.read_csv(pred_path)
                y_tgt = trial_tgt["y"].to_numpy(dtype=int)

                sel_idx = model["sel_idx"]
                scaler  = model["scaler"]
                clf     = model["clf"]

                if sel_idx.size == 0 or X_tgt.shape[1] <= sel_idx.max():
                    continue
                try:
                    Xs = scaler.transform(X_tgt[:, sel_idx])
                    preds = clf.predict(Xs)
                    acc = float(accuracy_score(y_tgt, preds))
                    ba  = float(balanced_accuracy_score(y_tgt, preds))
                except Exception:
                    acc = ba = np.nan

                all_transfer.append({
                    "subject":  subj,
                    "source_task": src["task"], "source_session": src["session"],
                    "target_task": tgt["task"], "target_session": tgt["session"],
                    "accuracy": acc, "balanced_accuracy": ba,
                })

    if all_transfer:
        df = pd.DataFrame(all_transfer)
        out = Path(output_root) / "cross_generalisation.csv"
        df.to_csv(out, index=False)
        print(f"\nCross-generalisation saved: {out}")
        return df
    return pd.DataFrame()


# =============================================================================
# BATCH
# =============================================================================
def analyze_all(preprocessed_root=PREPROCESSED_ROOT, output_root=OUTPUT_ROOT):
    preprocessed_root = Path(preprocessed_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    fifs = sorted(preprocessed_root.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if not fifs:
        raise FileNotFoundError(f"No preprocessed FIFs under: {preprocessed_root}")

    print(f"Found {len(fifs)} FIF file(s).")
    all_summaries, failures = [], []

    for fif in fifs:
        try:
            summary, _, final_model = analyze_one_fif(fif, output_root)
            summary["final_model"] = final_model  # carry model for cross-generalisation
            all_summaries.append(summary)
        except Exception as exc:
            import traceback
            print(f"  ERROR: {fif.name}: {exc}")
            traceback.print_exc()
            failures.append({"file": str(fif), "error": str(exc)})

    summary_rows = [{k: v for k, v in s.items() if k != "final_model"}
                    for s in all_summaries]
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(output_root / "all_run_summaries.csv", index=False)

    if failures:
        with open(output_root / "failures.json", "w") as f:
            json.dump(failures, f, indent=2)

    # Cross-session/task generalisation
    if len(all_summaries) > 1:
        cross_generalisation(all_summaries, output_root)

    print(f"\n{'='*72}")
    print(f"Done. Succeeded={len(all_summaries)}, Failed={len(failures)}")
    print(f"Outputs: {output_root}")


# =============================================================================
# SINGLE-FILE PICKER  (same terminal picker as existing analysis code)
# =============================================================================
def choose_one_fif():
    root = Path(PREPROCESSED_ROOT)
    fifs = sorted(root.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif")) if root.exists() else []

    print(f"\n{'='*72}\nCHOOSE PREPROCESSED FIF\nRoot: {root}\n{'='*72}")
    if fifs:
        for i, p in enumerate(fifs, 1):
            try:
                rel = p.relative_to(root)
            except ValueError:
                rel = p
            print(f"  {i:>3}. {rel}")
        print()
    else:
        print("No FIF files found. Paste a full path.")

    while True:
        choice = input("File number or full path > ").strip().strip('"')
        if not choice:
            continue
        if choice.isdigit() and fifs:
            idx = int(choice)
            if 1 <= idx <= len(fifs):
                return fifs[idx - 1]
            print(f"Choose 1–{len(fifs)}")
            continue
        p = Path(choice)
        if not p.exists():
            print("File not found.")
            continue
        if p.suffix.lower() != ".fif":
            print("Not a FIF file.")
            continue
        return p


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import sys
    if not PREPROCESSED_ROOT.exists():
        print(f"PREPROCESSED_ROOT not found: {PREPROCESSED_ROOT}")
        sys.exit(1)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    mode = input("Analyze [1] one file  or  [2] all files? > ").strip()
    if mode == "2":
        analyze_all()
    else:
        fif = choose_one_fif()
        analyze_one_fif(fif, OUTPUT_ROOT)
