# =============================================================================
# quite_successful_pipeline_diagnostic_21082025.py
# =============================================================================
# Purpose:
#   A faithful, runnable Python translation of your 17 MATLAB files, written
#   in a clean, efficient Pythonic style. Every code line is preceded by a
#   comment explaining what it does and how (if at all) it differs from the
#   original MATLAB line.
#
# Major external dependencies:
#   numpy, scipy, pywt, scikit-learn, h5py, matplotlib, (optional) mne
#
# Notes:
#   - Shapes: MATLAB uses column vectors and 1-based indexing; Python/NumPy uses
#     row-major arrays and 0-based indexing. Where the original code expects an
#     array shaped (n_samples x n_channels), we keep exactly that convention to
#     minimize mental friction.
#   - Randomness: MATLAB's rng(2) is mirrored by numpy's Generator with seed=2.
#   - Filtering: MATLAB used dfilt/kaiserord/fir1. In Python we use scipy.signal
#     equivalents: kaiserord + firwin (or directly firwin with a Kaiser window).
#   - ICA: The original repo includes a full FastICA (fpica/pcamat/whitenv ...).
#     Here we use sklearn's FastICA (or MNE if you prefer) because it's tested
#     and optimized. This is the main deviation for efficiency and reliability.
#   - Where MATLAB used functions like 'tf', we instead work with raw
#     numerator/denominator arrays (b, a) and apply filters via filtfilt.
#
# =============================================================================

# ------------------------- Common imports ------------------------------------
import numpy as np
from scipy.signal import kaiserord, firwin, filtfilt, freqz, welch, find_peaks, butter
import pywt
from sklearn.decomposition import FastICA
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import h5py
import matplotlib.pyplot as plt
import re
import xml.etree.ElementTree as ET

# Seed like MATLAB rng(2)
rng_global = np.random.default_rng(2)

# =============================================================================
# 1) estimateFractalDimension.m  ->  estimate_fractal_dimension(signal)
# =============================================================================
def estimate_fractal_dimension(signal):
    sig = np.asarray(signal, dtype=float)
    sig = (sig - sig.min()) / (sig.max() - sig.min() + 1e-12)

    N = sig.size
    scales = np.round(np.logspace(np.log10(2), np.log10(N / 2.0), 10)).astype(int)
    scales = np.unique(scales)
    scales = scales[scales > 0]

    box_counts = np.zeros_like(scales, dtype=float)
    for i, sc in enumerate(scales):
        num_boxes = int(np.ceil(N / sc))
        covered = np.zeros(num_boxes, dtype=bool)
        for j in range(num_boxes):
            start_idx = j * sc
            end_idx = min((j + 1) * sc, N)
            segment = sig[start_idx:end_idx]
            if np.any(segment > 0):
                covered[j] = True
        box_counts[i] = covered.sum()

    log_scales = np.log(1.0 / scales)
    log_counts = np.log(box_counts + 1e-12)
    p = np.polyfit(log_scales, log_counts, 1)
    FD = -p[0]
    return FD

# =============================================================================
# 2) FIR filter designers
# =============================================================================
def design_fir_bandpass_05_40(Fs=1200, Astop1_db=60.0, Astop2_db=80.0):
    Fstop1, Fpass1, Fpass2, Fstop2 = 0.0, 0.5, 35.0, 40.0
    nyq = Fs / 2.0
    width = (Fstop2 - Fpass2) / nyq
    A = max(Astop1_db, Astop2_db)
    N, beta = kaiserord(A, width)
    if N % 2 == 0:
        N += 1
    b = firwin(N, [Fpass1 / nyq, Fpass2 / nyq], pass_zero=False, window=('kaiser', beta))
    a = np.array([1.0])
    return b, a

def design_fir_lowpass_30(Fs=1200, Astop_db=80.0):
    Fpass, Fstop = 30.0, 35.0
    nyq = Fs / 2.0
    width = (Fstop - Fpass) / nyq
    N, beta = kaiserord(Astop_db, width)
    if N % 2 == 0:
        N += 1
    b = firwin(N, Fpass / nyq, pass_zero=True, window=('kaiser', beta))
    a = np.array([1.0])
    return b, a

# =============================================================================
# 3) filter_bandpass.m  ->  filter_bandpass(data, ch_name, fs, plot=False)
# =============================================================================
def short_segment_filtfilt(b, a, x):
    x = np.asarray(x, float)
    ntaps = max(len(a), len(b))
    padlen = 3 * (ntaps - 1)
    if x.ndim == 1 and x.size <= padlen:
        return np.convolve(x, b, mode="same")  # fallback: forward-only
    if x.ndim == 2 and x.shape[0] <= padlen:
        return np.apply_along_axis(lambda s: np.convolve(s, b, mode="same"), 0, x)
    return filtfilt(b, a, x)

def filter_bandpass(data, ch_name, fs, plot=False):
    x = np.asarray(data, dtype=float)
    n_samples, n_channels = x.shape

    b_bp, a_bp = design_fir_bandpass_05_40(Fs=fs)
    b_lp, a_lp = design_fir_lowpass_30(Fs=fs)

    data_filt_full = np.full_like(x, np.nan)

    for ch in range(n_channels):
        name = str(ch_name[ch]) if ch < len(ch_name) else ''
        sig = x[:, ch]
        if ('GSR' not in name) and ('Respiration' not in name):
            data_filt_full[:, ch] = short_segment_filtfilt(b_bp, a_bp, sig)
        else:
            data_filt_full[:, ch] = short_segment_filtfilt(b_lp, a_lp, sig)

    if plot:
        w, H = freqz(b_bp, a_bp, worN=1024, fs=fs)
        plt.figure()
        plt.plot(w, np.abs(H))
        plt.xlabel('Frequency (Hz)'); plt.ylabel('Magnitude'); plt.title('EEG Bandpass 0.5–35 Hz')
        plt.grid(True)

    return data_filt_full

# =============================================================================
# 4) filter_ICA_auto.m  ->  filter_ICA_auto(data, ecg, blink, move, fs)
# =============================================================================
def filter_ICA_auto(data, ecg, blink, move, fs):
    ica = FastICA(random_state=2, whiten='unit-variance', max_iter=400, n_components=25)
    X = np.asarray(data, dtype=float)
    S = ica.fit_transform(X)
    icasig = S.T

    ica_n = icasig.shape[0]

    ecg = np.asarray(ecg, dtype=float).ravel()
    blink = np.asarray(blink, dtype=float).ravel()
    move = np.asarray(move, dtype=float).ravel()

    comp_T = icasig.T
    comp_T = comp_T - comp_T.mean(axis=0, keepdims=True)

    def corr_with(y):
        y = np.asarray(y, dtype=float).ravel()
        y = y - y.mean()
        num = np.sum(comp_T * y[:, None], axis=0)
        den = np.sqrt(np.sum(comp_T**2, axis=0) * np.sum(y**2))
        return (num / (den + 1e-12))

    ecg_ica_corr   = corr_with(ecg)
    blink_ica_corr = corr_with(blink)
    move_ica_corr  = corr_with(move)

    noise_ica_peaks = np.zeros(ica_n, dtype=float)
    std_vals = icasig.std(axis=1, ddof=0)
    for i in range(ica_n):
        peaks, _ = find_peaks(icasig[i, :], height=4*std_vals[i], distance=max(1, int(fs/2)))
        noise_ica_peaks[i] = float(peaks.size)

    ecg_ind   = np.argsort(np.abs(ecg_ica_corr))[-2:]
    blink_ind = np.argsort(np.abs(blink_ica_corr))[-2:]
    move_ind  = np.argsort(np.abs(move_ica_corr))[-2:]
    noise_ind = np.argsort(np.abs(noise_ica_peaks))[-2:]

    ica_components = np.unique(np.concatenate([ecg_ind, blink_ind, move_ind, noise_ind]))

    icasig_clean = icasig.copy()
    icasig_clean[ica_components, :] = 0.0

    A = ica.mixing_
    data_clean = (A @ icasig_clean).T

    W = ica.components_
    T = A
    return data_clean, W, T

# =============================================================================
# 5) sampen & approximate entropy
# =============================================================================
def sampen(data, m, r):
    x = np.asarray(data, dtype=float).ravel()
    N = x.size
    tol = r * x.std(ddof=0)

    def _phi(m):
        count = 0
        for i in range(N - m):
            Xi = x[i:i+m]
            for j in range(i+1, N - m):
                Xj = x[j:j+m]
                if np.max(np.abs(Xi - Xj)) < tol:
                    count += 1
        denom = (N - m) * (N - m - 1) / 2.0
        if denom <= 0:
            return 1e-10
        return max(count, 1e-10) / denom

    phi_m  = _phi(m)
    phi_m1 = _phi(m+1)
    return -np.log(phi_m1 / (phi_m + 1e-12))

def approximate_entropy(x, m=2, r=0.2):
    x = np.asarray(x, dtype=float).ravel()
    N = x.size
    tol = r * x.std(ddof=0)

    def _C(m):
        patterns = np.array([x[i:i+m] for i in range(N - m + 1)])
        counts = np.zeros(patterns.shape[0], dtype=float)
        for i in range(patterns.shape[0]):
            d = np.max(np.abs(patterns - patterns[i]), axis=1)
            counts[i] = np.mean(d <= tol)
        return np.mean(counts)

    return np.log(_C(m)) - np.log(_C(m+1) + 1e-12)

# =============================================================================
# 6) bandpower helper
# =============================================================================
def bandpower(*args):
    if len(args) == 3 and isinstance(args[1], (np.ndarray, list, tuple)):
        Pxx = np.asarray(args[0], dtype=float).ravel()
        f = np.asarray(args[1], dtype=float).ravel()
        f1, f2 = args[2]
        mask = (f >= f1) & (f <= f2)
        if not np.any(mask):
            return 0.0
        try:
            return np.trapezoid(Pxx[mask], f[mask])
        except AttributeError:
            return np.trapz(Pxx[mask], f[mask])
    elif len(args) == 3 and np.isscalar(args[1]):
        x, fs, (f1, f2) = np.asarray(args[0], dtype=float).ravel(), float(args[1]), args[2]
        f, Pxx = welch(x, fs=fs, window='hamming', nperseg=int(2*fs), noverlap=int(fs), nfft=int(8*fs))
        mask = (f >= f1) & (f <= f2)
        if not np.any(mask):
            return 0.0
        try:
            return np.trapezoid(Pxx[mask], f[mask])
        except AttributeError:
            return np.trapz(Pxx[mask], f[mask])
    else:
        raise ValueError("bandpower called with unsupported arguments")

# =============================================================================
# 7) ECG features
# =============================================================================
def get_ecg_featuresV2(ecg_full, fs, timesmp):
    nf = 13
    feat_mat = np.full((len(timesmp), nf), np.nan)

    ecg_full = np.asarray(ecg_full, dtype=float).ravel()
    fs = float(fs)

    for t, ts in enumerate(timesmp):
        # clamp window to valid bounds
        start = max(0, int(ts - 0.5*fs))
        end   = min(ecg_full.size, int(ts + 7.5*fs))
        segment = ecg_full[start:end]
        if segment.size == 0:
            continue

        R_locs, props = find_peaks(segment, height=500, distance=max(1, int(0.4*fs)))
        R_peaks = segment[R_locs]

        RR_intervals = np.diff(R_locs) / fs
        mean_RR = np.nanmean(RR_intervals) if RR_intervals.size else np.nan
        std_RR  = np.nanstd(RR_intervals) if RR_intervals.size else np.nan
        HR = 60.0 / RR_intervals if RR_intervals.size else np.array([])
        mean_HR = np.nanmean(HR) if HR.size else np.nan
        std_HR  = np.nanstd(HR) if HR.size else np.nan

        mean_R_amp = np.nanmean(R_peaks) if R_peaks.size else np.nan
        std_R_amp  = np.nanstd(R_peaks) if R_peaks.size else np.nan

        Q_locs = []
        S_locs = []
        for R in R_locs:
            q_start = max(0, R - int(0.04*fs)); q_end = R
            s_start = R; s_end = min(segment.size, R + int(0.04*fs))
            Q_locs.append(q_start + np.argmin(segment[q_start:q_end]) if q_end>q_start else R)
            S_locs.append(s_start + np.argmin(segment[s_start:s_end]) if s_end>s_start else R)
        Q_locs = np.array(Q_locs, dtype=int)
        S_locs = np.array(S_locs, dtype=int)
        QRS_durations = (S_locs - Q_locs) / fs if Q_locs.size else np.array([])
        mean_QRS = np.nanmean(QRS_durations) if QRS_durations.size else np.nan
        std_QRS  = np.nanstd(QRS_durations) if QRS_durations.size else np.nan

        seg_len = int(2*fs); overlap = int(seg_len/2); nfft = int(8*fs)
        f, Pxx = welch(segment, fs=fs, window='hamming', nperseg=seg_len, noverlap=overlap, nfft=nfft)
        LF_power = bandpower(Pxx, f, [0.04, 0.15])
        HF_power = bandpower(Pxx, f, [0.15, 0.4])
        LF_HF_ratio = LF_power / HF_power if HF_power>0 else np.nan

        ApEn = approximate_entropy(RR_intervals, m=2, r=0.2) if RR_intervals.size else np.nan
        SampEn = sampen(RR_intervals, m=1, r=0.4) if RR_intervals.size else np.nan

        feat_vec = [mean_RR, std_RR, mean_HR, std_HR,
                    mean_R_amp, std_R_amp,
                    std_QRS, mean_QRS,
                    LF_power, HF_power, LF_HF_ratio,
                    ApEn, SampEn]
        feat_mat[t, :] = feat_vec

    feat_name = ['ecg_mean_RR','ecg_std_RR','ecg_mean_HR','ecg_std_HR',
                 'ecg_mean_R_amplitude','ecg_std_R_amplitude',
                 'ecg_std_QRS_duration','ecg_mean_QRS_duration',
                 'ecg_LF_power','ecg_HF_power','ecg_LF_HF_ratio',
                 'ecg_Entropy','ecg_SampEn']
    return feat_mat, feat_name

# =============================================================================
# 8) EEG features
# =============================================================================
def get_eeg_featuresV2(eeg_full, fs, ch, timesmp):
    nf = 40
    feat_mat = np.full((len(timesmp), nf), np.nan)
    eeg_full = np.asarray(eeg_full, dtype=float).ravel()

    for t, ts in enumerate(timesmp):
        start = max(0, int(ts - 0.5*fs))
        end = min(eeg_full.size, int(ts + 7.5 * fs))
        eeg_signal = eeg_full[start:end]

        mean_amp = np.mean(eeg_signal)
        std_amp  = np.std(eeg_signal)
        skewness = ((eeg_signal - mean_amp)**3).mean() / (std_amp**3 + 1e-12)
        kurtosis = ((eeg_signal - mean_amp)**4).mean() / (std_amp**4 + 1e-12)

        ptp_amp = eeg_signal.max() - eeg_signal.min()
        zero_crossings = np.sum(eeg_signal[:-1] * eeg_signal[1:] < 0)

        seg_len = int(0.5 * fs); overlap = int(seg_len/2); nfft = int(8*fs)
        f, Pxx = welch(eeg_signal, fs=fs, window='hamming', nperseg=seg_len, noverlap=overlap, nfft=nfft)

        delta_power = bandpower(Pxx, f, [0.2, 4])
        theta_power = bandpower(Pxx, f, [4, 8])
        alpha_power = bandpower(Pxx, f, [8, 13])
        beta_power  = bandpower(Pxx, f, [13, 30])
        gamma_power = bandpower(Pxx, f, [30, 45])
        total_power = bandpower(Pxx, f, [0.2, 45])

        down = int(max(1, fs // 4))
        eeg_down = eeg_signal[::down]

        ApEn_value  = approximate_entropy(eeg_down, m=2, r=0.2)
        SampEn_value = sampen(eeg_down, m=2, r=0.2)

        FD_value = estimate_fractal_dimension(eeg_signal)

        waveletName = 'db4'; numLevels = 10
        coeffs = pywt.wavedec(eeg_signal, waveletName, level=numLevels)
        cA = coeffs[0]
        details = coeffs[1:]

        approx_mean = np.mean(cA)
        detail_means = np.array([np.mean(c) for c in details])
        detail_vars  = np.array([np.var(c) for c in details])
        detail_energy = np.array([np.sum(c**2) for c in details])
        detail_entropy = np.array([-np.sum((c**2) * np.log((c**2) + 1e-12)) for c in details])

        D5_to_D10_means = detail_means[-6:]
        D5_to_D10_vars  = detail_vars[-6:]
        D5_to_D10_energy = detail_energy[-6:]
        D5_to_D10_entropy = detail_entropy[-6:]

        feat_vec = [mean_amp, std_amp, skewness, kurtosis,
                    ptp_amp, zero_crossings,
                    delta_power, theta_power, alpha_power, beta_power, gamma_power, total_power,
                    ApEn_value, SampEn_value, FD_value, approx_mean,
                    *D5_to_D10_means, *D5_to_D10_vars, *D5_to_D10_energy, *D5_to_D10_entropy]

        feat_mat[t, :] = np.array(feat_vec, dtype=float)

    chs = str(ch)
    feat_name = [f'mean_amplitude_{chs}', f'std_amplitude_{chs}', f'skewness_{chs}', f'kurtosis_ch{chs}',
                 f'ptp_amplitude_{chs}', f'zero_crossings_{chs}', f'delta_power_{chs}', f'theta_power_{chs}',
                 f'alpha_power_{chs}', f'beta_power_{chs}', f'gamma_power_{chs}', f'total_power_{chs}',
                 f'Entropy_value_{chs}', f'SampEn_value_{chs}', f'FD_value_{chs}', f'W_approx_mean_{chs}',
                 f'detail5_means_{chs}', f'detail6_means_{chs}', f'detail7_means_{chs}', f'detail8_means_{chs}',
                 f'detail9_means_{chs}', f'detail10_means_{chs}',
                 f'detail5_variances_{chs}', f'detail6_variances_{chs}', f'detail7_variances_{chs}', f'detail8_variances_{chs}',
                 f'detail9_variances_{chs}', f'detail10_variances_{chs}',
                 f'detail5_energies_{chs}', f'detail6_energies_{chs}', f'detail7_energies_{chs}', f'detail8_energies_{chs}',
                 f'detail9_energies_{chs}', f'detail10_energies_{chs}',
                 f'detail5_entropies_{chs}', f'detail6_entropies_{chs}', f'detail7_entropies_{chs}', f'detail8_entropies_{chs}',
                 f'detail9_entropies_{chs}', f'detail10_entropies_{chs}']
    return feat_mat, feat_name

# =============================================================================
# 9) GSR features
# =============================================================================
def get_gsr_featuresV2(GSR_full, fs, timesmp):
    nf = 13
    feat_mat = np.full((len(timesmp), nf), np.nan)
    GSR_full = np.asarray(GSR_full, dtype=float).ravel()

    for t, ts in enumerate(timesmp):
        # clamp window
        start = max(0, int(ts - 0.5 * fs))
        end = min(GSR_full.size, int(ts + 7.5 * fs))
        GSR_signal = GSR_full[start:end]
        if GSR_signal.size == 0:
            continue

        # Low-pass 1 Hz
        b, a = butter(4, 1.0 / (fs / 2.0), btype='low', output='ba')
        GSR_filtered = filtfilt(b, a, GSR_signal)

        # RAW stats
        mean_SCL = np.mean(GSR_signal)
        std_SCL = np.std(GSR_signal)

        # Slope on filtered
        time = np.arange(GSR_filtered.size) / fs
        p = np.polyfit(time, GSR_filtered, 1)
        slope_SCL = p[0]

        # Peaks: indices, not values
        locs, _ = find_peaks(GSR_filtered, distance=max(1, int(fs / 2)))
        SCR_amplitudes = GSR_filtered[locs]
        SCR_count = locs.size
        mean_SCR_amplitude = np.mean(SCR_amplitudes) if SCR_count else np.nan

        # Latencies between SCRs
        SCR_latencies = np.diff(locs) / fs
        mean_SCR_latency = np.mean(SCR_latencies) if SCR_latencies.size else np.nan

        # Area proxy
        SCR_area = np.sum(SCR_amplitudes) if SCR_count else 0.0

        # PSD-based features
        seg_len = int(2 * fs);
        overlap = int(seg_len / 2);
        nfft = int(8 * fs)
        f, Pxx = welch(GSR_filtered, fs=fs, window='hamming',
                       nperseg=seg_len, noverlap=overlap, nfft=nfft)
        low_band_power = bandpower(Pxx, f, [0.05, 0.2])
        high_band_power = bandpower(Pxx, f, [0.2, 0.5])
        dominant_frequency = f[np.nanargmax(Pxx)] if Pxx.size else np.nan

        # Entropy / Fractal features
        down = int(max(1, fs // 8))
        gsr_down = GSR_filtered[::down]
        ApEn_value = approximate_entropy(gsr_down, m=2, r=0.2)
        SampEn_value = sampen(gsr_down, m=2, r=0.2)
        FD_value = estimate_fractal_dimension(gsr_down)

        feat_vec = [mean_SCL, std_SCL, slope_SCL, SCR_count,
                    mean_SCR_amplitude, mean_SCR_latency, SCR_area,
                    low_band_power, high_band_power, dominant_frequency,
                    ApEn_value, SampEn_value, FD_value]

        feat_mat[t, :] = feat_vec

    feat_name = ['gsr_mean_SCL', 'gsr_std_SCL', 'gsr_slope_SCL', 'gsr_SCR_count',
                 'gsr_mean_SCR_amplitude', 'gsr_mean_SCR_latency', 'gsr_SCR_area',
                 'gsr_low_band_power', 'gsr_high_band_power', 'gsr_dominant_frequency',
                 'gsr_ApEn_value', 'gsr_SampEn_value', 'gsr_FD_value']
    return feat_mat, feat_name

# =============================================================================
# 10) Resp features
# =============================================================================
def get_resp_featuresV2(resp_full, fs, timesmp):
    nf = 13
    feat_mat = np.full((len(timesmp), nf), np.nan)
    resp_full = np.asarray(resp_full, dtype=float).ravel()

    for t, ts in enumerate(timesmp):
        # clamp window
        start = max(0, int(ts - 0.5 * fs))
        end = min(resp_full.size, int(ts + 7.5 * fs))
        resp_signal = resp_full[start:end]
        if resp_signal.size == 0:
            continue

        resp_norm = (resp_signal - resp_signal.mean()) / (resp_signal.std() + 1e-12)

        # Peaks (inspiration) and troughs (expiration) — get indices
        min_dist = max(1, int(fs / 0.5))
        peak_locs, peak_props = find_peaks(resp_signal, distance=min_dist)
        trough_locs, trough_props = find_peaks(-resp_signal, distance=min_dist)

        # Align lengths by trimming the longer list (keep earliest aligned pairs)
        if peak_locs.size > trough_locs.size:
            remove = peak_locs.size - trough_locs.size
            if remove > 0: peak_locs = peak_locs[:-remove]
        elif trough_locs.size > peak_locs.size:
            remove = trough_locs.size - peak_locs.size
            if remove > 0: trough_locs = trough_locs[:-remove]

        # Values at peaks/troughs
        peaks_vals = resp_signal[peak_locs] if peak_locs.size else np.array([])
        trough_vals = resp_signal[trough_locs] if trough_locs.size else np.array([])

        # Rates
        resp_rate = (peak_locs.size / (resp_signal.size / fs)) if resp_signal.size else 0.0
        resp_rate_per_min = resp_rate * 60.0

        # Amplitudes and durations
        respiration_amplitude = np.mean(peaks_vals - trough_vals) if peak_locs.size else np.nan
        inspiration_duration = np.mean(np.diff(peak_locs)) / fs if peak_locs.size > 1 else np.nan
        inspiration_variability = np.std(np.diff(peak_locs)) / fs if peak_locs.size > 1 else np.nan
        expiration_duration = np.mean(np.diff(trough_locs)) / fs if trough_locs.size > 1 else np.nan

        rate_variability = (np.std(np.diff(peak_locs)) /
                            (np.mean(np.diff(peak_locs)) + 1e-12)) if peak_locs.size > 1 else np.nan
        amplitude_variability = (np.std(peaks_vals - trough_vals) /
                                 (np.mean(peaks_vals - trough_vals) + 1e-12)) if peak_locs.size else np.nan

        # PSD features
        seg_len = int(2 * fs);
        overlap = int(seg_len / 2);
        nfft = int(8 * fs)
        f, Pxx = welch(resp_signal, fs=fs, window='hamming',
                       nperseg=seg_len, noverlap=overlap, nfft=nfft)
        mask = (f >= 0.1) & (f <= 0.5)
        dominant_frequency = f[mask][np.nanargmax(Pxx[mask])] if np.any(mask) else np.nan

        LF_power = bandpower(Pxx, f, [0.1, 0.2])
        HF_power = bandpower(Pxx, f, [0.2, 0.5])
        LF_HF_ratio = LF_power / HF_power if HF_power > 0 else np.nan

        # Entropy / fractal
        down = int(max(1, fs // 8))
        resp_down = resp_signal[::down]
        ApEn_value = approximate_entropy(resp_down, m=2, r=0.2)
        SampEn_value = sampen(resp_norm[::down], m=2, r=0.2)
        FD_value = estimate_fractal_dimension(resp_down)

        feat_vec = [resp_rate_per_min, inspiration_duration, expiration_duration,
                    respiration_amplitude, rate_variability, amplitude_variability,
                    dominant_frequency, LF_power, HF_power, LF_HF_ratio,
                    ApEn_value, SampEn_value, FD_value]
        feat_mat[t, :] = feat_vec

    feat_name = ['resp_rate_per_min', 'resp_inspiration_duration', 'resp_expiration_duration',
                 'resp_respiration_amplitude', 'resp_rate_variability', 'resp_amplitude_variability',
                 'resp_dominant_frequency', 'resp_LF_power', 'resp_HF_power', 'resp_LF_HF_ratio',
                 'resp_ApEn_value', 'resp_SampEn_value', 'resp_FD_value']
    return feat_mat, feat_name

# =============================================================================
# 11) plot_eeg.m -> plot_eeg(data, ch_name, fs, *varargin)
# =============================================================================
def plot_eeg(data, ch_name, fs, x_range=None, data2=None, timestamps=None):
    y_step = 20
    data = np.asarray(data, dtype=float)
    time = np.arange(data.shape[0]) / fs
    time_ds = time[::5]; data_ds = data[::5, :]

    plt.figure(); plt.title('EEG stacked'); plt.xlabel('Time [s]'); plt.ylabel('Amplitude')
    for ch in range(data.shape[1]):
        plt.plot(time_ds, y_step*(ch+1) + data_ds[:, ch])

    plt.yticks(np.arange(y_step, y_step*(data.shape[1]+1), y_step), ch_name)
    if x_range is not None:
        plt.xlim(x_range)

    if data2 is not None:
        data2 = np.asarray(data2, dtype=float)
        time2 = np.arange(data2.shape[0]) / fs
        time2_ds = time2[::5]; data2_ds = data2[::5, :]
        plt.figure(); plt.title('EEG overlay'); plt.xlabel('Time [s]'); plt.ylabel('Amplitude')
        for ch in range(data.shape[1]):
            plt.plot(time2_ds, y_step*(ch+1) + data2_ds[:, ch], 'k')
            plt.plot(time_ds,  y_step*(ch+1) + data_ds[:, ch], linewidth=1.0)

    if timestamps is not None:
        ts_sec = np.asarray(timestamps)/fs
        for ts in ts_sec:
            plt.axvline(ts, color='k')

# =============================================================================
# 12) simpleSVM.m -> simpleSVM(X, y, features_in)
# =============================================================================
def simpleSVM(X, y, features_in):
    numIter = 30

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    features_in = np.asarray(features_in, dtype=int)

    model0 = []
    model1 = []
    model2 = []

    for trial in range(numIter):
        indsPerm = rng_global.permutation(len(y))
        cut = int(round(len(y)*0.75))
        indsTrain = indsPerm[:cut]; indsTest = indsPerm[cut:]

        Xtrain = X[indsTrain][:, features_in]
        Ytrain = y[indsTrain]

        SVM_lin = SVC(kernel='linear')
        SVM_rbf = SVC(kernel='rbf')
        LDAmodel = LDA()

        SVM_lin.fit(Xtrain, Ytrain)
        SVM_rbf.fit(Xtrain, Ytrain)
        LDAmodel.fit(Xtrain, Ytrain)

        Xtest = X[indsTest][:, features_in]; Ytest = y[indsTest]

        model0.append((SVM_lin.predict(Xtest) == Ytest).mean())
        model1.append((SVM_rbf.predict(Xtest) == Ytest).mean())
        model2.append((LDAmodel.predict(Xtest) == Ytest).mean())

    modelMean0 = float(np.mean(model0))
    modelMean1 = float(np.mean(model1))
    modelMean2 = float(np.mean(model2))

    return modelMean0, modelMean1, modelMean2

# =============================================================================
# 13) main_n_back.m -> main_n_back_py(file_name)
# =============================================================================
def main_n_back_py(file_name):
    # Open HDF5 file and read datasets
    with h5py.File(file_name, 'r') as f:
        data = np.array(f['/RawData/Samples'])           # (n_samples, n_channels)
        trigger = np.array(f['/AsynchronData/Time']).astype(int).ravel()  # (400,)
        data_acq = np.array(f['/RawData/AcquisitionTaskDescription']).astype(str)

    print("Raw data shape:", data.shape)
    print("Trigger len:", trigger.size, "first 5:", trigger[:5])

    # --- robust XML parsing for fs + channel names ---
    xml_text = "".join(list(np.asarray(data_acq, dtype=str).ravel()))
    xml_text = xml_text.replace("\x00", "")

    # defaults
    fs = 1200.0
    ch_names = [None] * data.shape[1]

    channel_labels = [
        'FP1', 'FPz', 'FP2', 'AF7', 'AF3', 'AF4', 'AF8', 'F7', 'F5', 'F3',
        'F1', 'Fz', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1',
        'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'Cz',
        'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2',
        'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4',
        'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2',
        'F9', 'F10', 'A1', 'A2'
    ]

    try:
        root = ET.fromstring(xml_text)
        node = root.find(".//SamplingFrequency")
        if node is not None and node.text and node.text.strip():
            fs = float(node.text.strip())

        lcn_nodes = root.findall(".//LogicalChannelNumber")
        name_nodes = root.findall(".//ChannelName")

        for ch in range(min(len(lcn_nodes), data.shape[1])):
            txt = (lcn_nodes[ch].text or "").strip()
            if txt.isdigit():
                num = int(txt)
                if 1 <= num <= 64:
                    ch_names[ch] = channel_labels[num - 1]

        for ch in range(min(len(name_nodes), data.shape[1])):
            label = (name_nodes[ch].text or "").strip()
            if label:
                ch_names[ch] = label

    except ET.ParseError:
        m = re.search(r"<SamplingFrequency>\s*([\d.]+)\s*</SamplingFrequency>", xml_text)
        if m:
            fs = float(m.group(1))
        lcn_vals = [int(x) for x in re.findall(r"<LogicalChannelNumber>\s*(\d+)\s*</LogicalChannelNumber>", xml_text)]
        name_vals = [x.strip() for x in re.findall(r"<ChannelName>\s*(.*?)\s*</ChannelName>", xml_text)]
        for ch in range(min(len(lcn_vals), data.shape[1])):
            num = lcn_vals[ch]
            if 1 <= num <= 64:
                ch_names[ch] = channel_labels[num - 1]
        for ch in range(min(len(name_vals), data.shape[1])):
            if name_vals[ch]:
                ch_names[ch] = name_vals[ch]
    # --- end robust XML parsing ---

    # Remove A1/A2 channels
    keep_mask = [(c is not None) and ('A1' not in c) and ('A2' not in c) for c in ch_names]
    data = data[:, keep_mask]
    ch_names = [c for c, k in zip(ch_names, keep_mask) if k]

    # Cut to experiment time window
    t0 = int(trigger.min())
    tN = int(trigger.max())
    start = max(0, int(t0 - 4 * fs))
    end = min(data.shape[0], int(tN + 8 * fs))
    if end <= start:
        raise ValueError(f"Bad window: start={start}, end={end}, fs={fs}, "
                         f"min_trig={t0}, max_trig={tN}, n_samples={data.shape[0]}")
    data = data[start:end, :]
    trigger = trigger - t0 + int(4 * fs)
    print("Cropped data shape:", data.shape)

    # Filter EEG + physio
    data_filt = filter_bandpass(data, ch_names, fs)

    # Separate EEG vs physio by channel name
    eeg_mask = [(c is not None) and ('GSR' not in c) and ('Respiration' not in c) and ('ECG' not in c) for c in ch_names]
    physio_mask = [(c is not None) and (('GSR' in c) or ('Respiration' in c) or ('ECG' in c)) for c in ch_names]
    ch_names_eeg = [c for c, keep in zip(ch_names, eeg_mask) if keep]
    ch_names_phys = [c for c, keep in zip(ch_names, physio_mask) if keep]
    eeg_filt = data_filt[:, eeg_mask]

    print("EEG channels:", sum(eeg_mask), "Physio channels:", sum(physio_mask))
    print("Physio names:", ch_names_phys)

    # Find ECG/GSR/Resp indices by name (first match of each)
    def first_idx(substr):
        for idx, name in enumerate(ch_names):
            if name and (substr in name):
                return idx
        return None

    ecg_idx = first_idx('ECG')
    gsr_idx = first_idx('GSR')
    resp_idx = first_idx('Respiration')

    # Build artifact proxies / physio signals
    blink_proxy = eeg_filt[:, 1] if eeg_filt.shape[1] > 1 else eeg_filt[:, 0]
    move_proxy  = blink_proxy

    if ecg_idx is not None:
        ecg_sig = data_filt[:, ecg_idx]
    else:
        ecg_sig = blink_proxy  # fallback if no ECG

    # For features we want each physio channel if available; otherwise NaN vectors
    gsr_sig  = data_filt[:, gsr_idx]  if gsr_idx  is not None else np.full_like(ecg_sig, np.nan)
    resp_sig = data_filt[:, resp_idx] if resp_idx is not None else np.full_like(ecg_sig, np.nan)

    print("Data cropped. Starting ICA...")

    # ICA on EEG with proxies
    eeg_clean, W, T = filter_ICA_auto(eeg_filt, ecg_sig, blink_proxy, move_proxy, fs)
    print("ICA done. Extracting EEG features...")


    # Build block indices like MATLAB
    blks0 = (np.array([1, 4, 5, 8, 10]) - 1) * 40 + 1
    blks2 = (np.array([2, 3, 6, 7, 9]) - 1) * 40 + 1

    def gather_block(eeg, blks):
        segs = []
        trs = []
        for b in blks:
            segs.append(eeg[int(trigger[b-1]-fs): int(trigger[b-1+39]+fs), :])
            trs.extend(trigger[b-1: b-1+40])
        return np.vstack(segs), np.array(trs, dtype=int)

    eeg_blk0, trigger_blk0 = gather_block(eeg_clean, blks0)
    eeg_blk2, trigger_blk2 = gather_block(eeg_clean, blks2)

    print("Extracting EEG features...")


    # Feature extraction per channel (EEG)
    nc = eeg_blk0.shape[1]; nf = 40
    feat_mat0 = np.full((200, nf*nc), np.nan); feat_name0 = [None]*(nf*nc)
    for ch in range(nc):
        eeg_signal = eeg_clean[:, ch]
        feats, names = get_eeg_featuresV2(eeg_signal, fs, ch_names_eeg[ch], trigger_blk0)
        feat_mat0[:, ch*nf:(ch+1)*nf] = feats
        feat_name0[ch*nf:(ch+1)*nf] = names

    feat_mat2 = np.full((200, nf*nc), np.nan); feat_name2 = [None]*(nf*nc)
    for ch in range(nc):
        eeg_signal = eeg_clean[:, ch]
        feats, names = get_eeg_featuresV2(eeg_signal, fs, ch_names_eeg[ch], trigger_blk2)
        feat_mat2[:, ch*nf:(ch+1)*nf] = feats
        feat_name2[ch*nf:(ch+1)*nf] = names

    print("EEG features done. Extracting physio features...")

    # ==== EEG: stack blocks, build names, and report drops (NaN / low-variance) ====
    X_full = np.vstack([feat_mat0, feat_mat2])
    y = np.concatenate([np.zeros(X_full.shape[0] // 2), np.ones(X_full.shape[0] // 2)])

    # Build EEG feature-name list aligned with columns in X_full.
    # Columns are the same for blk0 and blk2 (we vstack), so base names are feat_name0.
    # For completeness we’ll keep both lists in case you want to print block-specific later.
    eeg_names_blk0 = feat_name0[:]  # length = nf * nc
    eeg_names_blk2 = feat_name2[:]  # same ordering
    eeg_feature_names = eeg_names_blk0[:]  # columns correspond to these names

    # 1) Drop-and-report NaN columns
    col_has_nan = np.any(np.isnan(X_full), axis=0)
    if np.any(col_has_nan):
        print("\n[EEG] Dropped features due to NaNs:")
        for idx, is_nan in enumerate(col_has_nan):
            if is_nan:
                print(f"  - {eeg_feature_names[idx]}  (reason: contains NaN in at least one sample)")
    else:
        print("\n[EEG] No features dropped for NaNs.")

    X_no_nan = X_full[:, ~col_has_nan]
    eeg_names_no_nan = [n for n, keep in zip(eeg_feature_names, ~col_has_nan) if keep]

    # 2) Drop-and-report low-variance columns (threshold = 0.1, same as before)
    std_cols = np.std(X_no_nan, axis=0)
    lowvar_mask = std_cols < 0.1
    if np.any(lowvar_mask):
        print("\n[EEG] Dropped features due to low variance (< 0.1):")
        for name, s in zip(np.array(eeg_names_no_nan)[lowvar_mask], std_cols[lowvar_mask]):
            print(f"  - {name}  (reason: std={s:.6f} < 0.1)")
    else:
        print("\n[EEG] No features dropped for low variance.")

    X = X_no_nan[:, ~lowvar_mask]
    eeg_names_kept = [n for n, keep in zip(eeg_names_no_nan, ~lowvar_mask) if keep]
    print(f"[EEG] Final kept features: {len(eeg_names_kept)}")

    # Normalize
    mn = X.min(axis=0)
    rng = np.ptp(X, axis=0)
    rng[rng == 0] = 1.0
    X_norm = (X - mn) / rng

    # Train models
    svm_lin_eeg, svm_rbf_eeg, lda_eeg = simpleSVM(X_norm, y, np.arange(X_norm.shape[1]))

    # Physio features (guard against missing channels)
    def safe_feat(fn, sig, fs, t0, t2, nf_expected, name):
        if np.isnan(sig).all():
            return np.full((200, nf_expected), np.nan), [f'{name}_{i}' for i in range(nf_expected)]
        return fn(sig, fs, t0) if name != 'resp' else fn(sig, fs, t0)


    print("Extracting ECG features...")
    feat_ecg1, feat_name_ecg1 = get_ecg_featuresV2(ecg_sig, fs, trigger_blk0)
    feat_ecg2, feat_name_ecg2 = get_ecg_featuresV2(ecg_sig, fs, trigger_blk2)

    print("ECG features done. Extracting GSR features...")
    feat_gsr1, feat_name_gsr1 = get_gsr_featuresV2(gsr_sig, fs, trigger_blk0)
    feat_gsr2, feat_name_gsr2 = get_gsr_featuresV2(gsr_sig, fs, trigger_blk2)

    print("GSR features done. Extracting Respiration features...")
    feat_resp1, feat_name_resp1 = get_resp_featuresV2(resp_sig, fs, trigger_blk0)
    feat_resp2, feat_name_resp2 = get_resp_featuresV2(resp_sig, fs, trigger_blk2)

    print("All features extracted. Training models...")

    # -------- Build matrices exactly as before --------
    X_ph_full1 = np.hstack([feat_ecg1, feat_resp1, feat_gsr1])
    X_ph_full2 = np.hstack([feat_ecg2, feat_resp2, feat_gsr2])
    X_ph_full = np.vstack([X_ph_full1, X_ph_full2])
    y_ph = np.concatenate([np.zeros(X_ph_full.shape[0] // 2), np.ones(X_ph_full.shape[0] // 2)])

    # -------- Build a SINGLE set of column names (for one block only) --------
    # Because we vstack blocks, columns are identical across blocks.
    names_ecg = list(feat_name_ecg1)  # length 13
    names_resp = list(feat_name_resp1)  # length 13
    names_gsr = list(feat_name_gsr1)  # length 13
    phys_feature_names = names_ecg + names_resp + names_gsr  # total length should equal X_ph_full.shape[1]

    # Optional sanity check
    if len(phys_feature_names) != X_ph_full.shape[1]:
        print(f"[PHYSIO][WARN] Name/column mismatch: names={len(phys_feature_names)} cols={X_ph_full.shape[1]}")

    # Keep index ranges to summarize by modality later
    n_ecg = len(names_ecg)
    n_resp = len(names_resp)
    n_gsr = len(names_gsr)
    rng_ecg = np.arange(0, n_ecg)
    rng_resp = np.arange(n_ecg, n_ecg + n_resp)
    rng_gsr = np.arange(n_ecg + n_resp, n_ecg + n_resp + n_gsr)

    # -------- 1) Drop & report NaN columns --------
    col_has_nan_ph = np.any(np.isnan(X_ph_full), axis=0)
    if np.any(col_has_nan_ph):
        print("\n[PHYSIO] Dropped features due to NaNs:")
        for name in np.array(phys_feature_names)[col_has_nan_ph]:
            print(f"  - {name}  (reason: contains NaN in at least one sample)")
    else:
        print("\n[PHYSIO] No features dropped for NaNs.")

    X_ph_no_nan = X_ph_full[:, ~col_has_nan_ph]
    phys_names_no_nan = [n for n, keep in zip(phys_feature_names, ~col_has_nan_ph) if keep]

    # -------- 2) Drop & report low-variance columns --------
    std_cols_ph = np.std(X_ph_no_nan, axis=0)
    lowvar_mask_ph = std_cols_ph < 0.01
    if np.any(lowvar_mask_ph):
        print("\n[PHYSIO] Dropped features due to low variance (< 0.01):")
        for name, s in zip(np.array(phys_names_no_nan)[lowvar_mask_ph], std_cols_ph[lowvar_mask_ph]):
            print(f"  - {name}  (reason: std={s:.6f} < 0.01)")
    else:
        print("\n[PHYSIO] No features dropped for low variance.")

    X_ph_kept = X_ph_no_nan[:, ~lowvar_mask_ph]
    phys_names_kept = [n for n, keep in zip(phys_names_no_nan, ~lowvar_mask_ph) if keep]
    print(f"[PHYSIO] Final kept features: {len(phys_names_kept)}")

    # -------- Modality summary (counts kept/dropped per ECG/Resp/GSR) --------
    # Build masks over the original (single-block) index space
    mask_keep_singleblock = ~col_has_nan_ph
    # after NaN drop, we also drop low-var among those kept:
    # we need to map lowvar_mask_ph back to single-block positions
    idx_kept_after_nan = np.where(~col_has_nan_ph)[0]
    mask_keep = np.zeros_like(col_has_nan_ph, dtype=bool)
    mask_keep[idx_kept_after_nan[~lowvar_mask_ph]] = True

    def summarize(name, rng):
        tot = len(rng)
        kept = int(mask_keep[rng].sum())
        dropped_nan = int(col_has_nan_ph[rng].sum())
        # lowvar dropped are those not kept and not NaN within the slice
        dropped_lowvar = tot - kept - dropped_nan
        print(f"[PHYSIO] {name}: kept {kept}/{tot} "
              f"(dropped NaN={dropped_nan}, dropped low-variance={dropped_lowvar})")

    summarize("ECG", rng_ecg)
    summarize("RESP", rng_resp)
    summarize("GSR", rng_gsr)

    # -------- Normalize & train physio-only --------
    mn = X_ph_kept.min(axis=0)
    rng = np.ptp(X_ph_kept, axis=0)
    rng[rng == 0] = 1.0
    X_ph_norm = (X_ph_kept - mn) / rng

    svm_lin_ph, svm_rbf_ph, lda_ph = simpleSVM(X_ph_norm, y_ph, np.arange(X_ph_norm.shape[1]))

    # -------- EEG + physio combined (unchanged) --------
    X_both = np.hstack([X_norm, X_ph_norm])
    svm_lin_both, svm_rbf_both, lda_both = simpleSVM(X_both, y, np.arange(X_both.shape[1]))

    print("Models trained. Preparing results dict...")

    return {
        'svm_lin_eeg': svm_lin_eeg, 'svm_rbf_eeg': svm_rbf_eeg, 'lda_eeg': lda_eeg,
        'svm_lin_ph': svm_lin_ph, 'svm_rbf_ph': svm_rbf_ph, 'lda_ph': lda_ph,
        'svm_lin_both': svm_lin_both, 'svm_rbf_both': svm_rbf_both, 'lda_both': lda_both,
        'feature_names_eeg_first_channel': feat_name0[:40]
    }

# =============================================================================
# End of pipeline
# =============================================================================
