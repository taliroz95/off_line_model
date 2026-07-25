# =============================================================================
# nback_pipeline_eeg_only_26082025.py
# =============================================================================
# EEG-only pipeline for 7 blocks with pattern [0,2,2,0,0,2,2]
# =============================================================================

import numpy as np
from scipy.signal import kaiserord, firwin, filtfilt, freqz, welch, find_peaks
import pywt
from sklearn.decomposition import FastICA
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import h5py
import matplotlib.pyplot as plt
import re
import xml.etree.ElementTree as ET

rng_global = np.random.default_rng(2)

# ---------- helpers from your previous file (unchanged) ----------
def estimate_fractal_dimension(signal):
    sig = np.asarray(signal, dtype=float)
    sig = (sig - sig.min()) / (sig.max() - sig.min() + 1e-12)
    N = sig.size
    scales = np.round(np.logspace(np.log10(2), np.log10(N / 2.0), 10)).astype(int)
    scales = np.unique(scales); scales = scales[scales > 0]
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
    log_scales = np.log(1.0 / scales); log_counts = np.log(box_counts + 1e-12)
    p = np.polyfit(log_scales, log_counts, 1)
    return -p[0]

def design_fir_bandpass_05_40(Fs=1200, Astop1_db=60.0, Astop2_db=80.0):
    Fstop1, Fpass1, Fpass2, Fstop2 = 0.0, 0.5, 35.0, 40.0
    nyq = Fs / 2.0
    width = (Fstop2 - Fpass2) / nyq
    A = max(Astop1_db, Astop2_db)
    N, beta = kaiserord(A, width)
    if N % 2 == 0: N += 1
    b = firwin(N, [Fpass1 / nyq, Fpass2 / nyq], pass_zero=False, window=('kaiser', beta))
    a = np.array([1.0])
    return b, a

def short_segment_filtfilt(b, a, x):
    x = np.asarray(x, float)
    ntaps = max(len(a), len(b)); padlen = 3 * (ntaps - 1)
    if x.ndim == 1 and x.size <= padlen:
        return np.convolve(x, b, mode="same")
    if x.ndim == 2 and x.shape[0] <= padlen:
        return np.apply_along_axis(lambda s: np.convolve(s, b, mode="same"), 0, x)
    return filtfilt(b, a, x)

def filter_bandpass(data, ch_name, fs, plot=False):
    x = np.asarray(data, dtype=float)
    n_samples, n_channels = x.shape
    b_bp, a_bp = design_fir_bandpass_05_40(Fs=fs)
    data_filt_full = np.full_like(x, np.nan)
    for ch in range(n_channels):
        sig = x[:, ch]
        data_filt_full[:, ch] = short_segment_filtfilt(b_bp, a_bp, sig)
    if plot:
        w, H = freqz(b_bp, a_bp, worN=1024, fs=fs)
        plt.figure(); plt.plot(w, np.abs(H))
        plt.xlabel('Frequency (Hz)'); plt.ylabel('Magnitude'); plt.title('EEG Bandpass 0.5–35 Hz'); plt.grid(True)
    return data_filt_full

def filter_ICA_auto(data, ecg_proxy, blink_proxy, move_proxy, fs):
    # Accept proxies as arrays (can be the same channel). Works without true ECG.
    ica = FastICA(random_state=2, whiten='unit-variance', max_iter=400, n_components=min(25, data.shape[1]))
    X = np.asarray(data, dtype=float)
    S = ica.fit_transform(X)
    icasig = S.T
    ica_n = icasig.shape[0]

    ecg = np.asarray(ecg_proxy, dtype=float).ravel()
    blink = np.asarray(blink_proxy, dtype=float).ravel()
    move = np.asarray(move_proxy, dtype=float).ravel()

    comp_T = icasig.T
    comp_T = comp_T - comp_T.mean(axis=0, keepdims=True)

    def corr_with(y):
        y = np.asarray(y, dtC:\Users\USER\PycharmProjects\off_line_model\.venv\Scripts\python.exe C:\Users\USER\PycharmProjects\off_line_model\run_main_model.py 
GROUP:   AsynchronData
DATASET: AsynchronData/AsynchronSignalTypes shape=(1,) dtype=|S1832
DATASET: AsynchronData/Time shape=(614, 1) dtype=int64
DATASET: AsynchronData/TypeID shape=(614, 1) dtype=int32
DATASET: AsynchronData/Value shape=(614, 1) dtype=int32
GROUP:   RawData
DATASET: RawData/AcquisitionTaskDescription shape=(1,) dtype=|S63824
DATASET: RawData/DAQDeviceCapabilities shape=(1,) dtype=|S70690
DATASET: RawData/DAQDeviceDescription shape=(1,) dtype=|S341
DATASET: RawData/Samples shape=(670624, 69) dtype=float32
DATASET: RawData/SessionDescription shape=(1,) dtype=|S210
DATASET: RawData/SubjectDescription shape=(1,) dtype=|S282
GROUP:   SavedFeatues
DATASET: SavedFeatues/NumberOfFeatures shape=(1,) dtype=int32
GROUP:   Version
DATASET: Version/Version shape=(1,) dtype=|S3
Raw data shape: (670624, 69)
Trigger len: 614 first 5: [48069 48672 50139 50736 52204]
Cropped data shape: (616007, 67)
EEG channels: 62 Physio channels: 5
Physio names: ['ECG1', 'ECG2', 'GSR1', 'GSR2', 'Respiration']
Data cropped. Starting ICA...
ICA done. Extracting EEG features...
Extracting EEG features...
EEG features done. Extracting physio features...

[EEG] No features dropped for NaNs.

[EEG] Dropped features due to low variance (< 0.1):
  - FD_value_FP1  (reason: std=0.000000 < 0.1)
  - detail7_means_FP1  (reason: std=0.009142 < 0.1)
  - detail8_means_FP1  (reason: std=0.004477 < 0.1)
  - detail9_means_FP1  (reason: std=0.000413 < 0.1)
  - detail10_means_FP1  (reason: std=0.000002 < 0.1)
  - detail9_variances_FP1  (reason: std=0.002335 < 0.1)
  - detail10_variances_FP1  (reason: std=0.000004 < 0.1)
  - detail10_energies_FP1  (reason: std=0.018236 < 0.1)
  - detail10_entropies_FP1  (reason: std=0.074754 < 0.1)
  - FD_value_FPz  (reason: std=0.000000 < 0.1)
  - detail6_means_FPz  (reason: std=0.096241 < 0.1)
  - detail7_means_FPz  (reason: std=0.008161 < 0.1)
  - detail8_means_FPz  (reason: std=0.004032 < 0.1)
  - detail9_means_FPz  (reason: std=0.000373 < 0.1)
  - detail10_means_FPz  (reason: std=0.000001 < 0.1)
  - detail9_variances_FPz  (reason: std=0.001969 < 0.1)
  - detail10_variances_FPz  (reason: std=0.000003 < 0.1)
  - detail10_energies_FPz  (reason: std=0.015848 < 0.1)
  - detail10_entropies_FPz  (reason: std=0.066045 < 0.1)
  - FD_value_FP2  (reason: std=0.000000 < 0.1)
  - detail6_means_FP2  (reason: std=0.059857 < 0.1)
  - detail7_means_FP2  (reason: std=0.005078 < 0.1)
  - detail8_means_FP2  (reason: std=0.002573 < 0.1)
  - detail9_means_FP2  (reason: std=0.000237 < 0.1)
  - detail10_means_FP2  (reason: std=0.000001 < 0.1)
  - detail8_variances_FP2  (reason: std=0.036592 < 0.1)
  - detail9_variances_FP2  (reason: std=0.000724 < 0.1)
  - detail10_variances_FP2  (reason: std=0.000001 < 0.1)
  - detail10_energies_FP2  (reason: std=0.005584 < 0.1)
  - detail10_entropies_FP2  (reason: std=0.029215 < 0.1)
  - FD_value_AF7  (reason: std=0.000000 < 0.1)
  - detail6_means_AF7  (reason: std=0.072019 < 0.1)
  - detail7_means_AF7  (reason: std=0.006323 < 0.1)
  - detail8_means_AF7  (reason: std=0.003046 < 0.1)
  - detail9_means_AF7  (reason: std=0.000281 < 0.1)
  - detail10_means_AF7  (reason: std=0.000001 < 0.1)
  - detail8_variances_AF7  (reason: std=0.057367 < 0.1)
  - detail9_variances_AF7  (reason: std=0.001062 < 0.1)
  - detail10_variances_AF7  (reason: std=0.000002 < 0.1)
  - detail10_energies_AF7  (reason: std=0.008187 < 0.1)
  - detail10_entropies_AF7  (reason: std=0.040772 < 0.1)
  - FD_value_AF3  (reason: std=0.000000 < 0.1)
  - detail6_means_AF3  (reason: std=0.036583 < 0.1)
  - detail7_means_AF3  (reason: std=0.003277 < 0.1)
  - detail8_means_AF3  (reason: std=0.001548 < 0.1)
  - detail9_means_AF3  (reason: std=0.000143 < 0.1)
  - detail10_means_AF3  (reason: std=0.000001 < 0.1)
  - detail8_variances_AF3  (reason: std=0.016199 < 0.1)
  - detail9_variances_AF3  (reason: std=0.000279 < 0.1)
  - detail10_variances_AF3  (reason: std=0.000000 < 0.1)
  - detail10_energies_AF3  (reason: std=0.002190 < 0.1)
  - detail10_entropies_AF3  (reason: std=0.014086 < 0.1)
  - FD_value_AF4  (reason: std=0.000000 < 0.1)
  - detail6_means_AF4  (reason: std=0.024168 < 0.1)
  - detail7_means_AF4  (reason: std=0.002064 < 0.1)
  - detail8_means_AF4  (reason: std=0.001121 < 0.1)
  - detail9_means_AF4  (reason: std=0.000103 < 0.1)
  - detail10_means_AF4  (reason: std=0.000000 < 0.1)
  - detail8_variances_AF4  (reason: std=0.006409 < 0.1)
  - detail9_variances_AF4  (reason: std=0.000132 < 0.1)
  - detail10_variances_AF4  (reason: std=0.000000 < 0.1)
  - detail10_energies_AF4  (reason: std=0.001016 < 0.1)
  - detail10_entropies_AF4  (reason: std=0.007125 < 0.1)
  - FD_value_AF8  (reason: std=0.000000 < 0.1)
  - detail6_means_AF8  (reason: std=0.027813 < 0.1)
  - detail7_means_AF8  (reason: std=0.002388 < 0.1)
  - detail8_means_AF8  (reason: std=0.001283 < 0.1)
  - detail9_means_AF8  (reason: std=0.000116 < 0.1)
  - detail10_means_AF8  (reason: std=0.000000 < 0.1)
  - detail8_variances_AF8  (reason: std=0.011525 < 0.1)
  - detail9_variances_AF8  (reason: std=0.000186 < 0.1)
  - detail10_variances_AF8  (reason: std=0.000000 < 0.1)
  - detail10_energies_AF8  (reason: std=0.001481 < 0.1)
  - detail10_entropies_AF8  (reason: std=0.009755 < 0.1)
  - FD_value_F7  (reason: std=0.000000 < 0.1)
  - detail6_means_F7  (reason: std=0.070560 < 0.1)
  - detail7_means_F7  (reason: std=0.006121 < 0.1)
  - detail8_means_F7  (reason: std=0.002948 < 0.1)
  - detail9_means_F7  (reason: std=0.000272 < 0.1)
  - detail10_means_F7  (reason: std=0.000001 < 0.1)
  - detail8_variances_F7  (reason: std=0.050921 < 0.1)
  - detail9_variances_F7  (reason: std=0.001029 < 0.1)
  - detail10_variances_F7  (reason: std=0.000002 < 0.1)
  - detail10_energies_F7  (reason: std=0.007944 < 0.1)
  - detail10_entropies_F7  (reason: std=0.039646 < 0.1)
  - FD_value_F5  (reason: std=0.000000 < 0.1)
  - detail7_means_F5  (reason: std=0.009102 < 0.1)
  - detail8_means_F5  (reason: std=0.004435 < 0.1)
  - detail9_means_F5  (reason: std=0.000410 < 0.1)
  - detail10_means_F5  (reason: std=0.000002 < 0.1)
  - detail9_variances_F5  (reason: std=0.002329 < 0.1)
  - detail10_variances_F5  (reason: std=0.000004 < 0.1)
  - detail10_energies_F5  (reason: std=0.018410 < 0.1)
  - detail10_entropies_F5  (reason: std=0.076731 < 0.1)
  - FD_value_F3  (reason: std=0.000000 < 0.1)
  - detail6_means_F3  (reason: std=0.094991 < 0.1)
  - detail7_means_F3  (reason: std=0.008097 < 0.1)
  - detail8_means_F3  (reason: std=0.003984 < 0.1)
  - detail9_means_F3  (reason: std=0.000367 < 0.1)
  - detail10_means_F3  (reason: std=0.000001 < 0.1)
  - detail9_variances_F3  (reason: std=0.001881 < 0.1)
  - detail10_variances_F3  (reason: std=0.000003 < 0.1)
  - detail10_energies_F3  (reason: std=0.015046 < 0.1)
  - detail10_entropies_F3  (reason: std=0.065497 < 0.1)
  - FD_value_F1  (reason: std=0.000000 < 0.1)
  - detail7_means_F1  (reason: std=0.048655 < 0.1)
  - detail8_means_F1  (reason: std=0.017334 < 0.1)
  - detail9_means_F1  (reason: std=0.001610 < 0.1)
  - detail10_means_F1  (reason: std=0.000007 < 0.1)
  - detail9_variances_F1  (reason: std=0.043112 < 0.1)
  - detail10_variances_F1  (reason: std=0.000078 < 0.1)
  - FD_value_Fz  (reason: std=0.000000 < 0.1)
  - detail6_means_Fz  (reason: std=0.066006 < 0.1)
  - detail7_means_Fz  (reason: std=0.005615 < 0.1)
  - detail8_means_Fz  (reason: std=0.002728 < 0.1)
  - detail9_means_Fz  (reason: std=0.000251 < 0.1)
  - detail10_means_Fz  (reason: std=0.000001 < 0.1)
  - detail8_variances_Fz  (reason: std=0.046896 < 0.1)
  - detail9_variances_Fz  (reason: std=0.000878 < 0.1)
  - detail10_variances_Fz  (reason: std=0.000001 < 0.1)
  - detail10_energies_Fz  (reason: std=0.007002 < 0.1)
  - detail10_entropies_Fz  (reason: std=0.035645 < 0.1)
  - FD_value_F2  (reason: std=0.000000 < 0.1)
  - detail6_means_F2  (reason: std=0.089434 < 0.1)
  - detail7_means_F2  (reason: std=0.007581 < 0.1)
  - detail8_means_F2  (reason: std=0.003728 < 0.1)
  - detail9_means_F2  (reason: std=0.000343 < 0.1)
  - detail10_means_F2  (reason: std=0.000001 < 0.1)
  - detail8_variances_F2  (reason: std=0.090483 < 0.1)
  - detail9_variances_F2  (reason: std=0.001607 < 0.1)
  - detail10_variances_F2  (reason: std=0.000003 < 0.1)
  - detail10_energies_F2  (reason: std=0.012697 < 0.1)
  - detail10_entropies_F2  (reason: std=0.058272 < 0.1)
  - FD_value_F4  (reason: std=0.000000 < 0.1)
  - detail6_means_F4  (reason: std=0.055256 < 0.1)
  - detail7_means_F4  (reason: std=0.004727 < 0.1)
  - detail8_means_F4  (reason: std=0.002370 < 0.1)
  - detail9_means_F4  (reason: std=0.000218 < 0.1)
  - detail10_means_F4  (reason: std=0.000001 < 0.1)
  - detail8_variances_F4  (reason: std=0.033098 < 0.1)
  - detail9_variances_F4  (reason: std=0.000617 < 0.1)
  - detail10_variances_F4  (reason: std=0.000001 < 0.1)
  - detail10_energies_F4  (reason: std=0.004832 < 0.1)
  - detail10_entropies_F4  (reason: std=0.026806 < 0.1)
  - FD_value_F6  (reason: std=0.000000 < 0.1)
  - detail6_means_F6  (reason: std=0.027142 < 0.1)
  - detail7_means_F6  (reason: std=0.002352 < 0.1)
  - detail8_means_F6  (reason: std=0.001237 < 0.1)
  - detail9_means_F6  (reason: std=0.000112 < 0.1)
  - detail10_means_F6  (reason: std=0.000000 < 0.1)
  - detail8_variances_F6  (reason: std=0.012947 < 0.1)
  - detail9_variances_F6  (reason: std=0.000172 < 0.1)
  - detail10_variances_F6  (reason: std=0.000000 < 0.1)
  - detail10_energies_F6  (reason: std=0.001297 < 0.1)
  - detail10_entropies_F6  (reason: std=0.009069 < 0.1)
  - FD_value_F8  (reason: std=0.000000 < 0.1)
  - detail6_means_F8  (reason: std=0.072547 < 0.1)
  - detail7_means_F8  (reason: std=0.006157 < 0.1)
  - detail8_means_F8  (reason: std=0.002986 < 0.1)
  - detail9_means_F8  (reason: std=0.000273 < 0.1)
  - detail10_means_F8  (reason: std=0.000001 < 0.1)
  - detail8_variances_F8  (reason: std=0.062979 < 0.1)
  - detail9_variances_F8  (reason: std=0.000988 < 0.1)
  - detail10_variances_F8  (reason: std=0.000002 < 0.1)
  - detail10_energies_F8  (reason: std=0.007813 < 0.1)
  - detail10_entropies_F8  (reason: std=0.040517 < 0.1)
  - FD_value_FT7  (reason: std=0.000000 < 0.1)
  - detail6_means_FT7  (reason: std=0.093247 < 0.1)
  - detail7_means_FT7  (reason: std=0.008007 < 0.1)
  - detail8_means_FT7  (reason: std=0.003888 < 0.1)
  - detail9_means_FT7  (reason: std=0.000360 < 0.1)
  - detail10_means_FT7  (reason: std=0.000001 < 0.1)
  - detail8_variances_FT7  (reason: std=0.083135 < 0.1)
  - detail9_variances_FT7  (reason: std=0.001805 < 0.1)
  - detail10_variances_FT7  (reason: std=0.000003 < 0.1)
  - detail10_energies_FT7  (reason: std=0.014137 < 0.1)
  - detail10_entropies_FT7  (reason: std=0.061501 < 0.1)
  - FD_value_FC5  (reason: std=0.000000 < 0.1)
  - detail7_means_FC5  (reason: std=0.010347 < 0.1)
  - detail8_means_FC5  (reason: std=0.005102 < 0.1)
  - detail9_means_FC5  (reason: std=0.000470 < 0.1)
  - detail10_means_FC5  (reason: std=0.000002 < 0.1)
  - detail9_variances_FC5  (reason: std=0.003125 < 0.1)
  - detail10_variances_FC5  (reason: std=0.000005 < 0.1)
  - detail10_energies_FC5  (reason: std=0.024809 < 0.1)
  - detail10_entropies_FC5  (reason: std=0.097181 < 0.1)
  - FD_value_FC3  (reason: std=0.000000 < 0.1)
  - detail7_means_FC3  (reason: std=0.010766 < 0.1)
  - detail8_means_FC3  (reason: std=0.005286 < 0.1)
  - detail9_means_FC3  (reason: std=0.000486 < 0.1)
  - detail10_means_FC3  (reason: std=0.000002 < 0.1)
  - detail9_variances_FC3  (reason: std=0.003397 < 0.1)
  - detail10_variances_FC3  (reason: std=0.000006 < 0.1)
  - detail10_energies_FC3  (reason: std=0.027138 < 0.1)
  - FD_value_FC1  (reason: std=0.000000 < 0.1)
  - detail6_means_FC1  (reason: std=0.065473 < 0.1)
  - detail7_means_FC1  (reason: std=0.005607 < 0.1)
  - detail8_means_FC1  (reason: std=0.002753 < 0.1)
  - detail9_means_FC1  (reason: std=0.000252 < 0.1)
  - detail10_means_FC1  (reason: std=0.000001 < 0.1)
  - detail8_variances_FC1  (reason: std=0.047872 < 0.1)
  - detail9_variances_FC1  (reason: std=0.000896 < 0.1)
  - detail10_variances_FC1  (reason: std=0.000001 < 0.1)
  - detail10_energies_FC1  (reason: std=0.007118 < 0.1)
  - detail10_entropies_FC1  (reason: std=0.036318 < 0.1)
  - FD_value_FCz  (reason: std=0.000000 < 0.1)
  - detail6_means_FCz  (reason: std=0.076852 < 0.1)
  - detail7_means_FCz  (reason: std=0.006532 < 0.1)
  - detail8_means_FCz  (reason: std=0.003228 < 0.1)
  - detail9_means_FCz  (reason: std=0.000295 < 0.1)
  - detail10_means_FCz  (reason: std=0.000001 < 0.1)
  - detail8_variances_FCz  (reason: std=0.068738 < 0.1)
  - detail9_variances_FCz  (reason: std=0.001203 < 0.1)
  - detail10_variances_FCz  (reason: std=0.000002 < 0.1)
  - detail10_energies_FCz  (reason: std=0.009624 < 0.1)
  - detail10_entropies_FCz  (reason: std=0.046640 < 0.1)
  - FD_value_FC2  (reason: std=0.000000 < 0.1)
  - detail7_means_FC2  (reason: std=0.009679 < 0.1)
  - detail8_means_FC2  (reason: std=0.004763 < 0.1)
  - detail9_means_FC2  (reason: std=0.000436 < 0.1)
  - detail10_means_FC2  (reason: std=0.000002 < 0.1)
  - detail9_variances_FC2  (reason: std=0.002582 < 0.1)
  - detail10_variances_FC2  (reason: std=0.000004 < 0.1)
  - detail10_energies_FC2  (reason: std=0.020289 < 0.1)
  - detail10_entropies_FC2  (reason: std=0.083763 < 0.1)
  - FD_value_FC4  (reason: std=0.000000 < 0.1)
  - detail6_means_FC4  (reason: std=0.064174 < 0.1)
  - detail7_means_FC4  (reason: std=0.005411 < 0.1)
  - detail8_means_FC4  (reason: std=0.002725 < 0.1)
  - detail9_means_FC4  (reason: std=0.000249 < 0.1)
  - detail10_means_FC4  (reason: std=0.000001 < 0.1)
  - detail8_variances_FC4  (reason: std=0.052439 < 0.1)
  - detail9_variances_FC4  (reason: std=0.000819 < 0.1)
  - detail10_variances_FC4  (reason: std=0.000001 < 0.1)
  - detail10_energies_FC4  (reason: std=0.006401 < 0.1)
  - detail10_entropies_FC4  (reason: std=0.034791 < 0.1)
  - FD_value_FC6  (reason: std=0.000000 < 0.1)
  - detail6_means_FC6  (reason: std=0.025440 < 0.1)
  - detail7_means_FC6  (reason: std=0.002263 < 0.1)
  - detail8_means_FC6  (reason: std=0.001207 < 0.1)
  - detail9_means_FC6  (reason: std=0.000108 < 0.1)
  - detail10_means_FC6  (reason: std=0.000000 < 0.1)
  - detail8_variances_FC6  (reason: std=0.017963 < 0.1)
  - detail9_variances_FC6  (reason: std=0.000162 < 0.1)
  - detail10_variances_FC6  (reason: std=0.000000 < 0.1)
  - detail10_energies_FC6  (reason: std=0.001202 < 0.1)
  - detail10_entropies_FC6  (reason: std=0.008986 < 0.1)
  - FD_value_FT8  (reason: std=0.000000 < 0.1)
  - detail6_means_FT8  (reason: std=0.030547 < 0.1)
  - detail7_means_FT8  (reason: std=0.002672 < 0.1)
  - detail8_means_FT8  (reason: std=0.001251 < 0.1)
  - detail9_means_FT8  (reason: std=0.000112 < 0.1)
  - detail10_means_FT8  (reason: std=0.000000 < 0.1)
  - detail8_variances_FT8  (reason: std=0.013594 < 0.1)
  - detail9_variances_FT8  (reason: std=0.000171 < 0.1)
  - detail10_variances_FT8  (reason: std=0.000000 < 0.1)
  - detail10_energies_FT8  (reason: std=0.001385 < 0.1)
  - detail10_entropies_FT8  (reason: std=0.009666 < 0.1)
  - FD_value_T7  (reason: std=0.000000 < 0.1)
  - detail6_means_T7  (reason: std=0.063298 < 0.1)
  - detail7_means_T7  (reason: std=0.005436 < 0.1)
  - detail8_means_T7  (reason: std=0.002670 < 0.1)
  - detail9_means_T7  (reason: std=0.000248 < 0.1)
  - detail10_means_T7  (reason: std=0.000001 < 0.1)
  - detail8_variances_T7  (reason: std=0.036072 < 0.1)
  - detail9_variances_T7  (reason: std=0.000857 < 0.1)
  - detail10_variances_T7  (reason: std=0.000001 < 0.1)
  - detail10_energies_T7  (reason: std=0.006744 < 0.1)
  - detail10_entropies_T7  (reason: std=0.033825 < 0.1)
  - FD_value_C5  (reason: std=0.000000 < 0.1)
  - detail7_means_C5  (reason: std=0.008742 < 0.1)
  - detail8_means_C5  (reason: std=0.004304 < 0.1)
  - detail9_means_C5  (reason: std=0.000397 < 0.1)
  - detail10_means_C5  (reason: std=0.000001 < 0.1)
  - detail9_variances_C5  (reason: std=0.002260 < 0.1)
  - detail10_variances_C5  (reason: std=0.000004 < 0.1)
  - detail10_energies_C5  (reason: std=0.017796 < 0.1)
  - detail10_entropies_C5  (reason: std=0.073620 < 0.1)
  - FD_value_C3  (reason: std=0.000000 < 0.1)
  - detail6_means_C3  (reason: std=0.091207 < 0.1)
  - detail7_means_C3  (reason: std=0.007732 < 0.1)
  - detail8_means_C3  (reason: std=0.003857 < 0.1)
  - detail9_means_C3  (reason: std=0.000352 < 0.1)
  - detail10_means_C3  (reason: std=0.000001 < 0.1)
  - detail8_variances_C3  (reason: std=0.088120 < 0.1)
  - detail9_variances_C3  (reason: std=0.001758 < 0.1)
  - detail10_variances_C3  (reason: std=0.000003 < 0.1)
  - detail10_energies_C3  (reason: std=0.013905 < 0.1)
  - detail10_entropies_C3  (reason: std=0.060727 < 0.1)
  - FD_value_C1  (reason: std=0.000000 < 0.1)
  - detail6_means_C1  (reason: std=0.083280 < 0.1)
  - detail7_means_C1  (reason: std=0.007100 < 0.1)
  - detail8_means_C1  (reason: std=0.003493 < 0.1)
  - detail9_means_C1  (reason: std=0.000321 < 0.1)
  - detail10_means_C1  (reason: std=0.000001 < 0.1)
  - detail8_variances_C1  (reason: std=0.073684 < 0.1)
  - detail9_variances_C1  (reason: std=0.001462 < 0.1)
  - detail10_variances_C1  (reason: std=0.000002 < 0.1)
  - detail10_energies_C1  (reason: std=0.011403 < 0.1)
  - detail10_entropies_C1  (reason: std=0.052473 < 0.1)
  - FD_value_Cz  (reason: std=0.000000 < 0.1)
  - detail6_means_Cz  (reason: std=0.052396 < 0.1)
  - detail7_means_Cz  (reason: std=0.004482 < 0.1)
  - detail8_means_Cz  (reason: std=0.002257 < 0.1)
  - detail9_means_Cz  (reason: std=0.000205 < 0.1)
  - detail10_means_Cz  (reason: std=0.000001 < 0.1)
  - detail8_variances_Cz  (reason: std=0.031568 < 0.1)
  - detail9_variances_Cz  (reason: std=0.000529 < 0.1)
  - detail10_variances_Cz  (reason: std=0.000001 < 0.1)
  - detail10_energies_Cz  (reason: std=0.004089 < 0.1)
  - detail10_entropies_Cz  (reason: std=0.024096 < 0.1)
  - FD_value_C2  (reason: std=0.000000 < 0.1)
  - detail7_means_C2  (reason: std=0.009128 < 0.1)
  - detail8_means_C2  (reason: std=0.004511 < 0.1)
  - detail9_means_C2  (reason: std=0.000412 < 0.1)
  - detail10_means_C2  (reason: std=0.000002 < 0.1)
  - detail9_variances_C2  (reason: std=0.002311 < 0.1)
  - detail10_variances_C2  (reason: std=0.000004 < 0.1)
  - detail10_energies_C2  (reason: std=0.017877 < 0.1)
  - detail10_entropies_C2  (reason: std=0.077014 < 0.1)
  - FD_value_C4  (reason: std=0.000000 < 0.1)
  - detail7_means_C4  (reason: std=0.010089 < 0.1)
  - detail8_means_C4  (reason: std=0.005042 < 0.1)
  - detail9_means_C4  (reason: std=0.000463 < 0.1)
  - detail10_means_C4  (reason: std=0.000002 < 0.1)
  - detail9_variances_C4  (reason: std=0.002907 < 0.1)
  - detail10_variances_C4  (reason: std=0.000005 < 0.1)
  - detail10_energies_C4  (reason: std=0.022524 < 0.1)
  - detail10_entropies_C4  (reason: std=0.091503 < 0.1)
  - FD_value_C6  (reason: std=0.000000 < 0.1)
  - detail6_means_C6  (reason: std=0.039509 < 0.1)
  - detail7_means_C6  (reason: std=0.003215 < 0.1)
  - detail8_means_C6  (reason: std=0.001685 < 0.1)
  - detail9_means_C6  (reason: std=0.000151 < 0.1)
  - detail10_means_C6  (reason: std=0.000001 < 0.1)
  - detail8_variances_C6  (reason: std=0.066324 < 0.1)
  - detail9_variances_C6  (reason: std=0.000438 < 0.1)
  - detail10_variances_C6  (reason: std=0.000001 < 0.1)
  - detail10_energies_C6  (reason: std=0.003483 < 0.1)
  - detail10_entropies_C6  (reason: std=0.029232 < 0.1)
  - FD_value_T8  (reason: std=0.000000 < 0.1)
  - detail6_means_T8  (reason: std=0.029475 < 0.1)
  - detail7_means_T8  (reason: std=0.002644 < 0.1)
  - detail8_means_T8  (reason: std=0.001389 < 0.1)
  - detail9_means_T8  (reason: std=0.000126 < 0.1)
  - detail10_means_T8  (reason: std=0.000000 < 0.1)
  - detail8_variances_T8  (reason: std=0.026207 < 0.1)
  - detail9_variances_T8  (reason: std=0.000262 < 0.1)
  - detail10_variances_T8  (reason: std=0.000000 < 0.1)
  - detail10_energies_T8  (reason: std=0.001977 < 0.1)
  - detail10_entropies_T8  (reason: std=0.014465 < 0.1)
  - FD_value_TP7  (reason: std=0.000000 < 0.1)
  - detail6_means_TP7  (reason: std=0.069845 < 0.1)
  - detail7_means_TP7  (reason: std=0.005984 < 0.1)
  - detail8_means_TP7  (reason: std=0.003046 < 0.1)
  - detail9_means_TP7  (reason: std=0.000280 < 0.1)
  - detail10_means_TP7  (reason: std=0.000001 < 0.1)
  - detail8_variances_TP7  (reason: std=0.046282 < 0.1)
  - detail9_variances_TP7  (reason: std=0.001095 < 0.1)
  - detail10_variances_TP7  (reason: std=0.000002 < 0.1)
  - detail10_energies_TP7  (reason: std=0.008305 < 0.1)
  - detail10_entropies_TP7  (reason: std=0.040081 < 0.1)
  - FD_value_CP5  (reason: std=0.000000 < 0.1)
  - detail6_means_CP5  (reason: std=0.093182 < 0.1)
  - detail7_means_CP5  (reason: std=0.007920 < 0.1)
  - detail8_means_CP5  (reason: std=0.004006 < 0.1)
  - detail9_means_CP5  (reason: std=0.000366 < 0.1)
  - detail10_means_CP5  (reason: std=0.000001 < 0.1)
  - detail8_variances_CP5  (reason: std=0.089623 < 0.1)
  - detail9_variances_CP5  (reason: std=0.001869 < 0.1)
  - detail10_variances_CP5  (reason: std=0.000003 < 0.1)
  - detail10_energies_CP5  (reason: std=0.014355 < 0.1)
  - detail10_entropies_CP5  (reason: std=0.062605 < 0.1)
  - FD_value_CP3  (reason: std=0.000000 < 0.1)
  - detail7_means_CP3  (reason: std=0.009246 < 0.1)
  - detail8_means_CP3  (reason: std=0.004609 < 0.1)
  - detail9_means_CP3  (reason: std=0.000422 < 0.1)
  - detail10_means_CP3  (reason: std=0.000002 < 0.1)
  - detail9_variances_CP3  (reason: std=0.002528 < 0.1)
  - detail10_variances_CP3  (reason: std=0.000004 < 0.1)
  - detail10_energies_CP3  (reason: std=0.019788 < 0.1)
  - detail10_entropies_CP3  (reason: std=0.079243 < 0.1)
  - FD_value_CP1  (reason: std=0.000000 < 0.1)
  - detail6_means_CP1  (reason: std=0.068652 < 0.1)
  - detail7_means_CP1  (reason: std=0.005873 < 0.1)
  - detail8_means_CP1  (reason: std=0.002955 < 0.1)
  - detail9_means_CP1  (reason: std=0.000270 < 0.1)
  - detail10_means_CP1  (reason: std=0.000001 < 0.1)
  - detail8_variances_CP1  (reason: std=0.046226 < 0.1)
  - detail9_variances_CP1  (reason: std=0.001070 < 0.1)
  - detail10_variances_CP1  (reason: std=0.000002 < 0.1)
  - detail10_energies_CP1  (reason: std=0.008507 < 0.1)
  - detail10_entropies_CP1  (reason: std=0.039742 < 0.1)
  - FD_value_CPz  (reason: std=0.000000 < 0.1)
  - detail6_means_CPz  (reason: std=0.053277 < 0.1)
  - detail7_means_CPz  (reason: std=0.004533 < 0.1)
  - detail8_means_CPz  (reason: std=0.002347 < 0.1)
  - detail9_means_CPz  (reason: std=0.000211 < 0.1)
  - detail10_means_CPz  (reason: std=0.000001 < 0.1)
  - detail8_variances_CPz  (reason: std=0.031157 < 0.1)
  - detail9_variances_CPz  (reason: std=0.000591 < 0.1)
  - detail10_variances_CPz  (reason: std=0.000001 < 0.1)
  - detail10_energies_CPz  (reason: std=0.004415 < 0.1)
  - detail10_entropies_CPz  (reason: std=0.025001 < 0.1)
  - FD_value_CP2  (reason: std=0.000000 < 0.1)
  - detail6_means_CP2  (reason: std=0.047164 < 0.1)
  - detail7_means_CP2  (reason: std=0.004004 < 0.1)
  - detail8_means_CP2  (reason: std=0.002087 < 0.1)
  - detail9_means_CP2  (reason: std=0.000187 < 0.1)
  - detail10_means_CP2  (reason: std=0.000001 < 0.1)
  - detail8_variances_CP2  (reason: std=0.029211 < 0.1)
  - detail9_variances_CP2  (reason: std=0.000466 < 0.1)
  - detail10_variances_CP2  (reason: std=0.000001 < 0.1)
  - detail10_energies_CP2  (reason: std=0.003444 < 0.1)
  - detail10_entropies_CP2  (reason: std=0.020859 < 0.1)
  - FD_value_CP4  (reason: std=0.000000 < 0.1)
  - detail7_means_CP4  (reason: std=0.009003 < 0.1)
  - detail8_means_CP4  (reason: std=0.004511 < 0.1)
  - detail9_means_CP4  (reason: std=0.000411 < 0.1)
  - detail10_means_CP4  (reason: std=0.000002 < 0.1)
  - detail9_variances_CP4  (reason: std=0.002252 < 0.1)
  - detail10_variances_CP4  (reason: std=0.000004 < 0.1)
  - detail10_energies_CP4  (reason: std=0.017190 < 0.1)
  - detail10_entropies_CP4  (reason: std=0.074903 < 0.1)
  - FD_value_CP6  (reason: std=0.000000 < 0.1)
  - detail6_means_CP6  (reason: std=0.081488 < 0.1)
  - detail7_means_CP6  (reason: std=0.006841 < 0.1)
  - detail8_means_CP6  (reason: std=0.003467 < 0.1)
  - detail9_means_CP6  (reason: std=0.000315 < 0.1)
  - detail10_means_CP6  (reason: std=0.000001 < 0.1)
  - detail8_variances_CP6  (reason: std=0.083253 < 0.1)
  - detail9_variances_CP6  (reason: std=0.001352 < 0.1)
  - detail10_variances_CP6  (reason: std=0.000002 < 0.1)
  - detail10_energies_CP6  (reason: std=0.010381 < 0.1)
  - detail10_entropies_CP6  (reason: std=0.050988 < 0.1)
  - FD_value_TP8  (reason: std=0.000000 < 0.1)
  - detail6_means_TP8  (reason: std=0.065576 < 0.1)
  - detail7_means_TP8  (reason: std=0.005535 < 0.1)
  - detail8_means_TP8  (reason: std=0.002763 < 0.1)
  - detail9_means_TP8  (reason: std=0.000252 < 0.1)
  - detail10_means_TP8  (reason: std=0.000001 < 0.1)
  - detail8_variances_TP8  (reason: std=0.047329 < 0.1)
  - detail9_variances_TP8  (reason: std=0.000910 < 0.1)
  - detail10_variances_TP8  (reason: std=0.000001 < 0.1)
  - detail10_energies_TP8  (reason: std=0.007174 < 0.1)
  - detail10_entropies_TP8  (reason: std=0.036490 < 0.1)
  - FD_value_P7  (reason: std=0.000000 < 0.1)
  - detail6_means_P7  (reason: std=0.079199 < 0.1)
  - detail7_means_P7  (reason: std=0.006835 < 0.1)
  - detail8_means_P7  (reason: std=0.003497 < 0.1)
  - detail9_means_P7  (reason: std=0.000322 < 0.1)
  - detail10_means_P7  (reason: std=0.000001 < 0.1)
  - detail8_variances_P7  (reason: std=0.058472 < 0.1)
  - detail9_variances_P7  (reason: std=0.001455 < 0.1)
  - detail10_variances_P7  (reason: std=0.000002 < 0.1)
  - detail10_energies_P7  (reason: std=0.010883 < 0.1)
  - detail10_entropies_P7  (reason: std=0.049478 < 0.1)
  - FD_value_P5  (reason: std=0.000000 < 0.1)
  - detail6_means_P5  (reason: std=0.086894 < 0.1)
  - detail7_means_P5  (reason: std=0.007415 < 0.1)
  - detail8_means_P5  (reason: std=0.003775 < 0.1)
  - detail9_means_P5  (reason: std=0.000345 < 0.1)
  - detail10_means_P5  (reason: std=0.000001 < 0.1)
  - detail8_variances_P5  (reason: std=0.078393 < 0.1)
  - detail9_variances_P5  (reason: std=0.001688 < 0.1)
  - detail10_variances_P5  (reason: std=0.000003 < 0.1)
  - detail10_energies_P5  (reason: std=0.012838 < 0.1)
  - detail10_entropies_P5  (reason: std=0.057270 < 0.1)
  - FD_value_P3  (reason: std=0.000000 < 0.1)
  - detail7_means_P3  (reason: std=0.008829 < 0.1)
  - detail8_means_P3  (reason: std=0.004391 < 0.1)
  - detail9_means_P3  (reason: std=0.000404 < 0.1)
  - detail10_means_P3  (reason: std=0.000001 < 0.1)
  - detail9_variances_P3  (reason: std=0.002283 < 0.1)
  - detail10_variances_P3  (reason: std=0.000004 < 0.1)
  - detail10_energies_P3  (reason: std=0.017333 < 0.1)
  - detail10_entropies_P3  (reason: std=0.071962 < 0.1)
  - FD_value_P1  (reason: std=0.000000 < 0.1)
  - detail6_means_P1  (reason: std=0.051494 < 0.1)
  - detail7_means_P1  (reason: std=0.004471 < 0.1)
  - detail8_means_P1  (reason: std=0.002354 < 0.1)
  - detail9_means_P1  (reason: std=0.000213 < 0.1)
  - detail10_means_P1  (reason: std=0.000001 < 0.1)
  - detail8_variances_P1  (reason: std=0.027812 < 0.1)
  - detail9_variances_P1  (reason: std=0.000643 < 0.1)
  - detail10_variances_P1  (reason: std=0.000001 < 0.1)
  - detail10_energies_P1  (reason: std=0.004823 < 0.1)
  - detail10_entropies_P1  (reason: std=0.026258 < 0.1)
  - FD_value_Pz  (reason: std=0.000000 < 0.1)
  - detail6_means_Pz  (reason: std=0.049050 < 0.1)
  - detail7_means_Pz  (reason: std=0.004264 < 0.1)
  - detail8_means_Pz  (reason: std=0.002233 < 0.1)
  - detail9_means_Pz  (reason: std=0.000204 < 0.1)
  - detail10_means_Pz  (reason: std=0.000001 < 0.1)
  - detail8_variances_Pz  (reason: std=0.025253 < 0.1)
  - detail9_variances_Pz  (reason: std=0.000574 < 0.1)
  - detail10_variances_Pz  (reason: std=0.000001 < 0.1)
  - detail10_energies_Pz  (reason: std=0.004127 < 0.1)
  - detail10_entropies_Pz  (reason: std=0.023012 < 0.1)
  - FD_value_P2  (reason: std=0.000000 < 0.1)
  - detail6_means_P2  (reason: std=0.059851 < 0.1)
  - detail7_means_P2  (reason: std=0.005123 < 0.1)
  - detail8_means_P2  (reason: std=0.002612 < 0.1)
  - detail9_means_P2  (reason: std=0.000240 < 0.1)
  - detail10_means_P2  (reason: std=0.000001 < 0.1)
  - detail8_variances_P2  (reason: std=0.037010 < 0.1)
  - detail9_variances_P2  (reason: std=0.000760 < 0.1)
  - detail10_variances_P2  (reason: std=0.000001 < 0.1)
  - detail10_energies_P2  (reason: std=0.005618 < 0.1)
  - detail10_entropies_P2  (reason: std=0.030057 < 0.1)
  - FD_value_P4  (reason: std=0.000000 < 0.1)
  - detail6_means_P4  (reason: std=0.093583 < 0.1)
  - detail7_means_P4  (reason: std=0.008056 < 0.1)
  - detail8_means_P4  (reason: std=0.004011 < 0.1)
  - detail9_means_P4  (reason: std=0.000367 < 0.1)
  - detail10_means_P4  (reason: std=0.000001 < 0.1)
  - detail8_variances_P4  (reason: std=0.085907 < 0.1)
  - detail9_variances_P4  (reason: std=0.001818 < 0.1)
  - detail10_variances_P4  (reason: std=0.000003 < 0.1)
  - detail10_energies_P4  (reason: std=0.013694 < 0.1)
  - detail10_entropies_P4  (reason: std=0.060957 < 0.1)
  - FD_value_P6  (reason: std=0.000000 < 0.1)
  - detail6_means_P6  (reason: std=0.069807 < 0.1)
  - detail7_means_P6  (reason: std=0.005971 < 0.1)
  - detail8_means_P6  (reason: std=0.003025 < 0.1)
  - detail9_means_P6  (reason: std=0.000277 < 0.1)
  - detail10_means_P6  (reason: std=0.000001 < 0.1)
  - detail8_variances_P6  (reason: std=0.050745 < 0.1)
  - detail9_variances_P6  (reason: std=0.001041 < 0.1)
  - detail10_variances_P6  (reason: std=0.000002 < 0.1)
  - detail10_energies_P6  (reason: std=0.007910 < 0.1)
  - detail10_entropies_P6  (reason: std=0.039346 < 0.1)
  - FD_value_P8  (reason: std=0.000000 < 0.1)
  - detail6_means_P8  (reason: std=0.046818 < 0.1)
  - detail7_means_P8  (reason: std=0.004111 < 0.1)
  - detail8_means_P8  (reason: std=0.002134 < 0.1)
  - detail9_means_P8  (reason: std=0.000194 < 0.1)
  - detail10_means_P8  (reason: std=0.000001 < 0.1)
  - detail8_variances_P8  (reason: std=0.020007 < 0.1)
  - detail9_variances_P8  (reason: std=0.000513 < 0.1)
  - detail10_variances_P8  (reason: std=0.000001 < 0.1)
  - detail10_energies_P8  (reason: std=0.003861 < 0.1)
  - detail10_entropies_P8  (reason: std=0.021682 < 0.1)
  - FD_value_PO7  (reason: std=0.000000 < 0.1)
  - detail6_means_PO7  (reason: std=0.039264 < 0.1)
  - detail7_means_PO7  (reason: std=0.003457 < 0.1)
  - detail8_means_PO7  (reason: std=0.001970 < 0.1)
  - detail9_means_PO7  (reason: std=0.000181 < 0.1)
  - detail10_means_PO7  (reason: std=0.000001 < 0.1)
  - detail8_variances_PO7  (reason: std=0.015118 < 0.1)
  - detail9_variances_PO7  (reason: std=0.000471 < 0.1)
  - detail10_variances_PO7  (reason: std=0.000001 < 0.1)
  - detail10_energies_PO7  (reason: std=0.003524 < 0.1)
  - detail10_entropies_PO7  (reason: std=0.019840 < 0.1)
  - FD_value_PO3  (reason: std=0.000000 < 0.1)
  - detail6_means_PO3  (reason: std=0.054135 < 0.1)
  - detail7_means_PO3  (reason: std=0.004794 < 0.1)
  - detail8_means_PO3  (reason: std=0.002524 < 0.1)
  - detail9_means_PO3  (reason: std=0.000233 < 0.1)
  - detail10_means_PO3  (reason: std=0.000001 < 0.1)
  - detail8_variances_PO3  (reason: std=0.027785 < 0.1)
  - detail9_variances_PO3  (reason: std=0.000776 < 0.1)
  - detail10_variances_PO3  (reason: std=0.000001 < 0.1)
  - detail10_energies_PO3  (reason: std=0.005719 < 0.1)
  - detail10_entropies_PO3  (reason: std=0.029440 < 0.1)
  - FD_value_POz  (reason: std=0.000000 < 0.1)
  - detail6_means_POz  (reason: std=0.036693 < 0.1)
  - detail7_means_POz  (reason: std=0.003273 < 0.1)
  - detail8_means_POz  (reason: std=0.001785 < 0.1)
  - detail9_means_POz  (reason: std=0.000164 < 0.1)
  - detail10_means_POz  (reason: std=0.000001 < 0.1)
  - detail8_variances_POz  (reason: std=0.022339 < 0.1)
  - detail9_variances_POz  (reason: std=0.000367 < 0.1)
  - detail10_variances_POz  (reason: std=0.000001 < 0.1)
  - detail10_energies_POz  (reason: std=0.002938 < 0.1)
  - detail10_entropies_POz  (reason: std=0.017753 < 0.1)
  - FD_value_PO4  (reason: std=0.000000 < 0.1)
  - detail6_means_PO4  (reason: std=0.042268 < 0.1)
  - detail7_means_PO4  (reason: std=0.003767 < 0.1)
  - detail8_means_PO4  (reason: std=0.001952 < 0.1)
  - detail9_means_PO4  (reason: std=0.000178 < 0.1)
  - detail10_means_PO4  (reason: std=0.000001 < 0.1)
  - detail8_variances_PO4  (reason: std=0.016957 < 0.1)
  - detail9_variances_PO4  (reason: std=0.000424 < 0.1)
  - detail10_variances_PO4  (reason: std=0.000001 < 0.1)
  - detail10_energies_PO4  (reason: std=0.003116 < 0.1)
  - detail10_entropies_PO4  (reason: std=0.018229 < 0.1)
  - FD_value_PO8  (reason: std=0.000000 < 0.1)
  - detail6_means_PO8  (reason: std=0.071101 < 0.1)
  - detail7_means_PO8  (reason: std=0.006110 < 0.1)
  - detail8_means_PO8  (reason: std=0.003083 < 0.1)
  - detail9_means_PO8  (reason: std=0.000280 < 0.1)
  - detail10_means_PO8  (reason: std=0.000001 < 0.1)
  - detail8_variances_PO8  (reason: std=0.046419 < 0.1)
  - detail9_variances_PO8  (reason: std=0.001083 < 0.1)
  - detail10_variances_PO8  (reason: std=0.000002 < 0.1)
  - detail10_energies_PO8  (reason: std=0.008201 < 0.1)
  - detail10_entropies_PO8  (reason: std=0.040011 < 0.1)
  - FD_value_O1  (reason: std=0.000000 < 0.1)
  - detail6_means_O1  (reason: std=0.093745 < 0.1)
  - detail7_means_O1  (reason: std=0.008087 < 0.1)
  - detail8_means_O1  (reason: std=0.004016 < 0.1)
  - detail9_means_O1  (reason: std=0.000373 < 0.1)
  - detail10_means_O1  (reason: std=0.000001 < 0.1)
  - detail8_variances_O1  (reason: std=0.080693 < 0.1)
  - detail9_variances_O1  (reason: std=0.002007 < 0.1)
  - detail10_variances_O1  (reason: std=0.000003 < 0.1)
  - detail10_energies_O1  (reason: std=0.014951 < 0.1)
  - detail10_entropies_O1  (reason: std=0.063124 < 0.1)
  - FD_value_Oz  (reason: std=0.000000 < 0.1)
  - detail7_means_Oz  (reason: std=0.009067 < 0.1)
  - detail8_means_Oz  (reason: std=0.004486 < 0.1)
  - detail9_means_Oz  (reason: std=0.000416 < 0.1)
  - detail10_means_Oz  (reason: std=0.000001 < 0.1)
  - detail9_variances_Oz  (reason: std=0.002467 < 0.1)
  - detail10_variances_Oz  (reason: std=0.000004 < 0.1)
  - detail10_energies_Oz  (reason: std=0.018306 < 0.1)
  - detail10_entropies_Oz  (reason: std=0.073886 < 0.1)
  - FD_value_O2  (reason: std=0.000000 < 0.1)
  - detail6_means_O2  (reason: std=0.025599 < 0.1)
  - detail7_means_O2  (reason: std=0.002322 < 0.1)
  - detail8_means_O2  (reason: std=0.001332 < 0.1)
  - detail9_means_O2  (reason: std=0.000124 < 0.1)
  - detail10_means_O2  (reason: std=0.000000 < 0.1)
  - detail8_variances_O2  (reason: std=0.009521 < 0.1)
  - detail9_variances_O2  (reason: std=0.000230 < 0.1)
  - detail10_variances_O2  (reason: std=0.000000 < 0.1)
  - detail10_energies_O2  (reason: std=0.001757 < 0.1)
  - detail10_entropies_O2  (reason: std=0.010930 < 0.1)
  - FD_value_F9  (reason: std=0.000000 < 0.1)
  - detail7_means_F9  (reason: std=0.008935 < 0.1)
  - detail8_means_F9  (reason: std=0.004280 < 0.1)
  - detail9_means_F9  (reason: std=0.000398 < 0.1)
  - detail10_means_F9  (reason: std=0.000001 < 0.1)
  - detail8_variances_F9  (reason: std=0.095211 < 0.1)
  - detail9_variances_F9  (reason: std=0.002137 < 0.1)
  - detail10_variances_F9  (reason: std=0.000004 < 0.1)
  - detail10_energies_F9  (reason: std=0.016892 < 0.1)
  - detail10_entropies_F9  (reason: std=0.069801 < 0.1)
  - FD_value_F10  (reason: std=0.000000 < 0.1)
  - detail6_means_F10  (reason: std=0.066916 < 0.1)
  - detail7_means_F10  (reason: std=0.005676 < 0.1)
  - detail8_means_F10  (reason: std=0.002772 < 0.1)
  - detail9_means_F10  (reason: std=0.000255 < 0.1)
  - detail10_means_F10  (reason: std=0.000001 < 0.1)
  - detail8_variances_F10  (reason: std=0.046570 < 0.1)
  - detail9_variances_F10  (reason: std=0.000888 < 0.1)
  - detail10_variances_F10  (reason: std=0.000001 < 0.1)
  - detail10_energies_F10  (reason: std=0.006968 < 0.1)
  - detail10_entropies_F10  (reason: std=0.035888 < 0.1)
[EEG] Final kept features: 1830
Extracting ECG features...
ECG features done. Extracting GSR features...
GSR features done. Extracting Respiration features...
All features extracted. Training models...

[PHYSIO] Dropped features due to NaNs:
  - ecg_mean_RR  (reason: contains NaN in at least one sample)
  - ecg_std_RR  (reason: contains NaN in at least one sample)
  - ecg_mean_HR  (reason: contains NaN in at least one sample)
  - ecg_std_HR  (reason: contains NaN in at least one sample)
  - ecg_mean_R_amplitude  (reason: contains NaN in at least one sample)
  - ecg_std_R_amplitude  (reason: contains NaN in at least one sample)
  - ecg_std_QRS_duration  (reason: contains NaN in at least one sample)
  - ecg_mean_QRS_duration  (reason: contains NaN in at least one sample)
  - ecg_Entropy  (reason: contains NaN in at least one sample)
  - ecg_SampEn  (reason: contains NaN in at least one sample)
  - gsr_mean_SCR_amplitude  (reason: contains NaN in at least one sample)
  - gsr_mean_SCR_latency  (reason: contains NaN in at least one sample)

[PHYSIO] Dropped features due to low variance (< 0.01):
  - ecg_LF_power  (reason: std=0.000000 < 0.01)
  - ecg_LF_HF_ratio  (reason: std=0.000000 < 0.01)
  - resp_LF_power  (reason: std=0.000000 < 0.01)
  - resp_LF_HF_ratio  (reason: std=0.000000 < 0.01)
  - resp_FD_value  (reason: std=0.001063 < 0.01)
  - gsr_std_SCL  (reason: std=0.004487 < 0.01)
  - gsr_slope_SCL  (reason: std=0.002513 < 0.01)
  - gsr_low_band_power  (reason: std=0.000000 < 0.01)
  - gsr_high_band_power  (reason: std=0.000002 < 0.01)
  - gsr_FD_value  (reason: std=0.002671 < 0.01)
[PHYSIO] Final kept features: 17
[PHYSIO] ECG: kept 1/13 (dropped NaN=10, dropped low-variance=2)
[PHYSIO] RESP: kept 10/13 (dropped NaN=0, dropped low-variance=3)
[PHYSIO] GSR: kept 6/13 (dropped NaN=2, dropped low-variance=5)
Models trained. Preparing results dict...
svm_lin_eeg: 0.9529999999999998
svm_rbf_eeg: 0.9026666666666666
lda_eeg: 0.9226666666666666
svm_lin_ph: 0.5889999999999999
svm_rbf_ph: 0.7386666666666667
lda_ph: 0.6563333333333331
svm_lin_both: 0.9536666666666666
svm_rbf_both: 0.9183333333333332
lda_both: 0.9286666666666666
feature_names_eeg_first_channel: ['mean_amplitude_FP1', 'std_amplitude_FP1', 'skewness_FP1', 'kurtosis_chFP1', 'ptp_amplitude_FP1', 'zero_crossings_FP1', 'delta_power_FP1', 'theta_power_FP1', 'alpha_power_FP1', 'beta_power_FP1', 'gamma_power_FP1', 'total_power_FP1', 'Entropy_value_FP1', 'SampEn_value_FP1', 'FD_value_FP1', 'W_approx_mean_FP1', 'detail5_means_FP1', 'detail6_means_FP1', 'detail7_means_FP1', 'detail8_means_FP1', 'detail9_means_FP1', 'detail10_means_FP1', 'detail5_variances_FP1', 'detail6_variances_FP1', 'detail7_variances_FP1', 'detail8_variances_FP1', 'detail9_variances_FP1', 'detail10_variances_FP1', 'detail5_energies_FP1', 'detail6_energies_FP1', 'detail7_energies_FP1', 'detail8_energies_FP1', 'detail9_energies_FP1', 'detail10_energies_FP1', 'detail5_entropies_FP1', 'detail6_entropies_FP1', 'detail7_entropies_FP1', 'detail8_entropies_FP1', 'detail9_entropies_FP1', 'detail10_entropies_FP1']

Process finished with exit code 0
ype=float).ravel()
        y = y - y.mean()
        num = np.sum(comp_T * y[:, None], axis=0)
        den = np.sqrt(np.sum(comp_T**2, axis=0) * np.sum(y**2))
        return (num / (den + 1e-12))

    # If ecg is constant zeros, correlations will be ~0 and won't select components—fine.
    ecg_ica_corr   = corr_with(ecg)
    blink_ica_corr = corr_with(blink)
    move_ica_corr  = corr_with(move)

    # Peakiness heuristic to catch bursts
    noise_ica_peaks = np.zeros(ica_n, dtype=float)
    std_vals = icasig.std(axis=1, ddof=0)
    for i in range(ica_n):
        peaks, _ = find_peaks(icasig[i, :], height=4*std_vals[i] if std_vals[i] > 0 else 0, distance=max(1, int(fs/2)))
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

def sampen(data, m, r):
    x = np.asarray(data, dtype=float).ravel()
    N = x.size; tol = r * x.std(ddof=0)
    def _phi(m):
        count = 0
        for i in range(N - m):
            Xi = x[i:i+m]
            for j in range(i+1, N - m):
                Xj = x[j:j+m]
                if np.max(np.abs(Xi - Xj)) < tol:
                    count += 1
        denom = (N - m) * (N - m - 1) / 2.0
        if denom <= 0: return 1e-10
        return max(count, 1e-10) / denom
    phi_m  = _phi(m); phi_m1 = _phi(m+1)
    return -np.log(phi_m1 / (phi_m + 1e-12))

def approximate_entropy(x, m=2, r=0.2):
    x = np.asarray(x, dtype=float).ravel()
    N = x.size; tol = r * x.std(ddof=0)
    def _C(m):
        patterns = np.array([x[i:i+m] for i in range(N - m + 1)])
        counts = np.zeros(patterns.shape[0], dtype=float)
        for i in range(patterns.shape[0]):
            d = np.max(np.abs(patterns - patterns[i]), axis=1)
            counts[i] = np.mean(d <= tol)
        return np.mean(counts)
    return np.log(_C(m)) - np.log(_C(m+1) + 1e-12)

def bandpower(*args):
    if len(args) == 3 and isinstance(args[1], (np.ndarray, list, tuple)):
        Pxx = np.asarray(args[0], dtype=float).ravel()
        f = np.asarray(args[1], dtype=float).ravel()
        f1, f2 = args[2]
        mask = (f >= f1) & (f <= f2)
        if not np.any(mask): return 0.0
        try:    return np.trapezoid(Pxx[mask], f[mask])
        except: return np.trapz(Pxx[mask], f[mask])
    elif len(args) == 3 and np.isscalar(args[1]):
        x, fs, (f1, f2) = np.asarray(args[0], dtype=float).ravel(), float(args[1]), args[2]
        f, Pxx = welch(x, fs=fs, window='hamming', nperseg=int(2*fs), noverlap=int(fs), nfft=int(8*fs))
        mask = (f >= f1) & (f <= f2)
        if not np.any(mask): return 0.0
        try:    return np.trapezoid(Pxx[mask], f[mask])
        except: return np.trapz(Pxx[mask], f[mask])
    else:
        raise ValueError("bandpower called with unsupported arguments")

def get_eeg_featuresV2(eeg_full, fs, ch, timesmp):
    nf = 40
    feat_mat = np.full((len(timesmp), nf), np.nan)
    eeg_full = np.asarray(eeg_full, dtype=float).ravel()
    for t, ts in enumerate(timesmp):
        start = max(0, int(ts - 0.5*fs))
        end   = min(eeg_full.size, int(ts + 7.5*fs))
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
        cA = coeffs[0]; details = coeffs[1:]
        approx_mean = np.mean(cA)
        detail_means = np.array([np.mean(c) for c in details])
        detail_vars  = np.array([np.var(c) for c in details])
        detail_energy = np.array([np.sum(c**2) for c in details])
        detail_entropy = np.array([-np.sum((c**2) * np.log((c**2) + 1e-12)) for c in details])
        D5_to_D10_means   = detail_means[-6:]
        D5_to_D10_vars    = detail_vars[-6:]
        D5_to_D10_energy  = detail_energy[-6:]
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

def simpleSVM(X, y, features_in):
    numIter = 30
    X = np.asarray(X, dtype=float); y = np.asarray(y).ravel()
    features_in = np.asarray(features_in, dtype=int)
    model0 = []; model1 = []; model2 = []
    for _ in range(numIter):
        indsPerm = rng_global.permutation(len(y))
        cut = int(round(len(y)*0.75))
        indsTrain = indsPerm[:cut]; indsTest = indsPerm[cut:]
        Xtrain = X[indsTrain][:, features_in]; Ytrain = y[indsTrain]
        SVM_lin = SVC(kernel='linear'); SVM_rbf = SVC(kernel='rbf'); LDAmodel = LDA()
        SVM_lin.fit(Xtrain, Ytrain); SVM_rbf.fit(Xtrain, Ytrain); LDAmodel.fit(Xtrain, Ytrain)
        Xtest = X[indsTest][:, features_in]; Ytest = y[indsTest]
        model0.append((SVM_lin.predict(Xtest) == Ytest).mean())
        model1.append((SVM_rbf.predict(Xtest) == Ytest).mean())
        model2.append((LDAmodel.predict(Xtest) == Ytest).mean())
    return float(np.mean(model0)), float(np.mean(model1)), float(np.mean(model2))

# ---------- NEW: block utilities for the 7-block EEG-only session ----------
def build_block_indices(block_pattern, trials_per_block=40):
    """
    block_pattern: list like [0,2,2,0,0,2,2]
    returns: two lists of starting trial indices (1-based) for 0-back and 2-back blocks
    """
    starts = [1 + i*trials_per_block for i in range(len(block_pattern))]
    zero_starts = [s for s, lbl in zip(starts, block_pattern) if lbl == 0]
    two_starts  = [s for s, lbl in zip(starts, block_pattern) if lbl == 2]
    return zero_starts, two_starts

def gather_block(eeg, trigger, fs, block_starts, trials_per_block=40, pad_trials=1):
    """
    Concatenate data segments for given block starts.
    For each block, take from (first_trial - 1) trigger - fs  to  (last_trial) trigger + fs.
    Returns: (stacked_data, stacked_triggers_of_selected_blocks)
    """
    segs = []; trs = []
    for s in block_starts:
        first = s
        last  = s + trials_per_block - 1
        # clip within available triggers
        first = max(first, 1)
        last  = min(last, len(trigger))
        # segment around block
        start_idx = int(trigger[first-1] - fs)
        end_idx   = int(trigger[last-1]  + fs)
        start_idx = max(0, start_idx)
        end_idx   = min(eeg.shape[0], end_idx)
        segs.append(eeg[start_idx:end_idx, :])
        trs.extend(trigger[first-1:last])
    return (np.vstack(segs) if len(segs) else np.empty((0, eeg.shape[1]))), np.array(trs, dtype=int)

# ---------- MAIN ----------
def main_n_back_py(file_name):
    with h5py.File(file_name, 'r') as f:
        data = np.array(f['/RawData/Samples'])
        trigger = np.array(f['/AsynchronData/Time']).astype(int).ravel()
        data_acq = np.array(f['/RawData/AcquisitionTaskDescription']).astype(str)

    print("Raw data shape:", data.shape)
    print("Trigger len:", trigger.size, "first 5:", trigger[:5])

    # Parse sampling freq + channel names
    xml_text = "".join(list(np.asarray(data_acq, dtype=str).ravel())).replace("\x00", "")
    fs = 1200.0
    ch_names = [None] * data.shape[1]

    channel_labels = [
        'FP1','FPz','FP2','AF7','AF3','AF4','AF8','F7','F5','F3',
        'F1','Fz','F2','F4','F6','F8','FT7','FC5','FC3','FC1',
        'FCz','FC2','FC4','FC6','FT8','T7','C5','C3','C1','Cz',
        'C2','C4','C6','T8','TP7','CP5','CP3','CP1','CPz','CP2',
        'CP4','CP6','TP8','P7','P5','P3','P1','Pz','P2','P4',
        'P6','P8','PO7','PO3','POz','PO4','PO8','O1','Oz','O2',
        'F9','F10','A1','A2'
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
        if m: fs = float(m.group(1))

    # Remove A1/A2 if present (just in case they exist as EEG references)
    keep_mask = [(c is not None) and ('A1' not in c) and ('A2' not in c) for c in ch_names]
    data = data[:, keep_mask]
    ch_names = [c for c, k in zip(ch_names, keep_mask) if k]

    # Crop around the experiment timeline
    t0 = int(trigger.min()); tN = int(trigger.max())
    start = max(0, int(t0 - 4 * fs)); end = min(data.shape[0], int(tN + 8 * fs))
    if end <= start:
        raise ValueError(f"Bad window: start={start}, end={end}, fs={fs}, min_trig={t0}, max_trig={tN}, n_samples={data.shape[0]}")
    data = data[start:end, :]
    trigger = trigger - t0 + int(4 * fs)
    print("Cropped data shape:", data.shape)

    # Bandpass EEG
    data_filt = filter_bandpass(data, ch_names, fs)

    # Build blink/move proxies from frontal EEG
    # Prefer FP1/FPz/FP2 if present, else use channel 0.
    def find_first(names, subs):
        for i, nm in enumerate(names):
            if nm and any(s in nm.upper() for s in subs):
                return i
        return None
    frontal_idx = find_first(ch_names, ['FP1','FPZ','FP2','AF3','AF4'])
    if frontal_idx is None: frontal_idx = 0
    blink_proxy = data_filt[:, frontal_idx]
    move_proxy  = blink_proxy
    ecg_proxy   = np.zeros_like(blink_proxy)  # no ECG in EEG-only: safe neutral proxy

    print("\nData cropped. Starting ICA...")
    eeg_clean, W, T = filter_ICA_auto(data_filt, ecg_proxy, blink_proxy, move_proxy, fs)
    print("ICA done. Extracting EEG features...")

    # ---- Build 0-back / 2-back trial sets from your 7-block pattern ----
    block_pattern = [0, 2, 2, 0, 0, 2, 2]     # << your session layout
    trials_per_block = 40
    blk0_starts, blk2_starts = build_block_indices(block_pattern, trials_per_block)

    # Gather data windows and the trigger sequences per condition
    eeg_blk0, trigger_blk0 = gather_block(eeg_clean, trigger, fs, blk0_starts, trials_per_block)
    eeg_blk2, trigger_blk2 = gather_block(eeg_clean, trigger, fs, blk2_starts, trials_per_block)

    # Feature extraction per EEG channel (use the full cleaned stream per channel with condition triggers)
    nc = eeg_clean.shape[1]; nf = 40
    # We compute features against the block-specific trigger sequences (length = 40 * #blocks in that condition)
    feat_mat0 = np.full((len(trigger_blk0), nf*nc), np.nan); feat_name0 = [None]*(nf*nc)
    feat_mat2 = np.full((len(trigger_blk2), nf*nc), np.nan); feat_name2 = [None]*(nf*nc)

    for ch in range(nc):
        signal_ch = eeg_clean[:, ch]
        feats0, names0 = get_eeg_featuresV2(signal_ch, fs, ch_names[ch] if ch < len(ch_names) else f"ch{ch}", trigger_blk0)
        feats2, names2 = get_eeg_featuresV2(signal_ch, fs, ch_names[ch] if ch < len(ch_names) else f"ch{ch}", trigger_blk2)
        feat_mat0[:, ch*nf:(ch+1)*nf] = feats0
        feat_mat2[:, ch*nf:(ch+1)*nf] = feats2
        if ch == 0:
            feat_name0[:nf] = names0
            feat_name2[:nf] = names2

    print("EEG features done. Training models...")

    # ---- Stack conditions and train (EEG only) ----
    X_full = np.vstack([feat_mat0, feat_mat2])
    y = np.concatenate([np.zeros(feat_mat0.shape[0]), np.ones(feat_mat2.shape[0])])

    # Names for columns (same across conditions)
    eeg_feature_names = []
    for ch in range(nc):
        base = feat_name0[:nf]
        eeg_feature_names.extend([n.replace(str(ch_names[0]), str(ch_names[ch])) if ch < len(ch_names) else f"{n}_ch{ch}"
                                  for n in base])

    # 1) Drop NaN columns (strict: any NaN)
    col_has_nan = np.any(np.isnan(X_full), axis=0)
    if np.any(col_has_nan):
        print("\n[EEG] Dropped features due to NaNs:")
        for idx in np.where(col_has_nan)[0]:
            print(f"  - {eeg_feature_names[idx]}  (NaN present)")
    else:
        print("\n[EEG] No features dropped for NaNs.")
    X_no_nan = X_full[:, ~col_has_nan]
    names_no_nan = [n for n, keep in zip(eeg_feature_names, ~col_has_nan) if keep]

    # 2) Drop very low-variance
    std_cols = np.std(X_no_nan, axis=0)
    lowvar_mask = std_cols < 0.1
    if np.any(lowvar_mask):
        print("\n[EEG] Dropped features due to low variance (< 0.1):")
        for name, s in zip(np.array(names_no_nan)[lowvar_mask], std_cols[lowvar_mask]):
            print(f"  - {name}  (std={s:.6f})")
    else:
        print("\n[EEG] No features dropped for low variance.")
    X = X_no_nan[:, ~lowvar_mask]
    names_kept = [n for n, keep in zip(names_no_nan, ~lowvar_mask) if keep]
    print(f"[EEG] Final kept features: {len(names_kept)}")

    # Normalize and train
    mn = X.min(axis=0); rg = np.ptp(X, axis=0); rg[rg == 0] = 1.0
    X_norm = (X - mn) / rg
    svm_lin_eeg, svm_rbf_eeg, lda_eeg = simpleSVM(X_norm, y, np.arange(X_norm.shape[1]))

    print("Models trained. Preparing results dict...")
    print(f"svm_lin_eeg: {svm_lin_eeg:.3f}")
    print(f"svm_rbf_eeg: {svm_rbf_eeg:.3f}")
    print(f"lda_eeg: {lda_eeg:.3f}")

    return {
        'svm_lin_eeg': svm_lin_eeg,
        'svm_rbf_eeg': svm_rbf_eeg,
        'lda_eeg': lda_eeg,
        'feature_names_eeg_first_channel': feat_name0[:40]
    }
# =============================================================================
# End
# =============================================================================
