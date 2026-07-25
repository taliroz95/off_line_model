from __future__ import annotations

import json
import math
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from mne.io import BaseRaw
from mne._fiff.utils import _mult_cal_one

ROOT = Path(r'C:\Users\USER\Desktop\thesis\Anaysis\simulated_biosignal_methods_package\simulation_biosignal_methods')
ZIP_PATH = Path(r'C:\Users\USER\Desktop\thesis\Anaysis\simulated_biosignal_methods_package\simulation_biosignal_methods_package.zip')
SFREQ = 1200.0
WINDOW_SEC = 8.0
BASELINE_SEC = 60.0
SESSION = 'a'
RUN = '01'
SUBJECTS = ['011', '012', '013', '014']
TASKS = ['color', 'nback', 'rotation', 'switch']
TRAINING_COUNTS = {'color': 8, 'nback': 22, 'rotation': 12, 'switch': 24}
TRIALS_PER_BLOCK = {'color': 16, 'nback': 40, 'rotation': 12, 'switch': 40}
BLOCK_ORDER = ['easy', 'hard', 'hard', 'easy', 'easy', 'hard', 'hard', 'easy']

CHANNELS_PATH = Path(r'C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf\sub-001\ses-a\eeg\sub-001_ses-a_task-color_run-01_channels.tsv')
channels_df = pd.read_csv(CHANNELS_PATH, sep='\t')
EEG_CHS = [r['name'] for _, r in channels_df.iterrows() if r['type'] == 'EEG' and r['name'] not in {'A1', 'A2'}]
assert len(EEG_CHS) == 62, len(EEG_CHS)
ALL_CHS = EEG_CHS + ['ecg', 'gsr', 'resp']
CH_TYPES = ['eeg'] * len(EEG_CHS) + ['ecg', 'gsr', 'resp']

FRONTAL_REF = ['F3', 'Fz', 'F4', 'FC1', 'FCz', 'FC2']
POSTERIOR_REF = ['P3', 'Pz', 'P4', 'PO3', 'POz', 'PO4', 'O1', 'Oz', 'O2']
FRONTAL_EXT = [ch for ch in EEG_CHS if ch.startswith(('FP', 'AF', 'F', 'FC')) and ch not in ['FT7', 'FT8']]
POSTERIOR_EXT = [ch for ch in EEG_CHS if ch.startswith(('P', 'PO', 'O'))]

# Frequencies are exact integer cycles in 8 s: 6 Hz, 10 Hz, 18 Hz.
EEG_FREQS = {'theta': 6.0, 'alpha': 10.0, 'beta': 18.0}

def eeg_power_profile(state: str) -> dict[str, dict[str, float]]:
    """Return per-channel absolute powers in microvolt^2 for theta/alpha/beta."""
    # Defaults are deliberately simple and clean.
    if state == 'baseline':
        theta_default, alpha_default, beta_default = 3.0, 8.0, 5.0
        frontal_theta, posterior_alpha, beta_all = 4.0, 16.0, 5.0
    elif state in {'easy', 'training'}:
        theta_default, alpha_default, beta_default = 3.5, 8.0, 5.5
        frontal_theta, posterior_alpha, beta_all = 6.0, 14.0, 5.5
    elif state == 'hard':
        theta_default, alpha_default, beta_default = 5.0, 7.0, 8.0
        frontal_theta, posterior_alpha, beta_all = 12.0, 8.0, 8.0
    else:
        raise ValueError(state)
    out = {}
    for ch in EEG_CHS:
        theta = theta_default
        alpha = alpha_default
        beta = beta_all if ch in EEG_CHS else beta_default
        if ch in FRONTAL_REF:
            theta = frontal_theta
        elif ch in FRONTAL_EXT:
            theta = max(theta, frontal_theta * 0.75)
        if ch in POSTERIOR_REF:
            alpha = posterior_alpha
        elif ch in POSTERIOR_EXT:
            alpha = max(alpha, posterior_alpha * 0.80)
        out[ch] = {'theta': theta, 'alpha': alpha, 'beta': beta}
    return out

PHYS = {
    'baseline': {
        'hr_bpm': 60.0, 'rr_s': 1.0,
        'resp_rate_bpm': 10.0, 'resp_amp_L': 0.70,
        'scl_uS': 5.0, 'scl_slope_uS_s': 0.0,
        'scr_onsets_s': [], 'scr_amps_uS': [], 'scr_rise_s': 1.0, 'scr_tau_s': 2.0,
    },
    'training': {
        'hr_bpm': 75.0, 'rr_s': 0.8,
        'resp_rate_bpm': 12.0, 'resp_amp_L': 0.80,
        'scl_uS': 6.0, 'scl_slope_uS_s': 0.0,
        'scr_onsets_s': [2.0], 'scr_amps_uS': [0.10], 'scr_rise_s': 1.0, 'scr_tau_s': 2.0,
    },
    'easy': {
        'hr_bpm': 75.0, 'rr_s': 0.8,
        'resp_rate_bpm': 12.0, 'resp_amp_L': 0.80,
        'scl_uS': 6.0, 'scl_slope_uS_s': 0.0,
        'scr_onsets_s': [2.0], 'scr_amps_uS': [0.10], 'scr_rise_s': 1.0, 'scr_tau_s': 2.0,
    },
    'hard': {
        'hr_bpm': 90.0, 'rr_s': 2.0 / 3.0,
        'resp_rate_bpm': 18.0, 'resp_amp_L': 1.10,
        'scl_uS': 9.0, 'scl_slope_uS_s': 0.04,
        'scr_onsets_s': [1.0, 3.5, 6.0], 'scr_amps_uS': [0.25, 0.25, 0.25], 'scr_rise_s': 1.0, 'scr_tau_s': 2.0,
    },
}

FEATURE_COLUMNS = []
for ch in EEG_CHS:
    FEATURE_COLUMNS.extend([f'theta_power_{ch}', f'alpha_power_{ch}', f'beta_power_{ch}'])
FEATURE_COLUMNS.extend([
    'workload_frontal_theta_power', 'workload_posterior_alpha_power', 'workload_low_beta_power',
    'workload_theta_alpha_ratio', 'workload_engagement_index',
    'ecg_mean_RR', 'ecg_std_RR', 'ecg_mean_HR', 'ecg_std_HR',
    'resp_rate_per_min', 'resp_respiration_amplitude',
    'gsr_mean_SCL', 'gsr_std_SCL', 'gsr_slope_SCL', 'gsr_SCR_count',
    'gsr_mean_SCR_amplitude', 'gsr_mean_SCR_latency', 'gsr_SCR_area'
])

class SyntheticRaw(BaseRaw):
    def __init__(self, info, n_times, gen):
        super().__init__(
            info, preload=False, first_samps=(0,), last_samps=(n_times - 1,),
            filenames=(None,), raw_extras=({'n_times': n_times, 'gen': gen},),
            orig_format='single', dtype=np.float64, verbose=False,
        )

    def _read_segment_file(self, data, idx, fi, start, stop, cals, mult):
        one = self._raw_extras[fi]['gen'](start, stop)
        _mult_cal_one(data, one, idx, cals, mult)


def state_for_row(row):
    if row['phase'] == 'training':
        return 'training'
    return row['condition']


def make_trial_table(task: str) -> pd.DataFrame:
    rows = []
    stim_index = 0
    ntrain = TRAINING_COUNTS[task]
    for tr in range(1, ntrain + 1):
        rows.append({
            'stim_index': stim_index, 'phase': 'training', 'block': 0, 'trial': tr,
            'condition': 'training', 'stim_time_sec': stim_index * WINDOW_SEC,
            'stim_sample': int(round(stim_index * WINDOW_SEC * SFREQ)),
        })
        stim_index += 1
    tpb = TRIALS_PER_BLOCK[task]
    for block_i, cond in enumerate(BLOCK_ORDER, start=1):
        for tr in range(1, tpb + 1):
            rows.append({
                'stim_index': stim_index, 'phase': 'real', 'block': block_i, 'trial': tr,
                'condition': cond, 'stim_time_sec': stim_index * WINDOW_SEC,
                'stim_sample': int(round(stim_index * WINDOW_SEC * SFREQ)),
            })
            stim_index += 1
    return pd.DataFrame(rows)


def scr_waveform(local_t: np.ndarray, state: str) -> np.ndarray:
    p = PHYS[state]
    y = np.zeros_like(local_t, dtype=float)
    rise = p['scr_rise_s']
    tau = p['scr_tau_s']
    for onset, amp in zip(p['scr_onsets_s'], p['scr_amps_uS']):
        dt = local_t - onset
        rising = (dt >= 0) & (dt < rise)
        y[rising] += amp * dt[rising] / rise
        falling = dt >= rise
        y[falling] += amp * np.exp(-(dt[falling] - rise) / tau)
    return y


def gsr_window(local_t: np.ndarray, state: str) -> np.ndarray:
    p = PHYS[state]
    tonic = p['scl_uS'] + p['scl_slope_uS_s'] * local_t
    return tonic + scr_waveform(local_t, state)


def canonical_scr_area(state: str, sfreq: float = SFREQ) -> float:
    t = np.arange(int(WINDOW_SEC * sfreq)) / sfreq
    return float(np.trapz(scr_waveform(t, state), dx=1.0 / sfreq))


def raw_gsr_stats(state: str, sfreq: float = SFREQ) -> tuple[float, float, float]:
    t = np.arange(int(WINDOW_SEC * sfreq)) / sfreq
    y = gsr_window(t, state)
    slope = float(np.polyfit(t, y, 1)[0])
    return float(np.mean(y)), float(np.std(y, ddof=0)), slope

BASELINE_POWER = eeg_power_profile('baseline')
BASELINE_PHYS = PHYS['baseline']
BASELINE_RAW_GSR_MEAN, BASELINE_RAW_GSR_STD, BASELINE_RAW_GSR_SLOPE = raw_gsr_stats('baseline')


def eeg_feature_values(state: str) -> tuple[dict[str, float], dict[str, float]]:
    """Return expected baseline-corrected EEG features and raw powers."""
    powers = eeg_power_profile(state)
    feats = {}
    raw = {}
    for ch in EEG_CHS:
        for band in ['theta', 'alpha', 'beta']:
            p = powers[ch][band]
            b = BASELINE_POWER[ch][band]
            raw[f'true_{band}_power_{ch}_uV2'] = p
            feats[f'{band}_power_{ch}'] = 10.0 * math.log10(p / b)
    frontal_theta = np.mean([powers[ch]['theta'] for ch in FRONTAL_REF])
    base_frontal_theta = np.mean([BASELINE_POWER[ch]['theta'] for ch in FRONTAL_REF])
    posterior_alpha = np.mean([powers[ch]['alpha'] for ch in POSTERIOR_REF])
    base_posterior_alpha = np.mean([BASELINE_POWER[ch]['alpha'] for ch in POSTERIOR_REF])
    low_beta = np.mean([powers[ch]['beta'] for ch in EEG_CHS])
    base_low_beta = np.mean([BASELINE_POWER[ch]['beta'] for ch in EEG_CHS])
    global_theta = np.mean([powers[ch]['theta'] for ch in EEG_CHS])
    global_alpha = np.mean([powers[ch]['alpha'] for ch in EEG_CHS])
    global_beta = np.mean([powers[ch]['beta'] for ch in EEG_CHS])
    base_global_theta = np.mean([BASELINE_POWER[ch]['theta'] for ch in EEG_CHS])
    base_global_alpha = np.mean([BASELINE_POWER[ch]['alpha'] for ch in EEG_CHS])
    base_global_beta = np.mean([BASELINE_POWER[ch]['beta'] for ch in EEG_CHS])
    feats['workload_frontal_theta_power'] = 10.0 * math.log10(frontal_theta / base_frontal_theta)
    feats['workload_posterior_alpha_power'] = 10.0 * math.log10(posterior_alpha / base_posterior_alpha)
    feats['workload_low_beta_power'] = 10.0 * math.log10(low_beta / base_low_beta)
    feats['workload_theta_alpha_ratio'] = (frontal_theta / posterior_alpha) - (base_frontal_theta / base_posterior_alpha)
    feats['workload_engagement_index'] = (global_beta / (global_alpha + global_theta)) - (base_global_beta / (base_global_alpha + base_global_theta))
    raw.update({
        'true_eeg_frontal_theta_power_uV2': frontal_theta,
        'true_eeg_posterior_alpha_power_uV2': posterior_alpha,
        'true_eeg_global_low_beta_power_uV2': low_beta,
        'true_eeg_global_theta_power_uV2': global_theta,
        'true_eeg_global_alpha_power_uV2': global_alpha,
        'true_eeg_global_beta_power_uV2': global_beta,
    })
    return feats, raw


def physiology_feature_values_user_proxy(state: str) -> dict[str, float]:
    p = PHYS[state]
    out = {
        'ecg_mean_RR': p['rr_s'] - BASELINE_PHYS['rr_s'],
        'ecg_std_RR': 0.0,
        'ecg_mean_HR': p['hr_bpm'] - BASELINE_PHYS['hr_bpm'],
        'ecg_std_HR': 0.0,
        'resp_rate_per_min': p['resp_rate_bpm'] - BASELINE_PHYS['resp_rate_bpm'],
        'resp_respiration_amplitude': p['resp_amp_L'] - BASELINE_PHYS['resp_amp_L'],
    }
    raw_mean, raw_std, raw_slope = raw_gsr_stats(state)
    peaks = [on + p['scr_rise_s'] for on in p['scr_onsets_s']]
    iri = float(np.mean(np.diff(peaks))) if len(peaks) >= 2 else np.nan
    out.update({
        'gsr_mean_SCL': raw_mean - BASELINE_RAW_GSR_MEAN,
        'gsr_std_SCL': raw_std - BASELINE_RAW_GSR_STD,
        'gsr_slope_SCL': raw_slope - BASELINE_RAW_GSR_SLOPE,
        'gsr_SCR_count': float(len(p['scr_amps_uS'])),
        'gsr_mean_SCR_amplitude': float(np.mean(p['scr_amps_uS'])) if p['scr_amps_uS'] else np.nan,
        # User proxy convention disclosed: mean spacing between detected peaks, not canonical latency.
        'gsr_mean_SCR_latency': iri,
        # User proxy convention disclosed: aggregate peak magnitudes, not time-integral AUC.
        'gsr_SCR_area': float(np.sum(p['scr_amps_uS'])),
    })
    return out


def physiology_feature_values_canonical(state: str) -> dict[str, float]:
    p = PHYS[state]
    peaks = [on + p['scr_rise_s'] for on in p['scr_onsets_s']]
    lat = float(np.mean(peaks)) if peaks else np.nan
    return {
        'ecg_mean_RR': p['rr_s'] - BASELINE_PHYS['rr_s'],
        'ecg_std_RR': 0.0,
        'ecg_mean_HR': p['hr_bpm'] - BASELINE_PHYS['hr_bpm'],
        'ecg_std_HR': 0.0,
        'resp_rate_per_min': p['resp_rate_bpm'] - BASELINE_PHYS['resp_rate_bpm'],
        'resp_respiration_amplitude': p['resp_amp_L'] - BASELINE_PHYS['resp_amp_L'],
        'gsr_mean_SCL': p['scl_uS'] + p['scl_slope_uS_s'] * (WINDOW_SEC / 2.0) - BASELINE_PHYS['scl_uS'],
        'gsr_std_SCL': p['scl_slope_uS_s'] * (WINDOW_SEC / math.sqrt(12.0)),
        'gsr_slope_SCL': p['scl_slope_uS_s'] - BASELINE_PHYS['scl_slope_uS_s'],
        'gsr_SCR_count': float(len(p['scr_amps_uS'])),
        'gsr_mean_SCR_amplitude': float(np.mean(p['scr_amps_uS'])) if p['scr_amps_uS'] else np.nan,
        'gsr_mean_SCR_latency': lat,
        'gsr_SCR_area': canonical_scr_area(state),
    }


def ground_truth_values(state: str) -> dict[str, object]:
    p = PHYS[state]
    peaks = [on + p['scr_rise_s'] for on in p['scr_onsets_s']]
    gsr_mean, gsr_std, gsr_slope = raw_gsr_stats(state)
    out = {
        'true_hr_bpm': p['hr_bpm'],
        'true_rr_s': p['rr_s'],
        'true_resp_rate_per_min': p['resp_rate_bpm'],
        'true_resp_tidal_amplitude_L': p['resp_amp_L'],
        'true_eda_tonic_scl_uS_start': p['scl_uS'],
        'true_eda_tonic_scl_uS_mean': p['scl_uS'] + p['scl_slope_uS_s'] * (WINDOW_SEC / 2.0),
        'true_eda_tonic_slope_uS_per_s': p['scl_slope_uS_s'],
        'true_eda_raw_mean_uS': gsr_mean,
        'true_eda_raw_std_uS': gsr_std,
        'true_eda_raw_slope_uS_per_s': gsr_slope,
        'true_scr_count_canonical': len(p['scr_amps_uS']),
        'true_scr_threshold_uS': 0.05,
        'true_scr_min_rise_s': p['scr_rise_s'],
        'true_scr_onsets_s_json': json.dumps(p['scr_onsets_s']),
        'true_scr_peak_latencies_s_json': json.dumps(peaks),
        'true_scr_amplitudes_uS_json': json.dumps(p['scr_amps_uS']),
        'true_scr_mean_amplitude_uS': float(np.mean(p['scr_amps_uS'])) if p['scr_amps_uS'] else np.nan,
        'true_scr_mean_latency_s': float(np.mean(peaks)) if peaks else np.nan,
        'true_scr_mean_inter_response_interval_s': float(np.mean(np.diff(peaks))) if len(peaks) >= 2 else np.nan,
        'true_scr_area_uS_s': canonical_scr_area(state),
    }
    _, eeg_raw = eeg_feature_values(state)
    out.update(eeg_raw)
    return out


def make_rpeaks_for_trials(trials: pd.DataFrame) -> list[int]:
    rpeaks = []
    for _, row in trials.iterrows():
        state = state_for_row(row)
        rr_samples = int(round(PHYS[state]['rr_s'] * SFREQ))
        offset = rr_samples // 2
        start = int(row['stim_sample'])
        end = start + int(WINDOW_SEC * SFREQ)
        samples = list(range(start + offset, end, rr_samples))
        rpeaks.extend(samples)
    return sorted(set(int(x) for x in rpeaks))


def make_rpeaks_baseline() -> list[int]:
    rr_samples = int(round(PHYS['baseline']['rr_s'] * SFREQ))
    start = rr_samples // 2
    end = int(BASELINE_SEC * SFREQ)
    return list(range(start, end, rr_samples))


def make_info():
    info = mne.create_info(ALL_CHS, SFREQ, CH_TYPES)
    info['line_freq'] = 50
    return info


def make_task_generator(trials: pd.DataFrame, rpeaks: list[int]):
    n_ch = len(ALL_CHS)
    stim_samples = trials['stim_sample'].to_numpy(dtype=int)
    states = np.array([state_for_row(r) for _, r in trials.iterrows()], dtype=object)
    rpeaks_np = np.array(rpeaks, dtype=int)
    sigma = 0.015  # seconds
    qrs_half = int(round(0.08 * SFREQ))

    # Cache per-state EEG peak amplitudes in volts.
    eeg_amp = {}
    for state in ['training', 'easy', 'hard']:
        profile = eeg_power_profile(state)
        eeg_amp[state] = {band: np.array([math.sqrt(2.0 * profile[ch][band]) * 1e-6 for ch in EEG_CHS]) for band in EEG_FREQS}

    def gen(start: int, stop: int) -> np.ndarray:
        samples = np.arange(start, stop, dtype=int)
        n = len(samples)
        out = np.zeros((n_ch, n), dtype=np.float64)
        # Segment by overlapping 8-s windows.
        first_i = max(0, int(start // int(WINDOW_SEC * SFREQ)) - 1)
        last_i = min(len(stim_samples) - 1, int(stop // int(WINDOW_SEC * SFREQ)) + 1)
        for i in range(first_i, last_i + 1):
            ws = stim_samples[i]
            we = ws + int(WINDOW_SEC * SFREQ)
            ov0 = max(start, ws)
            ov1 = min(stop, we)
            if ov0 >= ov1:
                continue
            sl = slice(ov0 - start, ov1 - start)
            local_t = (np.arange(ov0, ov1, dtype=float) - ws) / SFREQ
            state = states[i]
            # EEG: clean integer-cycle sinusoids with known absolute powers.
            for band, freq in EEG_FREQS.items():
                wave = np.sin(2.0 * np.pi * freq * local_t)
                out[:len(EEG_CHS), sl] += eeg_amp[state][band][:, None] * wave[None, :]
            # Respiration: calibrated liters-equivalent sinusoid, amplitude = peak-to-trough tidal amplitude.
            resp_amp = PHYS[state]['resp_amp_L'] / 2.0
            resp_freq = PHYS[state]['resp_rate_bpm'] / 60.0
            out[-1, sl] = resp_amp * np.sin(2.0 * np.pi * resp_freq * local_t)
            # EDA/GSR: values in microsiemens.
            out[-2, sl] = gsr_window(local_t, state)
        # ECG: Gaussian R peaks in volts.
        lo = np.searchsorted(rpeaks_np, start - qrs_half)
        hi = np.searchsorted(rpeaks_np, stop + qrs_half)
        t_abs = samples / SFREQ
        for rp in rpeaks_np[lo:hi]:
            dt = t_abs - (rp / SFREQ)
            out[-3, :] += 1.0e-3 * np.exp(-0.5 * (dt / sigma) ** 2)
        return out
    return gen


def make_baseline_generator(rpeaks: list[int]):
    n_ch = len(ALL_CHS)
    rpeaks_np = np.array(rpeaks, dtype=int)
    sigma = 0.015
    qrs_half = int(round(0.08 * SFREQ))
    profile = eeg_power_profile('baseline')
    eeg_amp = {band: np.array([math.sqrt(2.0 * profile[ch][band]) * 1e-6 for ch in EEG_CHS]) for band in EEG_FREQS}

    def gen(start: int, stop: int) -> np.ndarray:
        samples = np.arange(start, stop, dtype=int)
        t = samples / SFREQ
        n = len(samples)
        out = np.zeros((n_ch, n), dtype=np.float64)
        for band, freq in EEG_FREQS.items():
            wave = np.sin(2.0 * np.pi * freq * t)
            out[:len(EEG_CHS), :] += eeg_amp[band][:, None] * wave[None, :]
        out[-1, :] = (PHYS['baseline']['resp_amp_L'] / 2.0) * np.sin(2 * np.pi * PHYS['baseline']['resp_rate_bpm'] / 60.0 * t)
        out[-2, :] = gsr_window(np.mod(t, WINDOW_SEC), 'baseline')
        lo = np.searchsorted(rpeaks_np, start - qrs_half)
        hi = np.searchsorted(rpeaks_np, stop + qrs_half)
        for rp in rpeaks_np[lo:hi]:
            dt = t - (rp / SFREQ)
            out[-3, :] += 1.0e-3 * np.exp(-0.5 * (dt / sigma) ** 2)
        return out
    return gen


def write_channels_tsv(path: Path):
    rows = []
    for ch in EEG_CHS:
        rows.append({'name': ch, 'type': 'EEG', 'units': 'V', 'status': 'good', 'status_description': ''})
    rows.extend([
        {'name': 'ecg', 'type': 'ECG', 'units': 'V', 'status': 'good', 'status_description': ''},
        {'name': 'gsr', 'type': 'GSR', 'units': 'uS', 'status': 'good', 'status_description': ''},
        {'name': 'resp', 'type': 'RESP', 'units': 'L_equivalent', 'status': 'good', 'status_description': ''},
    ])
    pd.DataFrame(rows).to_csv(path, sep='\t', index=False)


def write_sidecars(base_no_ext: Path, task: str, trials: pd.DataFrame | None):
    eeg_json = {
        'TaskName': task,
        'SamplingFrequency': SFREQ,
        'PowerLineFrequency': 50,
        'EEGChannelCount': len(EEG_CHS),
        'ECGChannelCount': 1,
        'GSRChannelCount': 1,
        'RespirationChannelCount': 1,
        'RecordingDuration': None,
        'EEGReference': 'n/a',
        'Manufacturer': 'simulation',
        'SoftwareFilters': 'preprocessed-style clean deterministic synthetic data; no filters applied during generation',
        'HardwareFilters': 'n/a',
        'EEGUnits': 'volts',
        'ECGUnits': 'volts',
        'GSRUnits': 'microsiemens',
        'RespirationUnits': 'liters-equivalent',
    }
    (base_no_ext.with_name(base_no_ext.name.replace('_desc-preprocessed_eeg', '_eeg')).with_suffix('.json')).write_text(json.dumps(eeg_json, indent=2), encoding='utf-8')
    channels_path = base_no_ext.with_name(base_no_ext.name.replace('_desc-preprocessed_eeg', '_channels')).with_suffix('.tsv')
    write_channels_tsv(channels_path)
    if trials is not None:
        ev = trials.copy()
        ev['onset'] = ev['stim_time_sec']
        ev['duration'] = 0.0
        ev['sample'] = ev['stim_sample']
        ev['value'] = 32
        ev['trial_type'] = 'stimulus'
        ev[['onset', 'duration', 'sample', 'value', 'trial_type', 'phase', 'block', 'trial', 'condition']].to_csv(
            base_no_ext.with_name(base_no_ext.name.replace('_desc-preprocessed_eeg', '_events')).with_suffix('.tsv'),
            sep='\t', index=False,
        )


def build_expected_and_truth(all_trial_records: list[dict]):
    truth_rows = []
    expected_proxy_rows = []
    expected_canonical_rows = []
    baseline_rows = []
    for rec in all_trial_records:
        state = rec['state']
        eeg_feats, _ = eeg_feature_values(state)
        phys_proxy = physiology_feature_values_user_proxy(state)
        phys_canon = physiology_feature_values_canonical(state)
        truth = {k: rec[k] for k in rec if k != 'state'}
        truth.update(ground_truth_values(state))
        truth_rows.append(truth)
        ebase = {k: rec[k] for k in rec if k != 'state'}
        prow = dict(ebase); prow.update(eeg_feats); prow.update(phys_proxy); expected_proxy_rows.append(prow)
        crow = dict(ebase); crow.update(eeg_feats); crow.update(phys_canon); expected_canonical_rows.append(crow)
    pd.DataFrame(truth_rows).to_csv(ROOT / 'ground_truth_parameters.csv', index=False)
    pd.DataFrame(expected_proxy_rows).to_csv(ROOT / 'reference_expected_features_user_proxy_convention.csv', index=False)
    pd.DataFrame(expected_canonical_rows).to_csv(ROOT / 'reference_expected_features_canonical.csv', index=False)


def write_manifest():
    manifest = {
        'sampling_frequency_hz': SFREQ,
        'window_sec': WINDOW_SEC,
        'baseline_sec': BASELINE_SEC,
        'subjects': SUBJECTS,
        'session': SESSION,
        'tasks': TASKS,
        'training_counts': TRAINING_COUNTS,
        'trials_per_block': TRIALS_PER_BLOCK,
        'block_condition_order': BLOCK_ORDER,
        'channels': {'eeg': EEG_CHS, 'ecg': 'ecg', 'gsr': 'gsr', 'resp': 'resp'},
        'workload_channel_sets': {'frontal_theta': FRONTAL_REF, 'posterior_alpha': POSTERIOR_REF, 'low_beta': EEG_CHS},
        'eeg_band_definitions_hz': {'theta': [4, 8], 'alpha': [8, 13], 'beta': [13, 30], 'low_beta': [13, 20]},
        'eeg_oscillation_frequencies_hz': EEG_FREQS,
        'physiology_parameters_by_state': PHYS,
        'eda_canonical_scr_threshold_uS': 0.05,
        'eda_scr_min_rise_s': 1.0,
        'baseline_correction': {
            'eeg_band_and_workload_powers': '10*log10(task_power / baseline_power), dB',
            'ratio_and_engagement_features': 'task_index - baseline_index, linear units',
            'ecg_resp_eda_unit_features': 'task_value - baseline_value, preserving physical units',
        },
        'feature_columns': FEATURE_COLUMNS,
    }
    (ROOT / 'simulation_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


def write_validation_script():
    script = r'''#!/usr/bin/env python3
"""Compare extracted features against the synthetic reference values.

Usage:
  python compare_extracted_to_reference.py --my-csv my_features.csv \
      --expected-csv reference_expected_features_user_proxy_convention.csv \
      --out-dir validation_out

The default reference CSV is apples-to-apples with the disclosed proxy/convention columns.
Use reference_expected_features_canonical.csv to compare against canonical EDA definitions.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

KEY_COLS = ['subject', 'session', 'task', 'run', 'phase', 'block', 'trial', 'condition', 'stim_index']
NOT_RELIABLE_8S = {
    'ecg_std_RR', 'ecg_std_HR',
    'resp_rate_per_min',
    'gsr_slope_SCL', 'gsr_SCR_count', 'gsr_mean_SCR_latency', 'gsr_SCR_area',
}

def tolerance_for(col: str) -> tuple[float, float]:
    if col.startswith(('theta_power_', 'alpha_power_', 'beta_power_', 'workload_')):
        return 0.50, 0.10  # dB or linear ratios; intentionally permissive for PSD variants
    if col.startswith('ecg_mean_RR') or col.startswith('ecg_std_RR'):
        return 0.025, 0.05
    if col.startswith('ecg_mean_HR') or col.startswith('ecg_std_HR'):
        return 1.0, 0.05
    if col.startswith('resp_'):
        return 1.0, 0.10
    if col.startswith('gsr_'):
        return 0.05, 0.15
    return 1e-6, 1e-6

def finite_diff(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.any():
        return np.nan, np.nan, 0
    diff = a[mask] - b[mask]
    return float(np.nanmax(np.abs(diff))), float(np.nanmean(np.abs(diff))), int(mask.sum())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--my-csv', required=True)
    ap.add_argument('--expected-csv', required=True)
    ap.add_argument('--out-dir', default='validation_report')
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    my = pd.read_csv(args.my_csv)
    exp = pd.read_csv(args.expected_csv)
    missing_keys = [c for c in KEY_COLS if c not in my.columns or c not in exp.columns]
    if missing_keys:
        raise SystemExit(f'Missing key columns: {missing_keys}. Add/rename identifiers so rows can be aligned.')
    merged = exp.merge(my, on=KEY_COLS, suffixes=('_expected', '_my'), how='inner')
    if len(merged) == 0:
        raise SystemExit('No rows matched on key columns. Check subject/task/trial identifiers.')
    feature_cols = [c for c in exp.columns if c not in KEY_COLS and c in my.columns]
    rows = []
    for col in feature_cols:
        e = pd.to_numeric(merged[f'{col}_expected'], errors='coerce').to_numpy(float)
        m = pd.to_numeric(merged[f'{col}_my'], errors='coerce').to_numpy(float)
        max_abs, mean_abs, n = finite_diff(m, e)
        atol, rtol = tolerance_for(col)
        if col in NOT_RELIABLE_8S:
            label = 'not reliable at 8 s'
        elif n == 0:
            label = 'deviates from standard (no finite comparable values)'
        else:
            ok = np.allclose(m[np.isfinite(m) & np.isfinite(e)], e[np.isfinite(m) & np.isfinite(e)], atol=atol, rtol=rtol)
            label = 'matches standard' if ok else f'deviates from standard (max abs diff {max_abs:.6g})'
        rows.append({'feature': col, 'label': label, 'max_abs_diff': max_abs, 'mean_abs_diff': mean_abs, 'n_compared': n, 'atol': atol, 'rtol': rtol})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / 'validation_feature_comparison.csv', index=False)
    counts = res['label'].str.extract(r'^(matches standard|not reliable at 8 s|deviates from standard)')[0].value_counts(dropna=False)
    md = ['# Synthetic biosignal validation report', '', f'Matched rows: {len(merged)}', '', '## Summary', '']
    for k, v in counts.items():
        md.append(f'- {k}: {v}')
    md += ['', '## Feature-level results', '', res.to_markdown(index=False)]
    (out_dir / 'validation_report.md').write_text('\n'.join(md), encoding='utf-8')
    print(f'Wrote {out_dir / "validation_report.md"}')

if __name__ == '__main__':
    main()
'''
    p = ROOT / 'compare_extracted_to_reference.py'
    p.write_text(script, encoding='utf-8')
    os.chmod(p, 0o755)


def write_audit_report():
    md = r'''# Biosignal feature-method audit for 8-second cognitive-load windows

This report audits the physiological construct implied by each output column name, using standard/reference methods rather than any custom extraction code. The synthetic data in this package are deliberately clean and deterministic, so disagreement should be interpretable as a method choice or implementation difference rather than artifact/noise.

## Core assumptions used for the reference values

- EEG is stored in volts in the FIF files; EDA/GSR is stored numerically in microsiemens; respiration is liters-equivalent belt amplitude; ECG is volts.
- EEG powers use absolute band power in µV² and are reported as `10*log10(task_power / resting_baseline_power)` in dB.
- Ratio/index features are reported as `task_index - baseline_index` in linear units.
- Unit-bearing ECG, respiration, and EDA features are reported as `task_value - baseline_value`, preserving the feature units.
- The apples-to-apples reference CSV for your disclosed proxy conventions is `reference_expected_features_user_proxy_convention.csv`; canonical EDA values are in `reference_expected_features_canonical.csv`.

## Feature audit table

| Feature | Accepted construct + standard definition | Direction with higher cognitive load | Reference implementation and key parameters | 8 s reliability | Verdict |
|---|---|---:|---|---|---|
| `theta_power_<ch>` | Absolute theta-band EEG power, conventionally 4–8 Hz, integrated from PSD and here expressed as dB vs rest. Frontal theta is one of the most reproducible workload-sensitive EEG features. | ↑ especially frontal/frontocentral | MNE `psd_array_welch` or multitaper; use volts→µV², 4–8 Hz integration, fixed epoch length, same reference, same baseline correction. | Sound for clean stationary 8 s windows; frequency resolution is adequate, but variance depends on Welch segment settings. | **SOUND-WITH-CAVEATS** — valid, but PSD settings/baseline convention must be fixed. |
| `alpha_power_<ch>` | Absolute alpha-band power, commonly 8–12 or 8–13 Hz. Posterior alpha suppression is often interpreted as greater cortical engagement/attention. | ↓ posterior; direction outside posterior sites less stable | MNE/YASA Welch bandpower; declare 8–12 vs 8–13 Hz; dB vs baseline acceptable. | Sound for 8 s if clean; alpha peak/band-edge choices can matter. | **SOUND-WITH-CAVEATS** — valid, but posterior interpretation is region-specific. |
| `beta_power_<ch>` | Absolute beta-band power, commonly 13–30 Hz; cognitive-load association is less specific than theta/alpha and can be contaminated by muscle even after preprocessing. | often ↑, but less consistent | MNE/YASA Welch bandpower; define beta 13–30 Hz and avoid EMG-contaminated high beta. | 8 s is usable for clean beta power, but physiological specificity is weaker. | **SOUND-WITH-CAVEATS** — meaningful but not uniquely workload-specific. |
| `workload_frontal_theta_power` | Regional frontal/frontocentral theta power, dB vs rest. Best treated as mean/median bandpower over a predeclared frontal cluster. | ↑ | MNE Welch/multitaper, frontal cluster such as Fz/FCz/F3/F4/FC1/FC2; 4–8 Hz. | Sound at 8 s when SNR is high; better if averaged over blocks/trials. | **SOUND** — strong workload marker. |
| `workload_posterior_alpha_power` | Regional posterior alpha power, dB vs rest. Usually interpreted as alpha suppression under attentional/cognitive demand. | ↓ | MNE/YASA Welch over P/PO/O cluster; 8–12 or 8–13 Hz; dB baseline. | Sound with caveats; posterior alpha is state/arousal/eye-opening sensitive. | **SOUND-WITH-CAVEATS** — valid but sensitive to vigilance and visual factors. |
| `workload_low_beta_power` | Low-beta power, typically 13–20 Hz, sometimes used in engagement/workload indices. | weak ↑ / task dependent | MNE Welch; explicitly define low beta 13–20 Hz, not full beta. | Usable at 8 s in clean data. | **SOUND-WITH-CAVEATS** — valid spectral quantity, weaker construct specificity. |
| `workload_theta_alpha_ratio` | A theta/alpha workload ratio. Common variants include frontal theta/posterior alpha, theta/alpha, or alpha/theta; sign convention must be declared. | θ/α ↑ if theta rises and alpha falls | Compute bandpowers first, then ratio; baseline subtract ratio or use log ratio consistently. | Ratio is 8 s usable only if both bands are stable; can amplify denominator noise. | **SOUND-WITH-CAVEATS** — defensible but sign and channel-set conventions are critical. |
| `workload_engagement_index` | Pope engagement index, typically β/(α+θ), sometimes with site-specific or global powers. | often ↑ with engagement; can fall with fatigue | Compute β/(α+θ) from comparable PSD units; baseline subtract. | 8 s usable as a proxy but not a pure workload metric. | **SOUND-WITH-CAVEATS** — accepted index, but not uniquely cognitive load. |
| `ecg_mean_RR` | Mean inter-beat interval from consecutive normal R peaks, seconds. | ↓ when HR increases | Use source R peaks or NeuroKit2 `ecg_peaks`; compute NN/RR intervals in seconds inside window. | With ~8–12 beats, mean RR is coarse but interpretable. | **SOUND-WITH-CAVEATS** — valid but low beat count. |
| `ecg_std_RR` | SDNN-like variability of RR intervals. This is HRV, not just rate. | often ↓ under load/stress, but task-dependent | HRV Task Force time-domain SDNN; artifact-correct normal-to-normal intervals. | Not reliable at 8 s; SDNN generally needs ≥30 s and standard short-term HRV uses ~5 min. | **QUESTIONABLE** — 8 s HRV variability is not reliable. |
| `ecg_mean_HR` | Mean heart rate in bpm derived from RR intervals or instantaneous HR. | ↑ | R peaks → RR → HR = 60/RR, average with a declared convention. | 8 s is coarse but often usable as rate, not HRV. | **SOUND-WITH-CAVEATS** — valid short-window rate proxy. |
| `ecg_std_HR` | Variability of instantaneous HR values, a transformed HRV proxy. | often ↓ or unstable | Prefer RR-domain HRV measures; if used, declare instantaneous-HR interpolation method. | Not reliable at 8 s; mathematically sensitive to few beats and transformation. | **QUESTIONABLE** — too few beats for stable variability. |
| `resp_rate_per_min` | Breathing rate in breaths/min from respiratory peaks/troughs or phase. | usually ↑ with load, but not universal | NeuroKit2 `rsp_process`; use cleaned respiration, peak/trough detection, interpolate `RSP_Rate`. | Weak at 8 s because 8–20 bpm gives only ~1–3 breaths. Better ≥30–60 s or aggregate trials. | **QUESTIONABLE** — window is too short for robust breath counting. |
| `resp_respiration_amplitude` | Breath amplitude/depth, usually peak-to-trough amplitude per cycle, then averaged. | often ↓ or variable; in some tasks ↑ with effort | NeuroKit2 `RSP_Amplitude` or explicit trough-to-peak pairing; avoid pairing peaks/troughs by index without temporal adjacency. | Caveated at 8 s; only 1–3 cycles. | **SOUND-WITH-CAVEATS** — valid if adjacent cycles are paired correctly. |
| `gsr_mean_SCL` | Tonic skin conductance level in µS; canonical SCL is tonic/slow component, not phasic SCR-contaminated mean. Your raw-window mean is an acceptable fast proxy if described as raw SC mean. | ↑ with arousal/load, slow drift common | NeuroKit2 `eda_process` tonic component, cvxEDA/CDA, or raw mean as proxy; report µS and baseline correction. | 8 s raw mean is usable for event windows but conflates tonic and phasic activity. | **SOUND-WITH-CAVEATS** — proxy acceptable, but it is raw SC mean, not pure SCL. |
| `gsr_std_SCL` | Variability of skin conductance level; not a canonical tonic SCL metric and often reflects phasic SCRs/noise. | ↑ if more SCRs; not tonic-specific | Prefer tonic/phasic decomposition; use raw SD only as phasic variability proxy. | 8 s SD is dominated by SCR timing. | **QUESTIONABLE** — construct label implies tonic SCL, but statistic captures phasic variability. |
| `gsr_slope_SCL` | Slope of tonic SCL over time, µS/s. | often ↑ during rising arousal; slow drift confound | Fit slope to tonic component, not raw phasic trace; robust regression preferable. | 8 s slope is fragile and strongly biased by SCRs. | **QUESTIONABLE** — too short and phasic-contaminated unless decomposed. |
| `gsr_SCR_count` | Number of skin conductance responses above an amplitude threshold, typically 0.01–0.05 µS, with latency/rise-time criteria. | ↑ | Canonical: phasic decomposition or trough-to-peak detection, threshold ≥0.01–0.05 µS, min rise/latency criteria. | 8 s event-related count can work if response window is appropriate; otherwise sparse and latency-sensitive. | **SOUND-WITH-CAVEATS** — your simplified peak proxy is acceptable only as SCR-like peak count. |
| `gsr_mean_SCR_amplitude` | Mean SCR amplitude, canonical trough/onset-to-peak phasic rise in µS above threshold. | ↑ | NeuroKit2 `eda_peaks`/`SCR_Amplitude` or Benedek & Kaernbach CDA; threshold declared. | Usable for event-related SCRs, but overlapping responses need decomposition. | **SOUND-WITH-CAVEATS** — your peak-magnitude proxy can diverge when tonic level or overlap changes. |
| `gsr_mean_SCR_latency` | Canonical SCR latency is stimulus onset to SCR onset/peak, commonly a 1–4 s response window. Your disclosed variable is mean inter-response interval, so the name is misleading. | latency may ↓/variable; IRI may ↓ with more SCRs | Canonical latency: event onset to SCR onset/peak; proxy IRI: difference between successive detected peak times. | 8 s can estimate event latency for one response; IRI is unstable when count <2. | **QUESTIONABLE** — construct/name mismatch. |
| `gsr_SCR_area` | Canonical SCR area/AUC is time integral of phasic activity, µS·s. | ↑ | Benedek & Kaernbach CDA phasic-driver integral or integrate phasic SCR waveform over response window. | 8 s event AUC can be valid if response is contained; overlap/decomposition matters. | **SOUND-WITH-CAVEATS** — your summed-peak proxy is not AUC and misses duration. |

## Key methodological pitfalls

1. **EEG bandpower:** always state absolute vs relative power, µV² conversion, band edges, PSD estimator, and baseline transform. A dB baseline ratio is accepted and often preferable to raw differences, but it changes interpretation from absolute power to relative change.
2. **Ratios:** theta/alpha and alpha/theta have opposite directions. A ratio should be computed from comparable regional powers and only then baseline-subtracted or log-transformed.
3. **Engagement index:** β/(α+θ) is an accepted biocybernetic index, but beta can reflect motor activity/muscle and the index can also track vigilance/fatigue.
4. **ECG HRV:** mean HR/mean RR can be used in 8 s as coarse rate features. Standard-deviation features are HRV-like and should not be interpreted as reliable autonomic variability in single 8 s windows.
5. **Respiration:** 8 s contains too few breaths at normal rates. Use trial aggregation, block windows, or model-based rate estimation if respiration is important.
6. **EDA:** canonical SCR amplitude is trough/onset-to-peak phasic rise above threshold; raw peak height and summed peaks are convenient proxies but will diverge when tonic level, overlap, or response duration changes.

## Synthetic ground truth

The package injects these fixed physiological states:

| State | HR bpm | RR s | Resp rate bpm | Resp tidal amplitude L-eq | tonic SCL start µS | SCL slope µS/s | SCR onsets s | SCR amplitudes µS | SCR peak latency s |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| baseline | 60 | 1.000000 | 10 | 0.70 | 5.0 | 0.00 | [] | [] | [] |
| training/easy | 75 | 0.800000 | 12 | 0.80 | 6.0 | 0.00 | [2.0] | [0.10] | [3.0] |
| hard | 90 | 0.666667 | 18 | 1.10 | 9.0 | 0.04 | [1.0, 3.5, 6.0] | [0.25, 0.25, 0.25] | [2.0, 4.5, 7.0] |

EEG uses exact 6 Hz theta, 10 Hz alpha, and 18 Hz beta sinusoids. Frontal-reference theta rises from 4 µV² at rest to 6 µV² easy and 12 µV² hard. Posterior-reference alpha falls from 16 µV² at rest to 14 µV² easy and 8 µV² hard. Global low beta rises from 5 µV² at rest to 5.5 µV² easy and 8 µV² hard. Full per-channel injected powers are in `ground_truth_parameters.csv`.

## References used

- MNE-Python `psd_array_welch` documentation: Welch PSD reference implementation for EEG bandpower.
- YASA `bandpower` documentation: Welch bandpower implementation and common EEG bands.
- Pope, Bogart & Bartolome (1995): β/(α+θ) engagement index in a biocybernetic workload system.
- Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996): HRV standards; short-term HRV conventionally uses 5-min recordings.
- NeuroKit2 ECG/EDA/RSP documentation: reference biosignal processing functions.
- Benedek & Kaernbach (2010): continuous decomposition analysis and phasic EDA integration.
- Braithwaite et al. EDA guide / SPR EDA recommendations: SCR threshold convention around 0.05 µS, with 0.01–0.05 µS used in contemporary work.
- Grassmann et al. (2016): respiration changes with cognitive load.
'''
    (ROOT / 'biosignal_feature_audit_report.md').write_text(md, encoding='utf-8')


def main():
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True)
    write_manifest()
    write_validation_script()
    write_audit_report()

    all_records = []
    for subj in SUBJECTS:
        for task in TASKS:
            print(f'Creating {subj} {task}', flush=True)
            trials = make_trial_table(task)
            subj_dir = ROOT / f'sub-{subj}' / f'ses-{SESSION}' / 'eeg'
            subj_dir.mkdir(parents=True, exist_ok=True)
            prefix = f'simulation_sub-{subj}_ses-{SESSION}_task-{task}_run-{RUN}'
            # Task recording
            rpeaks = make_rpeaks_for_trials(trials)
            n_times = int(len(trials) * WINDOW_SEC * SFREQ)
            raw = SyntheticRaw(make_info(), n_times, make_task_generator(trials, rpeaks))
            raw.set_annotations(mne.Annotations(trials['stim_time_sec'].to_list(), [0.0] * len(trials), ['stimulus'] * len(trials)))
            fif_path = subj_dir / f'{prefix}_desc-preprocessed_eeg.fif'
            raw.save(fif_path, overwrite=True, fmt='single', buffer_size_sec=WINDOW_SEC, split_size='1900MB', verbose=False)
            (subj_dir / f'{prefix}_desc-rpeaks.json').write_text(json.dumps({'rpeak_samples': rpeaks}, separators=(',', ':')), encoding='utf-8')
            write_sidecars(subj_dir / f'{prefix}_desc-preprocessed_eeg', task, trials)
            # Baseline recording
            brpeaks = make_rpeaks_baseline()
            braw = SyntheticRaw(make_info(), int(BASELINE_SEC * SFREQ), make_baseline_generator(brpeaks))
            bfif_path = subj_dir / f'{prefix}_desc-baseline_eeg.fif'
            braw.save(bfif_path, overwrite=True, fmt='single', buffer_size_sec=WINDOW_SEC, split_size='1900MB', verbose=False)
            (subj_dir / f'{prefix}_desc-baseline-rpeaks.json').write_text(json.dumps({'rpeak_samples': brpeaks}, separators=(',', ':')), encoding='utf-8')
            write_channels_tsv(subj_dir / f'{prefix}_desc-baseline_channels.tsv')
            (subj_dir / f'{prefix}_desc-baseline_eeg.json').write_text(json.dumps({
                'TaskName': task, 'SamplingFrequency': SFREQ, 'RecordingDuration': BASELINE_SEC,
                'EEGChannelCount': len(EEG_CHS), 'ECGChannelCount': 1, 'GSRChannelCount': 1, 'RespirationChannelCount': 1,
                'Description': 'Deterministic resting baseline for baseline correction.'
            }, indent=2), encoding='utf-8')
            # Records for expected/truth CSVs.
            for _, row in trials.iterrows():
                state = state_for_row(row)
                all_records.append({
                    'subject': f'sub-{subj}', 'session': f'ses-{SESSION}', 'task': task, 'run': RUN,
                    'phase': row['phase'], 'block': int(row['block']), 'trial': int(row['trial']), 'condition': row['condition'],
                    'stim_index': int(row['stim_index']), 'stim_sample': int(row['stim_sample']),
                    'stim_time_sec': float(row['stim_time_sec']), 'window_start_sec': float(row['stim_time_sec']),
                    'window_end_sec': float(row['stim_time_sec'] + WINDOW_SEC), 'state': state,
                })
    build_expected_and_truth(all_records)

    # Copy generator script into package for exact regeneration.
    shutil.copy2(Path(__file__), ROOT / 'generate_simulation_package.py')

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    print('Zipping package...', flush=True)
    with zipfile.ZipFile(ZIP_PATH, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in ROOT.rglob('*'):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(ROOT.parent))
    print(f'Done. Zip: {ZIP_PATH} size={ZIP_PATH.stat().st_size/1e6:.1f} MB', flush=True)

if __name__ == '__main__':
    main()
