"""Slim multimodal preprocessing pipeline (cognitive-load study) — 2026-06-26 rewrite.

Each input is a BIDS EDF run: 64-ch EEG + 2 ECG + 2 GSR + 1 Respiration (1200 Hz).
Per file the pipeline: loads the run, assigns channel names/types, sets the 10-20
montage, drops A1/A2, keeps the best ECG and best GSR channel (neurokit2 quality),
band-passes EEG only (0.5-40 Hz; physiology stays raw for neurokit2 to clean at
extraction), crops a resting baseline, extracts the task blocks (+/-2 s pad), detects
and interpolates bad EEG channels, average-references, fits ICA, removes cardiac/ocular/
muscle ICs, and saves the cleaned task FIF + baseline FIF + corrected-R-peak JSONs.

EEG path = MNE only. Physiology path = neurokit2 only (channel QC here, cleaning at
extraction). The vertical/horizontal eye ICs are still removed from the EEG, but their
source time courses are KEPT and re-attached as physiological 'eog' channels
(EOG_vertical / EOG_horizontal) so ocular features can be extracted downstream.

This is the slim rewrite of the original ~3.3k-line copy: identical processing, with
the diagnostic plotting, ICA-property QC images, manual-confirmation prompts, and dead
scoring code removed. Config-driven (no input()); source EDFs are never modified.
"""

import os
import re
import json
import warnings

import numpy as np
import pandas as pd
from pathlib import Path

import mne
from mne.preprocessing import ICA
import neurokit2 as nk
from pyprep.find_noisy_channels import NoisyChannels

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pyprep")
mne.set_log_level('WARNING')

# ============================================================================
# CHANNEL DEFINITIONS / CONSTANTS
# ============================================================================
CHANNEL_LABELS_64 = [
    'FP1', 'FPz', 'FP2', 'AF7', 'AF3', 'AF4', 'AF8', 'F7', 'F5', 'F3',
    'F1', 'Fz', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1',
    'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'Cz',
    'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2',
    'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4',
    'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2',
    'F9', 'F10', 'A1', 'A2',
]
PHYSIO_CHANNELS = ['ECG1', 'ECG2', 'GSR1', 'GSR2', 'Respiration']
ALL_CHANNELS = CHANNEL_LABELS_64 + PHYSIO_CHANNELS          # 69 total
EAR_CHANNELS = ['A1', 'A2']                                 # no montage position
RENAME_TO_1020 = {'FP1': 'Fp1', 'FP2': 'Fp2', 'FPz': 'Fpz'}
FIR_KW = dict(method='fir', phase='zero', fir_window='hamming', fir_design='firwin')

ICA_FIT_SFREQ = 300.0                  # downsample target for ICA fitting only
ICA_MAX_ITER = 3000
ICA_N_COMPONENTS_VARIANCE = 0.99       # fit ICA on top PCA dims explaining 99% variance

# Auto-batch: never overwrite; accept channel/IC choices automatically; no plots/prompts.
# NEW output folder for the corrected-channel-selection preprocessing (never overwrites the 25062026 set).
AUTO_BATCH_OUTPUT_FOLDER_NAME = "batch_preprocessed_data_15072026"

# ---------------------------------------------------------------------------------------------------
# 2026-07-15 change: physiology is now CLEANED HERE (neurokit2) and the cleaned continuous signals are
# ADDED to the output FIF as new channels, so the preprocessed file is already analysis-ready. The RAW
# physio channels are KEPT alongside (nothing lost). The per-session GSR gain-error rescale is applied to
# the raw GSR BEFORE cleaning (same as the old extractor), so the stored clean GSR is correctly scaled;
# the same rescale is applied to the resting baseline. Event detection (R-peaks / SCR / blinks) is NOT
# done here - it stays at extraction (extract_physio_15072026 reads these clean channels).
_HERE_15 = Path(__file__).resolve().parent
TASK_DISPLAY_15 = {"color": "colors", "nback": "nback", "rotation": "rotation", "switch": "switch"}
try:
    GSR_RESCALE_15 = json.load(open(_HERE_15 / "_channel_gsr_rescale_v2.json"))
except Exception:
    GSR_RESCALE_15 = {}
CLEAN_PHYSIO_CHANNELS = ["ECG_clean", "EDA_clean", "EDA_tonic", "EDA_phasic",
                         "RSP_clean", "RSP_rate", "RSP_amplitude",
                         "EOG_vertical_clean", "EOG_horizontal_clean"]


def _gsr_gain_for(subj, sess, task):
    """Per-session GSR gain from the v2 audit (1.0 if none). Key = '<taskdisplay>_<NN><sesletter>'."""
    m = re.search(r"sub-(\d+)", str(subj))
    if m is None:
        return 1.0
    label = f"{TASK_DISPLAY_15.get(task, task)}_{int(m.group(1)):02d}{str(sess).replace('ses-', '')}"
    try:
        g = float(GSR_RESCALE_15.get(label, {}).get("gain", 1.0))
        return g if np.isfinite(g) and g > 0 else 1.0
    except Exception:
        return 1.0


def add_cleaned_physio(raw, gsr_gain=1.0):
    """Clean each physiological channel with neurokit2 (the SAME cleaning the extractor used) and ADD the
    cleaned continuous signals to `raw` as new 'misc' channels; the raw physio channels are left untouched.
    GSR is rescaled by `gsr_gain` BEFORE cleaning. Idempotent (skips if the clean channels already exist)."""
    if any(c in raw.ch_names for c in CLEAN_PHYSIO_CHANNELS):
        return raw
    fs = float(raw.info["sfreq"])

    def by_type(t):
        chs = [n for n, ty in zip(raw.ch_names, raw.get_channel_types()) if ty == t]
        return np.asarray(raw.get_data(picks=[chs[0]]).squeeze(), float) if chs else None

    def by_name(n):
        return np.asarray(raw.get_data(picks=[n]).squeeze(), float) if n in raw.ch_names else None

    names, sigs = [], []
    ecg = by_type("ecg")
    if ecg is not None:
        cleaned = nk.ecg_clean(np.nan_to_num(ecg, nan=np.nanmedian(ecg)), sampling_rate=fs)
        names.append("ECG_clean"); sigs.append(np.asarray(cleaned, float))
    eda = by_type("gsr")
    if eda is not None:
        eda = np.asarray(eda, float) * float(gsr_gain)          # rescale BEFORE cleaning (per-session gain)
        clean = np.asarray(nk.eda_clean(np.nan_to_num(eda, nan=np.nanmedian(eda)), sampling_rate=fs), float)
        ph = nk.eda_phasic(clean, sampling_rate=fs)
        names += ["EDA_clean", "EDA_tonic", "EDA_phasic"]
        sigs += [clean, ph["EDA_Tonic"].to_numpy().astype(float), ph["EDA_Phasic"].to_numpy().astype(float)]
    rsp = by_type("resp")
    if rsp is not None:
        signals, _ = nk.rsp_process(np.nan_to_num(rsp, nan=np.nanmedian(rsp)), sampling_rate=fs)
        names.append("RSP_clean"); sigs.append(signals["RSP_Clean"].to_numpy().astype(float))
        names.append("RSP_rate"); sigs.append(signals["RSP_Rate"].to_numpy().astype(float))
        amp = (signals["RSP_Amplitude"].to_numpy().astype(float) if "RSP_Amplitude" in signals
               else np.full(int(raw.n_times), np.nan))
        names.append("RSP_amplitude"); sigs.append(amp)
    veog = by_name("EOG_vertical")
    if veog is not None:
        names.append("EOG_vertical_clean"); sigs.append(np.asarray(nk.eog_clean(veog, sampling_rate=fs), float))
    heog = by_name("EOG_horizontal")
    if heog is not None:
        try:
            hc = np.asarray(nk.eog_clean(heog, sampling_rate=fs), float)
        except Exception:
            hc = np.asarray(heog, float)
        names.append("EOG_horizontal_clean"); sigs.append(hc)

    if names:
        info = mne.create_info(names, fs, ch_types="misc")
        new_raw = mne.io.RawArray(np.vstack(sigs), info, first_samp=raw.first_samp, verbose="ERROR")
        raw.add_channels([new_raw], force_update_info=True)
        print(f"   added {len(names)} cleaned physio channels (gsr_gain x{gsr_gain:.4g}): {names}")
    return raw

# Run mode (config-driven; no prompts). "batch" = all runs; "files" = FILES only.
RUN_MODE = "batch"
FILES = []                             # used only when RUN_MODE == "files"

LAST_PREPROCESS_ERROR = None
LAST_PREPROCESS_OUTPUTS = None


def _unique_path(path):
    """Return a path that does not yet exist (appends _1, _2, ... if needed)."""
    path = Path(path)
    if not path.exists():
        return path
    parent, stem, suffix = path.parent, path.stem, path.suffix
    i = 1
    while True:
        candidate = parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


# ============================================================================
# BIDS EVENTS / BASELINE
# ============================================================================
def load_events_df(events_tsv_path):
    df = pd.read_csv(events_tsv_path, sep='\t')
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _get_event_samples(events_df, sfreq):
    """Sample indices for events (prefer a 'sample' column, else onset*sfreq)."""
    cols = {c.lower(): c for c in events_df.columns}
    if 'sample' in cols:
        return events_df[cols['sample']].astype(int).tolist()
    if 'onset' not in cols:
        raise ValueError("events.tsv must contain 'sample' or 'onset'")
    return [int(round(x * sfreq)) for x in events_df[cols['onset']].astype(float)]


def get_baseline_window_samples(events_df, sfreq):
    """Resting-baseline (start, end) samples from the 'relaxation' trigger pair.

    Use the first consecutive pair ~30 s apart (25-35 s); else a fixed 30 s after the
    first trigger. Truncate at any 'stimulus' that falls inside. None if no triggers.
    """
    cols = {c.lower(): c for c in events_df.columns}
    tcol = cols.get('trial_type')
    if tcol is None:
        return None
    rel = events_df[events_df[tcol].astype(str).str.contains('relax', case=False, na=False)]
    if len(rel) == 0:
        return None
    samples = sorted(int(s) for s in _get_event_samples(rel, sfreq))
    win, tol = int(round(30.0 * sfreq)), int(round(5.0 * sfreq))
    start = end = None
    for i in range(len(samples) - 1):
        if abs((samples[i + 1] - samples[i]) - win) <= tol:
            start, end = samples[i], samples[i + 1]
            break
    if start is None:
        start, end = samples[0], samples[0] + win
    stim = events_df[events_df[tcol].astype(str).str.strip().str.lower() == 'stimulus']
    if len(stim):
        inside = [s for s in sorted(int(x) for x in _get_event_samples(stim, sfreq)) if start < s < end]
        if inside:
            end = min(inside)
    return start, end


def extract_baseline_raw(raw, events_df):
    """Crop the (already EEG-filtered) raw to the resting-baseline window, or None."""
    fs = float(raw.info['sfreq'])
    bw = get_baseline_window_samples(events_df, fs)
    if bw is None:
        print("  WARNING: no resting-baseline triggers; no baseline file saved.")
        return None
    s0, s1 = max(0, int(bw[0])), min(int(raw.n_times) - 1, int(bw[1]))
    if s1 - s0 < int(round(5.0 * fs)):
        print(f"  WARNING: baseline too short ({(s1 - s0) / fs:.1f}s); skipping.")
        return None
    print(f"  Resting baseline: {(s1 - s0) / fs:.1f}s")
    return raw.copy().crop(tmin=s0 / fs, tmax=s1 / fs)


def detect_and_correct_rpeaks(raw):
    """neurokit2 R-peak detection + Kubios artifact correction on the full ECG channel."""
    ecg_chs = _get_channels_by_type(raw, 'ecg')
    if not ecg_chs:
        return None
    fs = float(raw.info['sfreq'])
    raw_ecg = raw.get_data(picks=[ecg_chs[0]])
    sig = np.nan_to_num(np.asarray(raw_ecg.squeeze(), float), nan=float(np.nanmedian(raw_ecg)))
    try:
        cleaned = nk.ecg_clean(sig, sampling_rate=fs)
        _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, correct_artifacts=True)
        peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
    except Exception as exc:
        print(f"  WARNING: neurokit2 R-peak detection failed ({exc}).")
        return None
    peaks = np.unique(peaks[(peaks >= 0) & (peaks < int(raw.n_times))])
    print(f"  ECG R-peaks (neurokit2 + Kubios correction): {peaks.size}")
    return peaks


def save_rpeaks_json(path, peaks, fs, source):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({
            "sfreq": float(fs), "source": str(source), "n_rpeaks": int(len(peaks)),
            "rpeak_samples": [int(p) for p in peaks],
            "correction": "neurokit2 ecg_peaks(correct_artifacts=True), Kubios",
        }, f)


# ============================================================================
# TASK-BLOCK EXTRACTION
# ============================================================================
def _get_task_from_stem(stem):
    if '_task-' not in stem:
        return None
    return stem.split('_task-')[1].split('_')[0]


def _normalize_trial_type(events_df, trial_col):
    return events_df[trial_col].astype(str).str.strip().str.lower()


def _infer_subject_number(subject_label):
    if not subject_label.startswith('sub-'):
        raise ValueError(f"Unexpected subject label: {subject_label}")
    return int(subject_label.replace('sub-', ''))


def _get_task_spec(subject_num, task):
    """Expected fixation/block counts per task (color protocol changed after sub-003)."""
    if task is None:
        raise ValueError("Task missing in BIDS stem")
    if task == 'nback':
        return {'n_blocks': 8, 'fix_per_block': 40, 'total_fix': 342, 'training_fix': 22,
                'expected_block_markers': 16, 'color_version': None}
    if task == 'switch':
        return {'n_blocks': 8, 'fix_per_block': 40, 'total_fix': 344, 'training_fix': 24,
                'expected_block_markers': 16, 'color_version': None}
    if task == 'rotation':
        return {'n_blocks': 8, 'fix_per_block': 12, 'total_fix': 97, 'training_fix': 1,
                'expected_block_markers': 16, 'color_version': None}
    if task == 'color':
        if subject_num <= 3:
            return {'n_blocks': 6, 'fix_per_block': 20, 'total_fix': 128, 'training_fix': 8,
                    'expected_block_markers': 12, 'color_version': 'color_6x20'}
        return {'n_blocks': 8, 'fix_per_block': 16, 'total_fix': 136, 'training_fix': 8,
                'expected_block_markers': 16, 'color_version': 'color_8x16'}
    raise ValueError(f"Unknown task: {task}")


def _count_fixations_in_interval(trial_type_norm, samples, start, end):
    return int(np.sum((samples >= start) & (samples <= end) & (trial_type_norm == 'fixation')))


def _last_task_event_before_sample(trial_type_norm, samples, cutoff, task_set):
    idx = np.where((samples < cutoff) & (np.isin(trial_type_norm, list(task_set))))[0]
    return int(samples[idx[-1]]) if idx.size else None


def _last_task_event_in_file(trial_type_norm, samples, task_set):
    idx = np.where(np.isin(trial_type_norm, list(task_set)))[0]
    return int(samples[idx[-1]]) if idx.size else None


def build_keep_intervals(events_df, raw, subject, session, stem):
    """Return task-block (start, end) sample intervals + method, task, spec.

    Normal files: paired 'block' markers bound each block; per-block fixation counts are
    validated. sub-001/ses-a has no block markers, so blocks are reconstructed by counting
    fixations per the known protocol.
    """
    cols = {c.lower(): c for c in events_df.columns}
    if 'trial_type' not in cols:
        raise ValueError("events.tsv missing 'trial_type'")
    sfreq = raw.info['sfreq']
    trial_type_norm = _normalize_trial_type(events_df, cols['trial_type']).to_numpy()
    samples = np.asarray(_get_event_samples(events_df, sfreq), dtype=int)
    if samples.size != len(events_df):
        raise ValueError("events.tsv sample count mismatch")
    order = np.argsort(samples, kind='stable')
    samples, trial_type_norm = samples[order], trial_type_norm[order]

    task = _get_task_from_stem(stem)
    if task is None:
        raise ValueError(f"Could not infer task from stem: {stem}")
    task_event_set = {'fixation', 'stimulus', 'keypress'}

    # ---- Special case: sub-001/ses-a (reconstruct blocks from fixation counts) ----
    if subject == 'sub-001' and session == 'ses-a':
        print("  Using sub-001/ses-a fixation override")
        rules = {
            'nback':    {'training_fix': 22, 'n_blocks': 8, 'fix_per_block': 40, 'total_fix': 342},
            'rotation': {'training_fix': 1,  'n_blocks': 8, 'fix_per_block': 12, 'total_fix': 97},
            'color':    {'training_fix': 8,  'n_blocks': 6, 'fix_per_block': 20, 'total_fix': 128},
            'switch':   {'training_fix': 24, 'n_blocks': 8, 'fix_per_block': 40, 'total_fix': 344},
        }
        if task not in rules:
            raise ValueError(f"Unknown task for override: {task}")
        rule = rules[task]
        fix = samples[trial_type_norm == 'fixation']
        if len(fix) != rule['total_fix']:
            raise ValueError(f"Fixation count mismatch {stem}: exp {rule['total_fix']}, got {len(fix)}")
        real = fix[rule['training_fix']:]
        if len(real) != rule['n_blocks'] * rule['fix_per_block']:
            raise ValueError(f"Real fixation count mismatch for {stem}")
        intervals, idx = [], 0
        for b in range(rule['n_blocks']):
            blk = real[idx:idx + rule['fix_per_block']]
            start, last_fix = int(blk[0]), int(blk[-1])
            after = samples[(trial_type_norm == 'block') & (samples > last_fix)]
            if b < rule['n_blocks'] - 1:
                if after.size == 0:
                    raise ValueError("Missing block marker after current block (sub-001/ses-a)")
                end = _last_task_event_before_sample(trial_type_norm, samples, int(after[0]), task_event_set)
            else:
                end = _last_task_event_in_file(trial_type_norm, samples, task_event_set)
            if end is None or end <= start:
                raise ValueError("Invalid block interval (sub-001/ses-a)")
            if _count_fixations_in_interval(trial_type_norm, samples, start, end) != rule['fix_per_block']:
                raise ValueError("Per-block fixation mismatch (sub-001/ses-a)")
            intervals.append((start, end))
            idx += rule['fix_per_block']
        return intervals, 'special_fixation', task, {
            'n_blocks': rule['n_blocks'], 'fix_per_block': rule['fix_per_block'],
            'total_fix': rule['total_fix'], 'training_fix': rule['training_fix'],
            'color_version': 'color_6x20' if task == 'color' else None}

    # ---- Normal files: paired block markers ----
    spec = _get_task_spec(_infer_subject_number(subject), task)
    total_fix = int(np.sum(trial_type_norm == 'fixation'))
    if total_fix != spec['total_fix']:
        print(f"  WARNING: total fixation mismatch {stem} (exp {spec['total_fix']}, got {total_fix}); "
              "continuing — extraction uses paired block markers.")
    block_samples = samples[trial_type_norm == 'block']
    if block_samples.size != spec['expected_block_markers']:
        raise ValueError(f"Block marker count mismatch {stem}: exp {spec['expected_block_markers']}, "
                         f"got {block_samples.size}")
    if block_samples.size % 2 != 0:
        raise ValueError("Block marker count must be even")
    intervals = []
    for i in range(0, block_samples.size, 2):
        start, end = int(block_samples[i]), int(block_samples[i + 1])
        if end <= start:
            raise ValueError("Invalid block interval from markers")
        if _count_fixations_in_interval(trial_type_norm, samples, start, end) != spec['fix_per_block']:
            raise ValueError("Per-block fixation count mismatch")
        intervals.append((start, end))
    return intervals, 'block_to_block', task, spec


def merge_intervals(intervals):
    """Merge intervals that touch or overlap (inclusive)."""
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        cs, ce = merged[-1]
        if start <= ce + 1:
            merged[-1] = (cs, max(ce, end))
        else:
            merged.append((start, end))
    return merged


def concatenate_intervals(raw, intervals):
    if not intervals:
        raise ValueError("No intervals to concatenate")
    fs = raw.info['sfreq']
    return mne.concatenate_raws(
        [raw.copy().crop(tmin=s / fs, tmax=e / fs, include_tmax=True) for s, e in intervals])


# ============================================================================
# ECG / GSR CHANNEL SELECTION (neurokit2 quality)
# ============================================================================
def _get_channels_by_type(raw, type_name):
    return [n for n, t in zip(raw.ch_names, raw.get_channel_types()) if t == type_name]


def _trim_signal_edges(data, sfreq, trim_sec=10.0):
    """Trim trim_sec from each edge of a 1-D signal (no trim if too short)."""
    n = int(round(trim_sec * sfreq))
    data = np.asarray(data)
    if n <= 0 or data.size <= 2 * n:
        return data.copy()
    return data[n:-n].copy()


def _qc_window(sig, sfreq, max_sec=120.0):
    sig = np.asarray(sig, float).ravel()
    n = int(max_sec * float(sfreq))
    return sig[:n] if sig.size > n else sig


# === Channel selection (CHANGED 2026-07-10) =========================================================
# The ONLY change vs preprocessing_25062026 is the GSR/ECG channel-selection metric. It now uses a
# validated, METRIC-BASED quality detector (fully inlined below so this script is STANDALONE - no import
# of another script). The choice generalises to new recordings; it is NOT a hardcoded "pick GSR1/ECG1".
#   GSR : score = onset-trimmed 5 s autocorr, GATED by a physiological amplitude band. A dead ~1e-9 S
#         channel or an oscillatory no-battery channel scores -inf and is never kept; the real GSR wins.
#   ECG : score = isoelectric-baseline R-peak SNR (R height above the resting noise BETWEEN beats; not
#         contaminated by T-wave/R-wave size). Keep ECG1 unless ECG2 is decisively (>10%) cleaner.
# GSR: real skin conductance ~1-20 microsiemens (1e-6..2e-5 S), slow and smooth.
GSR_MIN_RANGE = 1e-7      # ideal-band lower edge
GSR_MAX_RANGE = 1e-3      # ideal-band upper edge (above = railing/mis-scaled)
GSR_DEAD_RANGE = 5e-9     # below this = at/near the ADC floor -> unusable regardless of smoothness
GSR_AC_THRESH = 0.20      # onset-trimmed 5 s-lag autocorr below this = not smooth (oscillatory)
GSR_TRIM_SEC = 45.0       # drop the onset (electrode settling / orienting response) before scoring
GSR_WIN_SEC = 180.0       # then score on up to 3 min
ECG_WIN_SEC = 180.0       # score ECG on the first 3 min
ECG_TIE_MARGIN = 0.10     # keep ECG1 unless ECG2 is >10% cleaner (dead-even ties -> ECG1)


def _gsr_range(sig):
    """Robust dynamic range (p95-p5) of a raw GSR channel, in Siemens."""
    x = np.asarray(sig, float); x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    p5, p95 = np.percentile(x, [5, 95])
    return float(p95 - p5)


def _gsr_ac_trim(sig, sfreq):
    """5 s-lag autocorrelation AFTER dropping the first GSR_TRIM_SEC (onset), decimated to ~20 Hz."""
    x = np.asarray(sig, float)
    a = int(GSR_TRIM_SEC * sfreq); b = min(x.size, a + int(GSR_WIN_SEC * sfreq))
    seg = x[a:b]; seg = seg[np.isfinite(seg)]
    if seg.size < int(30 * sfreq):                     # too short after trim -> use whole channel
        seg = x[np.isfinite(x)]
    step = max(1, int(sfreq // 20)); xd = seg[::step]
    lag = max(1, int(round(5.0 * sfreq / step)))
    if len(xd) <= lag + 2 or np.std(xd) == 0:
        return np.nan
    return float(np.corrcoef(xd[:-lag], xd[lag:])[0, 1])


def _nk_gsr_quality(sig, sfreq):
    """GSR channel score for selection: onset-trimmed 5 s autocorr if the amplitude range is in the
    physiological band (usable / recoverable-gain), else -inf (dead floor or oscillatory = unusable)."""
    rng = _gsr_range(sig)
    if not np.isfinite(rng) or rng < GSR_DEAD_RANGE:
        return float("-inf")                           # dead / floating (below ADC floor)
    ac = _gsr_ac_trim(sig, sfreq)
    if not (np.isfinite(ac) and ac >= GSR_AC_THRESH):
        return float("-inf")                           # oscillatory (e.g. no-battery), not smooth
    return float(ac)                                   # in-band 'ok' or out-of-band 'rescale' (both usable)


def _nk_ecg_quality(sig, sfreq):
    """ECG channel score = isoelectric-baseline R-peak SNR (R height / median resting noise BETWEEN
    beats), on the first ECG_WIN_SEC. Requires >=5 beats and a plausible median HR (40-180 bpm); -inf
    otherwise. Not contaminated by T-wave/R-wave size, so it ranks the genuinely cleaner lead.
    Polarity-invariant."""
    try:
        x = np.asarray(sig, float)[: int(ECG_WIN_SEC * float(sfreq))]
        clean = nk.ecg_clean(x, sampling_rate=float(sfreq))
        _, info = nk.ecg_peaks(clean, sampling_rate=float(sfreq), correct_artifacts=True)
        pk = np.asarray(info.get("ECG_R_Peaks", []), int)
        pk = pk[(pk >= 0) & (pk < clean.size)]
        if pk.size < 5:
            return float("-inf")
        rr = np.diff(pk) / float(sfreq); hr = 60.0 / np.median(rr)
        if not (40.0 <= hr <= 180.0):
            return float("-inf")
        iso = [np.std(clean[a + int(0.35 * (b - a)): a + int(0.60 * (b - a))])
               for a, b in zip(pk[:-1], pk[1:]) if b - a > 3]
        noise = float(np.median(iso)) if iso else np.nan
        if not np.isfinite(noise) or noise <= 0:
            return float("-inf")
        return float(np.median(np.abs(clean[pk])) / noise)
    except Exception:
        return float("-inf")


def _choose_ecg(snr1, snr2):
    """Keep ECG1 by default; choose ECG2 only if it is decisively (>ECG_TIE_MARGIN) cleaner."""
    s1 = snr1 if np.isfinite(snr1) else -np.inf
    s2 = snr2 if np.isfinite(snr2) else -np.inf
    return "ECG2" if s2 > (1.0 + ECG_TIE_MARGIN) * s1 else "ECG1"


def select_best_ecg_channel(raw):
    """Keep the cleaner ECG lead by isoelectric-baseline SNR, defaulting to ECG1 on a dead-even tie;
    drop the other. Metric-based and robust for new data."""
    chs = _get_channels_by_type(raw, 'ecg')
    if len(chs) <= 1:
        kept = chs[0] if chs else None
        print(f"  ECG kept: {kept if kept else 'none'}")
        return kept, []
    fs = raw.info['sfreq']
    snr = {c: _nk_ecg_quality(raw.get_data(picks=[c]).squeeze(), fs) for c in chs}
    kept = _choose_ecg(snr['ECG1'], snr['ECG2']) if {'ECG1', 'ECG2'} <= set(chs) \
        else max(snr, key=snr.get)
    dropped = [c for c in chs if c != kept]
    raw.drop_channels(dropped)
    print(f"  ECG kept: {kept}  (isoelectric-SNR: " +
          ", ".join(f"{c}={snr[c]:.2f}" for c in chs) + ")")
    return kept, dropped


def select_best_gsr_channel(raw):
    """Keep the usable GSR channel by amplitude-band + onset-trimmed smoothness; drop the other.
    Metric-based and robust for new data."""
    chs = _get_channels_by_type(raw, 'gsr')
    if len(chs) <= 1:
        kept = chs[0] if chs else None
        print(f"  GSR kept: {kept if kept else 'none'}")
        return kept, []
    fs = raw.info['sfreq']
    qual = {c: _nk_gsr_quality(raw.get_data(picks=[c]).squeeze(), fs) for c in chs}
    kept = max(qual, key=qual.get)
    dropped = [c for c in chs if c != kept]
    raw.drop_channels(dropped)
    print(f"  GSR kept: {kept}  (quality: " +
          ", ".join(f"{c}={qual[c]:.2f}" for c in chs) + ")")
    return kept, dropped
# ====================================================================================================


def filter_continuous_raw(raw):
    """Band-pass EEG only (0.5-40 Hz, MNE). Physiology stays raw — neurokit2 cleans it."""
    eeg = _get_channels_by_type(raw, 'eeg')
    if eeg:
        raw.filter(l_freq=0.5, h_freq=40.0, picks=eeg, **FIR_KW)
    print("  EEG band-passed 0.5-40 Hz; physiology left unfiltered (neurokit2 cleans at extraction).")


# ============================================================================
# BIDS LOADING
# ============================================================================
def _map_bids_type_to_mne(bids_type):
    t = str(bids_type).strip().upper()
    if t.startswith('EEG'):
        return 'eeg'
    if 'ECG' in t or 'EKG' in t:
        return 'ecg'
    if 'GSR' in t or 'EDA' in t:
        return 'gsr'
    if 'RESP' in t or t == 'RSP':
        return 'resp'
    if t.startswith('EOG'):
        return 'eog'
    return 'misc'


def _derive_bids_sidecars(edf_path):
    if not edf_path.name.endswith('_eeg.edf'):
        raise ValueError(f"Expected BIDS '_eeg.edf': {edf_path}")
    stem = edf_path.name[:-len('_eeg.edf')]
    return (stem, edf_path.with_name(f"{stem}_eeg.json"),
            edf_path.with_name(f"{stem}_channels.tsv"),
            edf_path.with_name(f"{stem}_events.tsv"))


def load_multimodal_raw(edf_path):
    """Load one BIDS EDF run + sidecars -> (Raw, run_meta, events_df)."""
    edf_path = Path(edf_path)
    stem, eeg_json_path, channels_tsv_path, events_tsv_path = _derive_bids_sidecars(edf_path)
    missing = [p for p in (eeg_json_path, channels_tsv_path, events_tsv_path) if not p.exists()]
    if missing:
        raise ValueError("Missing BIDS sidecar(s): " + ", ".join(str(p) for p in missing))

    raw = mne.io.read_raw_edf(str(edf_path), preload=True)
    channels_df = pd.read_csv(channels_tsv_path, sep='\t')
    events_df = load_events_df(events_tsv_path)
    print(f"  Loaded {edf_path.name}  (events rows: {len(events_df)})")

    channels_df.columns = [str(c).strip() for c in channels_df.columns]
    cols = {c.lower(): c for c in channels_df.columns}
    if 'name' not in cols or 'type' not in cols:
        raise ValueError(f"channels.tsv missing 'name'/'type': {channels_tsv_path}")
    name_col, type_col, status_col = cols['name'], cols['type'], cols.get('status')

    tsv_names = [str(x).strip() for x in channels_df[name_col].tolist()]
    if len(tsv_names) == len(raw.ch_names):
        rename_map = {o: n for o, n in zip(raw.ch_names, tsv_names) if o != n and n}
        if rename_map:
            raw.rename_channels(rename_map)
    else:
        warnings.warn(f"EDF/TSV channel count mismatch for {edf_path.name}")

    type_map = {str(r[name_col]).strip(): _map_bids_type_to_mne(r[type_col])
                for _, r in channels_df.iterrows() if str(r[name_col]).strip()}
    set_map = {ch: type_map[ch] for ch in raw.ch_names if ch in type_map}
    if set_map:
        raw.set_channel_types(set_map)

    bids_marked_bad = []
    if status_col is not None:
        for _, r in channels_df.iterrows():
            if str(r[status_col]).strip().lower() == 'bad':
                ch = str(r[name_col]).strip()
                if ch in raw.ch_names:
                    bids_marked_bad.append(ch)

    actual_upper = {x.upper() for x in raw.ch_names}
    matched = len(actual_upper & {x.upper() for x in ALL_CHANNELS})
    n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
    if matched < 55 or len(raw.ch_names) < 60 or n_eeg < 50:
        raise ValueError(f"Severe channel-layout mismatch in {edf_path.name} "
                         f"(matched={matched}, total={len(raw.ch_names)}, eeg={n_eeg})")
    return raw, {'source_run': edf_path.name, 'stem': stem,
                 'bids_marked_bad': sorted(set(bids_marked_bad))}, events_df


def set_eeg_montage(raw):
    """Rename FP->Fp and assign the standard_1020 montage (EEG channels only)."""
    rename = {o: n for o, n in RENAME_TO_1020.items() if o in raw.ch_names}
    if rename:
        raw.rename_channels(rename)
    raw.set_montage(mne.channels.make_standard_montage('standard_1020'), on_missing='ignore')


def drop_ear_channels(raw):
    to_drop = [ch for ch in EAR_CHANNELS if ch in raw.ch_names]
    if to_drop:
        raw.drop_channels(to_drop)
        print(f"  Dropped ear references: {to_drop}")


def detect_bad_eeg_channels(raw, pre_marked_bad=None):
    """Mark bad EEG channels in raw.info['bads'] via pyprep (on a 0.5-40 Hz EEG copy)."""
    eeg_names = set(raw.copy().pick('eeg').ch_names)
    _ru = {k.upper(): v for k, v in RENAME_TO_1020.items()}
    pre = [_ru.get(str(ch).strip().upper(), str(ch).strip()) for ch in (pre_marked_bad or [])]
    pre_eeg = sorted(ch for ch in pre if ch in eeg_names)

    det = raw.copy().pick('eeg')
    det.info['bads'] = list(pre_eeg)
    det.filter(l_freq=0.5, h_freq=40.0, **FIR_KW)
    nc = NoisyChannels(det)
    nc.find_bad_by_nan_flat()
    nc.find_bad_by_deviation()
    nc.find_bad_by_correlation()
    auto = (list(getattr(nc, "bad_by_nan", [])) + list(getattr(nc, "bad_by_flat", []))
            + list(getattr(nc, "bad_by_nan_flat", [])) + list(getattr(nc, "bad_by_deviation", []))
            + list(getattr(nc, "bad_by_correlation", [])))
    bad = sorted(set(auto) | set(pre_eeg))
    raw.info['bads'] = bad
    print(f"  Bad EEG channels: {bad if bad else 'none'}")
    return bad


# ============================================================================
# ICA (fit, detect cardiac/ocular/muscle ICs, keep eye ICs as EOG, apply)
# ============================================================================
def _virtual_eog_proxies(raw_ica, bad_eeg):
    """(name, signal, use_for_auto) proxies: VEOG = mean of good Fp; HEOG = left-right."""
    chs, bad, proxies = set(raw_ica.ch_names), set(bad_eeg), []
    fp_all = [c for c in ('Fp1', 'Fpz', 'Fp2') if c in chs]
    fp_good = [c for c in fp_all if c not in bad]
    if fp_all:
        use = fp_good if fp_good else fp_all
        proxies.append(('VEOG_Fp_mean', raw_ica.get_data(picks=use).mean(axis=0), len(fp_good) >= 1))
    for name, l, r in (('HEOG_Fp1_minus_Fp2', 'Fp1', 'Fp2'), ('HEOG_AF7_minus_AF8', 'AF7', 'AF8'),
                       ('HEOG_F7_minus_F8', 'F7', 'F8'), ('HEOG_F9_minus_F10', 'F9', 'F10'),
                       ('HEOG_FT7_minus_FT8', 'FT7', 'FT8')):
        if l in chs and r in chs:
            sig = raw_ica.get_data(picks=[l])[0] - raw_ica.get_data(picks=[r])[0]
            proxies.append((name, sig, (l not in bad) and (r not in bad)))
    return proxies


def _top_abs_ic(scores):
    """Index of the IC with the largest finite |score|, or None."""
    if scores is None:
        return None
    sa = np.abs(np.asarray(scores, float).ravel())
    if not np.isfinite(sa).any():
        return None
    return int(np.nanargmax(np.where(np.isfinite(sa), sa, -np.inf)))


def _capture_eog_sources(ica, raw, veog_ic, heog_ic):
    """Return (data[n,t], names) of the requested eye-IC source time courses, or None."""
    try:
        src = ica.get_sources(raw).get_data()
    except Exception as exc:
        print(f"  Warning: could not capture EOG sources: {exc}")
        return None
    dat, names = [], []
    if veog_ic is not None and veog_ic < src.shape[0]:
        dat.append(src[veog_ic]); names.append('EOG_vertical')
    if heog_ic is not None and heog_ic < src.shape[0]:
        dat.append(src[heog_ic]); names.append('EOG_horizontal')
    return (np.asarray(dat, float), names) if dat else None


def _attach_eog(raw, pending):
    """Re-attach captured eye sources as physiological 'eog' channels."""
    if pending is None:
        return []
    data, names = pending
    try:
        info = mne.create_info(names, raw.info['sfreq'], ['eog'] * len(names))
        raw.add_channels([mne.io.RawArray(data, info, verbose=False)], force_update_info=True)
        return names
    except Exception as exc:
        print(f"  Warning: could not attach EOG channels: {exc}")
        return []


def run_ica_pipeline(raw, original_bad_eeg, retained_ecg):
    """Fit ICA on a 1 Hz HP, downsampled EEG copy; remove cardiac/ocular/muscle ICs.

    The top vertical (VEOG) and horizontal (HEOG) eye ICs are captured from `raw` BEFORE
    cleaning and re-attached afterwards as EOG_vertical / EOG_horizontal 'eog' channels.
    Returns (ica, expected_rank, computed_rank, n_interpolated, ica_fit_info).
    """
    # ICA fitting copy: 1 Hz HP on EEG, downsampled for speed (final raw stays full-rate).
    raw_ica = raw.copy()
    raw_ica.filter(l_freq=1.0, h_freq=None, picks='eeg', **FIR_KW)
    if raw_ica.info["sfreq"] > ICA_FIT_SFREQ:
        raw_ica = raw_ica.resample(ICA_FIT_SFREQ, npad="auto")
    raw_ica.info['bads'] = []

    n_eeg = len(_get_channels_by_type(raw_ica, 'eeg'))
    n_interpolated = len(original_bad_eeg)
    expected_rank = max(1, min(n_eeg - 1 - n_interpolated, n_eeg))
    computed_rank = mne.compute_rank(raw_ica.copy().pick('eeg')).get('eeg', None)

    ica = ICA(n_components=float(ICA_N_COMPONENTS_VARIANCE), random_state=42,
              method='fastica', max_iter=ICA_MAX_ITER)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(raw_ica, picks='eeg')
    conv_warnings = [{"message": str(w.message)} for w in caught
                     if 'converge' in str(w.message).lower()
                     or 'ConvergenceWarning' in getattr(w.category, '__name__', '')]
    ica_converged = len(conv_warnings) == 0
    pv = np.asarray(getattr(ica, "pca_explained_variance_", []), float)
    var_expl = float(pv[:ica.n_components_].sum() / pv.sum()) if pv.size and pv.sum() > 0 else None
    print(f"  ICA fitted {ica.n_components_} comps (target {100*ICA_N_COMPONENTS_VARIANCE:.0f}% var, "
          f"expected_rank {expected_rank}); converged={ica_converged}")

    # ---- Cardiac ICs ----
    ecg_inds = []
    ecg_chs = _get_channels_by_type(raw_ica, 'ecg')
    if retained_ecg and retained_ecg in ecg_chs:
        ecg_chs = [retained_ecg]
    if ecg_chs:
        try:
            inds, _ = ica.find_bads_ecg(raw_ica, ch_name=ecg_chs[0])
            ecg_inds = sorted({int(i) for i in inds})
        except Exception as exc:
            print(f"  Warning: ECG IC detection failed — {exc}")

    # ---- Ocular ICs (VEOG/HEOG proxies); also record top VEOG/HEOG IC to keep ----
    eog_inds, veog_ic, heog_ic = [], None, None
    sf = raw_ica.info['sfreq']
    for name, sig, use_auto in _virtual_eog_proxies(raw_ica, original_bad_eeg):
        rv = raw_ica.copy()
        rv.add_channels([mne.io.RawArray(sig[np.newaxis, :],
                         mne.create_info(['__virt_eog__'], sf, ['eog']), verbose=False)],
                        force_update_info=True)
        try:
            inds, scores = ica.find_bads_eog(rv, ch_name='__virt_eog__', threshold=2.0,
                                             reject_by_annotation=False)
        except Exception as exc:
            print(f"  {name}: detection failed — {exc}")
            inds, scores = [], None
        top = _top_abs_ic(scores)
        if top is not None:
            if name.startswith('VEOG') and veog_ic is None:
                veog_ic = top
            if name.startswith('HEOG') and heog_ic is None:
                heog_ic = top
        if use_auto:
            eog_inds = sorted(set(eog_inds) | {int(i) for i in inds})

    # ---- Muscle ICs (keep top 15 by score) ----
    muscle_inds = []
    try:
        det, mscores = ica.find_bads_muscle(raw_ica)
        ms = np.asarray(mscores, float).ravel()
        allm = sorted({int(i) for i in det})
        muscle_inds = (sorted(sorted(allm, key=lambda i: ms[i], reverse=True)[:15])
                       if len(allm) > 15 else allm)
    except Exception as exc:
        print(f"  Warning: muscle IC detection failed — {exc}")

    artifact_inds = sorted(set(ecg_inds) | set(eog_inds) | set(muscle_inds))
    ica.exclude = list(artifact_inds)
    print(f"  Artifact ICs — ECG {ecg_inds}, EOG {eog_inds}, muscle {muscle_inds} "
          f"-> exclude {artifact_inds}")

    # Capture eye sources BEFORE cleaning, apply ICA, then re-attach as EOG channels.
    pending = _capture_eog_sources(ica, raw, veog_ic, heog_ic)
    ica.apply(raw, exclude=list(artifact_inds))
    eog_kept = _attach_eog(raw, pending)
    if eog_kept:
        print(f"  Kept eye components as {eog_kept} (VEOG ic={veog_ic}, HEOG ic={heog_ic})")

    ica_fit_info = {
        "ica_n_components_variance_target": float(ICA_N_COMPONENTS_VARIANCE),
        "ica_n_components_fitted": int(ica.n_components_),
        "ica_expected_rank_before_variance_fraction": int(expected_rank),
        "ica_dimensionality_reduction_used": bool(int(ica.n_components_) < int(expected_rank)),
        "ica_variance_explained_actual": var_expl,
        "ica_converged": bool(ica_converged),
        "ica_convergence_warnings": conv_warnings,
        "n_auto_artifact_ics": int(len(artifact_inds)),
        "auto_artifact_ic_fraction_of_fitted_ica":
            float(len(artifact_inds) / ica.n_components_) if ica.n_components_ else None,
        "final_excluded_ics": [int(x) for x in artifact_inds],
        "eog_kept_channels": eog_kept, "veog_ic": veog_ic, "heog_ic": heog_ic,
    }
    return ica, expected_rank, computed_rank, n_interpolated, ica_fit_info


def interpolate_bad_channels(raw, bad_channels):
    if not bad_channels:
        return
    raw.info['bads'] = list(bad_channels)
    raw.interpolate_bads(reset_bads=True)
    print(f"  Interpolated {len(bad_channels)} channel(s)")


def apply_average_reference(raw):
    raw.set_eeg_reference("average", projection=False)


# ============================================================================
# PER-FILE PIPELINE
# ============================================================================
def preprocess_file(edf_file_path, output_folder):
    """Run the full pipeline on one BIDS EDF run; save cleaned task + baseline + R-peaks."""
    global LAST_PREPROCESS_ERROR, LAST_PREPROCESS_OUTPUTS
    LAST_PREPROCESS_ERROR = LAST_PREPROCESS_OUTPUTS = None
    edf_path = Path(edf_file_path)
    print(f"\n{'='*70}\nProcessing: {edf_path.name}\n{'='*70}")
    try:
        raw, run_meta, events_df = load_multimodal_raw(edf_path)
        set_eeg_montage(raw)
        drop_ear_channels(raw)
        retained_ecg, _ = select_best_ecg_channel(raw)
        retained_gsr, _ = select_best_gsr_channel(raw)
        filter_continuous_raw(raw)
        raw_baseline = extract_baseline_raw(raw, events_df)

        try:
            subj = next(p for p in edf_path.parts if p.startswith('sub-'))
            sess = next(p for p in edf_path.parts if p.startswith('ses-'))
        except StopIteration:
            raise ValueError(f"Could not infer sub-/ses- from path: {edf_path}")

        intervals, block_method, task, task_spec = build_keep_intervals(
            events_df, raw, subj, sess, run_meta['stem'])
        pad = int(round(2.0 * raw.info['sfreq']))
        n_times = raw.n_times
        padded = [(max(0, s - pad), min(n_times - 1, e + pad)) for s, e in intervals]
        merged = merge_intervals(padded)
        if not merged:
            raise ValueError(f"No task intervals after merging for {edf_path.name}")
        raw_task = concatenate_intervals(raw, merged)

        original_bad = detect_bad_eeg_channels(raw_task, pre_marked_bad=run_meta['bids_marked_bad'])
        interpolate_bad_channels(raw_task, original_bad)
        apply_average_reference(raw_task)

        out_dir = Path(output_folder) / subj / sess / 'eeg'
        out_dir.mkdir(parents=True, exist_ok=True)

        ica, expected_rank, computed_rank, n_interp, ica_fit_info = run_ica_pipeline(
            raw_task, original_bad_eeg=original_bad, retained_ecg=retained_ecg)

        n_eeg = len(mne.pick_types(raw_task.info, eeg=True, exclude=[]))
        cv = task_spec.get('color_version')
        raw_task.info['description'] = (
            f"Preprocessed run {run_meta['source_run']}. Block extraction: {block_method}; "
            f"intervals kept: {len(merged)}. ECG retained: {retained_ecg}; GSR retained: {retained_gsr}. "
            f"Dropped A1/A2; FP->Fp. Bad EEG detected ({len(original_bad)}): {original_bad or 'none'}; "
            f"interpolated: {n_interp}. Average reference before ICA. "
            f"ICA variance_fraction {100*ICA_N_COMPONENTS_VARIANCE:.1f}% -> {int(ica.n_components_)} comps "
            f"(expected_rank {expected_rank}, computed_rank {computed_rank}); "
            f"converged={ica_fit_info['ica_converged']}; exclusions ({len(ica.exclude)}): {ica.exclude}. "
            f"EEG 0.5-40 Hz (MNE); physiology cleaned by neurokit2 IN PREPROCESSING (cleaned channels "
            f"added: {CLEAN_PHYSIO_CHANNELS}; raw physio kept; GSR rescaled before cleaning). "
            f"Eye ICs kept as EOG channels: {ica_fit_info['eog_kept_channels'] or 'none'}. "
            + (f"Color version: {cv}. " if task == 'color' and cv else "")
            + f"Layout: {n_eeg} EEG + physiology + EOG.")

        stem = run_meta['stem']
        gsr_gain_15 = _gsr_gain_for(subj, sess, task)      # per-session GSR gain-error correction
        add_cleaned_physio(raw_task, gsr_gain_15)          # add neurokit2-cleaned physio channels (raw kept)
        out_path = _unique_path(out_dir / f"{stem}_desc-preprocessed_eeg.fif")
        raw_task.save(str(out_path), fmt='single', overwrite=False)
        print(f"   saved task: {out_path.name}")

        with open(_unique_path(out_dir / f"{stem}_desc-keptintervals_samples.json"), 'w',
                  encoding='utf-8') as f:
            json.dump({'source_run': run_meta['source_run'], 'block_method': block_method,
                       'merged_intervals_samples': merged, 'pad_seconds': 2.0,
                       'sfreq': float(raw.info['sfreq']), 'ica_fit_info': ica_fit_info}, f, indent=2)

        ica_path = _unique_path(out_dir / f"{stem}_desc-preprocessed_ica.fif")
        ica.save(str(ica_path), overwrite=False)

        baseline_path = None
        if raw_baseline is not None:
            interpolate_bad_channels(raw_baseline, original_bad)
            apply_average_reference(raw_baseline)
            pending = _capture_eog_sources(ica, raw_baseline,
                                           ica_fit_info['veog_ic'], ica_fit_info['heog_ic'])
            ica.apply(raw_baseline)
            _attach_eog(raw_baseline, pending)
            add_cleaned_physio(raw_baseline, gsr_gain_15)   # same cleaning + rescale on the rest baseline
            baseline_path = _unique_path(out_dir / f"{stem}_desc-baseline_eeg.fif")
            raw_baseline.save(str(baseline_path), fmt='single', overwrite=False)
            print(f"   saved baseline: {baseline_path.name}")

        rpk = detect_and_correct_rpeaks(raw_task)
        if rpk is not None:
            save_rpeaks_json(_unique_path(out_dir / f"{stem}_desc-rpeaks.json"),
                             rpk, raw_task.info['sfreq'], "task")
        if raw_baseline is not None:
            brpk = detect_and_correct_rpeaks(raw_baseline)
            if brpk is not None:
                save_rpeaks_json(_unique_path(out_dir / f"{stem}_desc-baseline-rpeaks.json"),
                                 brpk, raw_baseline.info['sfreq'], "baseline")

        print(f"   channels ({len(raw_task.ch_names)}); samples {raw_task.n_times}")
        LAST_PREPROCESS_OUTPUTS = {
            "source_run": run_meta['source_run'], "subject": subj, "session": sess, "task": task,
            "stem": stem, "output_fif_path": str(out_path),
            "baseline_fif_path": str(baseline_path) if baseline_path else None,
            "ica_fit_info": ica_fit_info, "final_excluded_ics": [int(x) for x in ica.exclude]}
        return True
    except Exception as exc:
        LAST_PREPROCESS_ERROR = str(exc)
        print(f"  ERROR processing {edf_path.name}: {exc}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================================
# BATCH
# ============================================================================
def _summary_record(outputs=None, error=None, edf_path=None):
    """One row for the batch summary CSV."""
    if outputs:
        fit = outputs.get("ica_fit_info", {}) or {}
        return {"source_run": outputs.get("source_run"), "subject": outputs.get("subject"),
                "session": outputs.get("session"), "task": outputs.get("task"),
                "status": "success", "ica_converged": fit.get("ica_converged"),
                "ica_fitted_components": fit.get("ica_n_components_fitted"),
                "n_auto_artifact_ics": fit.get("n_auto_artifact_ics"),
                "eog_kept_channels": ",".join(fit.get("eog_kept_channels", []) or []),
                "final_excluded_ics": json.dumps(fit.get("final_excluded_ics", [])),
                "error_message": None}
    return {"source_run": Path(edf_path).name if edf_path else None, "status": "failed",
            "error_message": error}


def _save_summary(records, output_parent_folder):
    out = Path(output_parent_folder)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "batch_ica_convergence_summary.csv", index=False)


def process_all_participants(base_folder, output_parent_folder):
    """Process every sub-*/ses-*/eeg/*_eeg.edf (sub-006 skipped: one session only)."""
    sub_dirs = sorted(d.name for d in Path(base_folder).glob('sub-*') if d.is_dir())
    if not sub_dirs:
        print("No participant folders found")
        return
    print(f"Found {len(sub_dirs)} participant(s): {', '.join(sub_dirs)}")
    records, ok, fail = [], 0, 0
    for pid in sub_dirs:
        if pid == "sub-006":
            print("[sub-006] skipped (one session only)")
            continue
        for ses_dir in sorted(d for d in (Path(base_folder) / pid).glob('ses-*') if d.is_dir()):
            for f in sorted((ses_dir / 'eeg').glob('*_eeg.edf')):
                if preprocess_file(str(f), output_parent_folder):
                    ok += 1
                    records.append(_summary_record(outputs=LAST_PREPROCESS_OUTPUTS))
                else:
                    fail += 1
                    records.append(_summary_record(error=LAST_PREPROCESS_ERROR, edf_path=f))
                _save_summary(records, output_parent_folder)
    _save_summary(records, output_parent_folder)
    print(f"\nDONE — {ok} ok, {fail} failed. Summary: "
          f"{Path(output_parent_folder) / 'batch_ica_convergence_summary.csv'}")


def process_file_list(file_paths, output_parent_folder):
    """Process an explicit list of EDF files (RUN_MODE == 'files')."""
    records, ok, fail = [], 0, 0
    for fp in file_paths:
        f = Path(fp)
        if not f.is_file():
            print(f"  not found, skipping: {f}")
            continue
        if preprocess_file(str(f), output_parent_folder):
            ok += 1
            records.append(_summary_record(outputs=LAST_PREPROCESS_OUTPUTS))
        else:
            fail += 1
            records.append(_summary_record(error=LAST_PREPROCESS_ERROR, edf_path=f))
        _save_summary(records, output_parent_folder)
    print(f"\nDONE — {ok} ok, {fail} failed.")


if __name__ == "__main__":
    data_folder = r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf"
    output_folder = str(_unique_path(
        Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad") / AUTO_BATCH_OUTPUT_FOLDER_NAME))

    if not os.path.isdir(data_folder):
        print(f"Data folder not found: {data_folder}")
        raise SystemExit(1)
    os.makedirs(output_folder, exist_ok=True)
    print("=" * 72)
    print("PREPROCESSING 25062026 — EEG=MNE, physiology=neurokit2, eye ICs kept as EOG")
    print(f"Run mode: {RUN_MODE}\nData:   {data_folder}\nOutput: {output_folder}")
    print("=" * 72)

    if RUN_MODE == "batch":
        process_all_participants(data_folder, output_folder)
    elif RUN_MODE == "files":
        if not FILES:
            print("RUN_MODE='files' but FILES is empty.")
            raise SystemExit(1)
        process_file_list(FILES, output_folder)
    else:
        print(f"Unknown RUN_MODE={RUN_MODE!r}")
        raise SystemExit(1)
