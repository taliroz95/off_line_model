"""Preprocessing pipeline for multimodal physiological data (cognitive load study).

Each input file is a BIDS-formatted EDF recording from one task run. Recordings
contain 64-channel EEG alongside physiological signals: two ECG channels, two
GSR (skin conductance) channels, and one Respiration channel. The pipeline cleans
the EEG, selects the best physiological channels, extracts only the task periods,
and saves the result in MNE's .fif format alongside the ICA decomposition.

Pipeline steps applied to each file:
    1)  Load one BIDS EDF run (+ JSON/TSV sidecars) into an MNE Raw object
    2)  Assign channel names and types from the BIDS channels.tsv sidecar
    3)  Rename FP1/FP2/FPz -> Fp1/Fp2/Fpz to match MNE's standard naming
    4)  Apply the standard_1020 electrode montage (3-D positions for EEG channels)
    5)  Drop A1/A2 ear-reference channels (no scalp position; breaks average reference)
    6)  Score and select the best ECG channel and best GSR channel from each pair
    7)  Filter all channels by modality (EEG/ECG: 0.5–40 Hz; GSR: ≤5 Hz; Resp: ≤2 Hz)
    8)  Extract task-only periods by keeping cognitive task blocks with ±2 s padding
    9)  Merge block intervals that touch or overlap after padding
    10) Concatenate the kept intervals into a single continuous task-only Raw object
    11) Detect bad EEG channels using pyprep (on task-only data)
    12) Interpolate bad EEG channels via spherical spline
    13) Apply average EEG reference across all (now-clean) EEG channels
    14) Create a high-pass filtered copy of the data (1 Hz on EEG) for ICA fitting
    15) Fit ICA using the expected data rank as n_components
    16) Auto-detect artifact components (cardiac, ocular, muscle)
    17) Save diagnostic plots and prompt the researcher for manual component review
    18) Apply the reviewed ICA solution to the main task-only data
    19) Save the preprocessed data and ICA solution to disk

Detects large bad EEG time segments on a pre-low-pass task-only copy, adds them
as "bad..." annotations, excludes them from ICA fitting with
reject_by_annotation=True, and shows them as shaded regions on the final
preprocessed EEG QC plot. Samples are never deleted; the saved .fif keeps the
full task-only data plus these annotations for later analysis to skip.

Source EDF files are never modified — all processing operates on in-memory copies.
"""

import os
import io
import contextlib
import json
import numpy as np
import pandas as pd
from pathlib import Path
import mne
from mne.preprocessing import ICA, annotate_muscle_zscore
from pyprep.find_noisy_channels import NoisyChannels
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pyprep")
mne.set_log_level('WARNING')

# ============================================================================
# CHANNEL DEFINITIONS (g.tec AcquisitionTaskDescription)
# ============================================================================
CHANNEL_LABELS_64 = [
    'FP1', 'FPz', 'FP2', 'AF7', 'AF3', 'AF4', 'AF8', 'F7', 'F5', 'F3',
    'F1', 'Fz', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1',
    'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'Cz',
    'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2',
    'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4',
    'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2',
    'F9', 'F10', 'A1', 'A2'
]

PHYSIO_CHANNELS = ['ECG1', 'ECG2', 'GSR1', 'GSR2', 'Respiration']

ALL_CHANNELS = CHANNEL_LABELS_64 + PHYSIO_CHANNELS  # 69 total

# A1/A2 are auricular (ear-lobe) reference electrodes attached during recording.
# They have no position in the standard 10-20 montage, so they cannot receive
# electrode coordinates, cannot be interpolated, and would distort an average
# EEG reference. They are loaded initially for a complete channel count, then
# removed before any EEG processing begins.
EAR_CHANNELS = ['A1', 'A2']

# The g.tec amplifier labels these channels with uppercase "FP"; MNE's built-in
# montage uses lowercase "Fp". The rename is required before setting the montage
# so that electrode positions are assigned correctly.
RENAME_TO_1020 = {'FP1': 'Fp1', 'FP2': 'Fp2', 'FPz': 'Fpz'}

# Shared FIR filter settings applied consistently across all modalities.
# These are MNE's recommended defaults for zero-phase FIR filtering.
FIR_KW = dict(method='fir', phase='zero', fir_window='hamming',
              fir_design='firwin')

# ICA is fitted and inspected on a downsampled task-only copy for speed/convergence.
# The final cleaned Raw is NOT downsampled; ICA is still applied to the original
# full-sampling-rate task-only data.
ICA_FIT_SFREQ = 300.0

# FastICA convergence support:
# Increase maximum iterations without changing dimensionality, thresholds,
# or final data sampling rate. This copy tests whether non-convergence was
# due to insufficient FastICA iterations.
ICA_MAX_ITER = 3000

# ============================================================================
# BAD-SEGMENT ANNOTATION SETTINGS
# ============================================================================
# These annotations are used to exclude huge transient noisy segments from ICA
# fitting and later feature extraction. They do NOT delete samples and do NOT
# alter event timing.
BADSEG_ENABLE = True

# MNE high-frequency muscle detector. This must run on a copy created BEFORE the
# main 40 Hz EEG low-pass.
BADSEG_MUSCLE_Z_THRESHOLD = 4.0
BADSEG_MUSCLE_FILTER_FREQ = (110.0, 140.0)
BADSEG_MUSCLE_MIN_LENGTH_GOOD = 0.2

# Extra robust broadband detector for huge movement/electrode/cable bursts that
# may not be pure high-frequency EMG.
BADSEG_BROADBAND_L_FREQ = 1.0
BADSEG_BROADBAND_H_FREQ = 80.0
BADSEG_ROBUST_Z_THRESHOLD = 8.0
BADSEG_MIN_BAD_CHANNEL_FRACTION = 0.20

# Convert isolated bad samples to continuous bad segments.
BADSEG_MIN_DURATION_SEC = 0.10
BADSEG_PAD_SEC = 0.25
BADSEG_MERGE_GAP_SEC = 0.10

# Safety warning only. Do not abort automatically unless I later ask.
BADSEG_WARN_IF_BAD_FRACTION_ABOVE = 0.15


# ============================================================================
# FULLY AUTOMATED BATCH MODE
# ============================================================================
AUTO_BATCH_MODE = True

# In this copy, no interactive plots/prompts should occur.
AUTO_BATCH_SKIP_ALL_PLOTS = True
AUTO_BATCH_ACCEPT_ECG_GSR = True
AUTO_BATCH_ACCEPT_ICA_AUTO_EXCLUSIONS = True

# ICA property PNGs are skipped in auto-batch mode.
AUTO_BATCH_ICA_QC_PROPERTY_MODE = "none"

# Output folder name for automated batch outputs.
AUTO_BATCH_OUTPUT_FOLDER_NAME = "batch_preprocessed_data"

# In auto-batch mode, do not abort by default when ICA fails to converge.
# Instead, save the file but mark convergence status clearly in JSON/metadata.
# Set to True only for strict QC runs.
AUTO_BATCH_FAIL_ON_ICA_NONCONVERGENCE = False


# ============================================================================
# BLOCK EXTRACTION HELPERS (BIDS events.tsv)
# ============================================================================
def load_events_df(events_tsv_path):
    """Load events.tsv and return a DataFrame with normalized columns."""
    events_df = pd.read_csv(events_tsv_path, sep='\t')
    events_df.columns = [str(c).strip() for c in events_df.columns]
    return events_df


def _get_event_samples(events_df, sfreq):
    """Return sample indices for events using sample column if present."""
    cols_lower = {c.lower(): c for c in events_df.columns}
    if 'sample' in cols_lower:
        return events_df[cols_lower['sample']].astype(int).tolist()
    if 'onset' not in cols_lower:
        raise ValueError("events.tsv must contain either 'sample' or 'onset' column")
    onsets = events_df[cols_lower['onset']].astype(float).tolist()
    return [int(round(x * sfreq)) for x in onsets]


def _get_task_from_stem(stem):
    """Extract task name from a BIDS run stem (sub-*_ses-*_task-*_run-*_eeg)."""
    if '_task-' not in stem:
        return None
    task_part = stem.split('_task-')[1]
    return task_part.split('_')[0]


def _normalize_trial_type(events_df, trial_col):
    """Return normalized trial_type strings for matching."""
    return events_df[trial_col].astype(str).str.strip().str.lower()


def _infer_subject_number(subject_label):
    """Infer integer subject number from labels like 'sub-001'."""
    if not subject_label.startswith('sub-'):
        raise ValueError(f"Unexpected subject label: {subject_label}")
    num_str = subject_label.replace('sub-', '')
    try:
        return int(num_str)
    except ValueError as exc:
        raise ValueError(f"Could not parse subject number from {subject_label}") from exc


def _get_task_spec(subject_num, task):
    """Return the expected fixation and block counts for one task run.

    The task protocol was revised after the first three participants: the color
    task changed from 6 blocks × 20 fixations to 8 blocks × 16 fixations. All
    other tasks were identical across participants. These counts are used to
    validate the events.tsv file and to locate task block boundaries.
    """
    if task is None:
        raise ValueError("Task is missing in BIDS stem")

    is_early = subject_num <= 3
    if task == 'nback':
        return {
            'n_blocks': 8,
            'fix_per_block': 40,
            'total_fix': 342,
            'training_fix': 22,
            'expected_block_markers': 16,
            'color_version': None,
        }
    if task == 'switch':
        return {
            'n_blocks': 8,
            'fix_per_block': 40,
            'total_fix': 344,
            'training_fix': 24,
            'expected_block_markers': 16,
            'color_version': None,
        }
    if task == 'rotation':
        return {
            'n_blocks': 8,
            'fix_per_block': 12,
            'total_fix': 97,
            'training_fix': 1,
            'expected_block_markers': 16,
            'color_version': None,
        }
    if task == 'color':
        if is_early:
            return {
                'n_blocks': 6,
                'fix_per_block': 20,
                'total_fix': 128,
                'training_fix': 8,
                'expected_block_markers': 12,
                'color_version': 'color_6x20',
            }
        return {
            'n_blocks': 8,
            'fix_per_block': 16,
            'total_fix': 136,
            'training_fix': 8,
            'expected_block_markers': 16,
            'color_version': 'color_8x16',
        }

    raise ValueError(f"Unknown task: {task}")


def _count_fixations_in_interval(trial_type_norm, samples, start, end):
    """Count fixation events within inclusive interval [start, end]."""
    in_range = (samples >= start) & (samples <= end)
    return int(np.sum(in_range & (trial_type_norm == 'fixation')))


def _last_task_event_before_sample(trial_type_norm, samples, cutoff, task_set):
    """Return the last sample before cutoff with a task-related trial_type."""
    idx = np.where((samples < cutoff) & (np.isin(trial_type_norm, list(task_set))))[0]
    if idx.size == 0:
        return None
    return int(samples[idx[-1]])


def _last_task_event_in_file(trial_type_norm, samples, task_set):
    """Return the last sample in file with a task-related trial_type."""
    idx = np.where(np.isin(trial_type_norm, list(task_set)))[0]
    if idx.size == 0:
        return None
    return int(samples[idx[-1]])


def build_keep_intervals(events_df, raw, subject, session, stem):
    """Identify which sample ranges to keep for task-only extraction.

    For most recordings, block boundaries come directly from paired 'block'
    markers in the events file. For sub-001/ses-a specifically, those block
    markers are absent, so block boundaries are reconstructed by counting
    fixation events according to the known task protocol.

    Returns a list of (start_sample, end_sample) tuples, the extraction method
    used, the task name, and the task specification dict.
    """
    cols_lower = {c.lower(): c for c in events_df.columns}
    if 'trial_type' not in cols_lower:
        raise ValueError("events.tsv is missing required 'trial_type' column")

    trial_col = cols_lower['trial_type']
    sfreq = raw.info['sfreq']

    trial_type_norm = _normalize_trial_type(events_df, trial_col).to_numpy()
    samples = np.asarray(_get_event_samples(events_df, sfreq), dtype=int)
    if samples.size != len(events_df):
        raise ValueError("events.tsv sample count mismatch")

    order = np.argsort(samples, kind='stable')
    samples = samples[order]
    trial_type_norm = trial_type_norm[order]

    task = _get_task_from_stem(stem)
    if task is None:
        raise ValueError(f"Could not infer task from stem: {stem}")

    task_event_set = {'fixation', 'stimulus', 'keypress'}

    if subject == 'sub-001' and session == 'ses-a':
        print("  Using special sub-001/ses-a fixation override for block extraction")
        task_rules = {
            'nback': {'training_fix': 22, 'n_blocks': 8, 'fix_per_block': 40, 'total_fix': 342},
            'rotation': {'training_fix': 1, 'n_blocks': 8, 'fix_per_block': 12, 'total_fix': 97},
            'color': {'training_fix': 8, 'n_blocks': 6, 'fix_per_block': 20, 'total_fix': 128},
            'switch': {'training_fix': 24, 'n_blocks': 8, 'fix_per_block': 40, 'total_fix': 344},
        }
        if task not in task_rules:
            raise ValueError(f"Unknown task for special override: {task}")

        rule = task_rules[task]
        fixation_samples = samples[trial_type_norm == 'fixation']
        if len(fixation_samples) != rule['total_fix']:
            raise ValueError(
                f"Fixation count mismatch for {stem}: expected {rule['total_fix']}, "
                f"found {len(fixation_samples)}"
            )

        real_samples = fixation_samples[rule['training_fix'] :]
        expected_real = rule['n_blocks'] * rule['fix_per_block']
        if len(real_samples) != expected_real:
            raise ValueError(
                f"Real fixation count mismatch for {stem}: expected {expected_real}, "
                f"found {len(real_samples)}"
            )

        intervals = []
        idx = 0
        for block_idx in range(rule['n_blocks']):
            block_samples = real_samples[idx : idx + rule['fix_per_block']]
            if len(block_samples) != rule['fix_per_block']:
                raise ValueError("Unexpected block sample count during fixation grouping")

            start = int(block_samples[0])
            last_fix = int(block_samples[-1])

            block_markers_after = samples[(trial_type_norm == 'block') & (samples > last_fix)]
            if block_idx < (rule['n_blocks'] - 1):
                if block_markers_after.size == 0:
                    raise ValueError(
                        "Missing block marker after current block for sub-001/ses-a; "
                        "cannot determine break start"
                    )
                break_start = int(block_markers_after[0])
                end = _last_task_event_before_sample(trial_type_norm, samples, break_start, task_event_set)
            else:
                end = _last_task_event_in_file(trial_type_norm, samples, task_event_set)

            if end is None:
                raise ValueError("Could not find task-related end event for block interval")

            if end <= start:
                raise ValueError("Invalid block interval: end <= start")

            fix_count = _count_fixations_in_interval(trial_type_norm, samples, start, end)
            if fix_count != rule['fix_per_block']:
                raise ValueError(
                    f"Fixation count mismatch in block interval: expected {rule['fix_per_block']}, "
                    f"found {fix_count}"
                )

            intervals.append((start, end))
            idx += rule['fix_per_block']

        return intervals, 'special_fixation', task, {
            'n_blocks': rule['n_blocks'],
            'fix_per_block': rule['fix_per_block'],
            'total_fix': rule['total_fix'],
            'training_fix': rule['training_fix'],
            'color_version': 'color_6x20' if task == 'color' else None,
        }

    subject_num = _infer_subject_number(subject)
    spec = _get_task_spec(subject_num, task)

    total_fix = int(np.sum(trial_type_norm == 'fixation'))
    if total_fix != spec['total_fix']:
        raise ValueError(
            f"Total fixation count mismatch for {stem}: expected {spec['total_fix']}, "
            f"found {total_fix}"
        )

    block_samples = samples[trial_type_norm == 'block']
    if block_samples.size != spec['expected_block_markers']:
        raise ValueError(
            f"Block marker count mismatch for {stem}: expected {spec['expected_block_markers']}, "
            f"found {block_samples.size}"
        )

    if block_samples.size % 2 != 0:
        raise ValueError("Block marker count must be even for pairing")

    intervals = []
    for i in range(0, block_samples.size, 2):
        start = int(block_samples[i])
        end = int(block_samples[i + 1])
        if end <= start:
            raise ValueError("Invalid block interval from markers: end <= start")

        fix_count = _count_fixations_in_interval(trial_type_norm, samples, start, end)
        if fix_count != spec['fix_per_block']:
            raise ValueError(
                f"Fixation count mismatch in block interval: expected {spec['fix_per_block']}, "
                f"found {fix_count}"
            )

        intervals.append((start, end))

    return intervals, 'block_to_block', task, spec


def merge_intervals(intervals):
    """Merge intervals if they touch or overlap (inclusive)."""
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        cur_start, cur_end = merged[-1]
        if start <= cur_end + 1:
            merged[-1] = (cur_start, max(cur_end, end))
        else:
            merged.append((start, end))
    return merged


def concatenate_intervals(raw, intervals):
    """Crop and concatenate intervals from a Raw object."""
    if not intervals:
        raise ValueError("No intervals to concatenate")

    sfreq = raw.info['sfreq']
    raws = []
    for start, end in intervals:
        tmin = start / sfreq
        tmax = end / sfreq
        raws.append(raw.copy().crop(tmin=tmin, tmax=tmax, include_tmax=True))
    return mne.concatenate_raws(raws)


# ============================================================================
# ECG/GSR SELECTION HELPERS
# ============================================================================
def _get_channels_by_type(raw, type_name):
    """Return channel names matching a given MNE channel type."""
    ch_types = raw.get_channel_types()
    return [name for name, t in zip(raw.ch_names, ch_types) if t == type_name]


def _score_ecg_channel(data, sfreq):
    """Score ECG channel quality for automatic channel selection.

    Returns a scalar score; the channel with the highest score is kept.
    Three components contribute:
      - log(std): rewards larger signal amplitude. The log transform is necessary
        because std is in physical signal units (~mV) while the penalty terms are
        dimensionless ratios — without it, amplitude differences would dwarf the
        penalties and make them ineffective.
      - R-peak detectability: rewards clear, rhythmic heartbeat peaks.
      - Saturation and plateau penalties: punish clipping and stuck-signal artefacts.

    The plateau threshold is 0.05 × data_range so that the ECG isoelectric baseline
    between heartbeats — which is genuinely flat at 1200 Hz sampling rate — is not
    treated as a stuck signal. Only recordings with a flatline or poor electrode
    contact across a large fraction of the file are penalised.
    """
    if data.size < 10:
        return -np.inf
    if not np.isfinite(data).all():
        return -np.inf
    std = np.std(data)
    if std == 0:
        return -np.inf

    data_min = np.min(data)
    data_max = np.max(data)
    data_range = data_max - data_min
    if data_range == 0:
        return -np.inf

    score = np.log(std)

    # Saturation: fraction of time spent within 0.5% of the signal rails → electrode clipping.
    sat_eps = 0.005 * data_range
    sat_frac = np.mean((data >= data_max - sat_eps) | (data <= data_min + sat_eps))
    score -= 5.0 * sat_frac

    # Plateau: fraction of consecutive samples differing by less than 5% of the range.
    # The 0.05 × data_range threshold is intentionally permissive so that the genuine
    # isoelectric baseline between heartbeats is not counted as a plateau.
    diffs = np.diff(data)
    plateau_eps = 0.05 * data_range
    plateau_frac = np.mean(np.abs(diffs) <= plateau_eps) if diffs.size else 0.0
    score -= 5.0 * plateau_frac

    # R-peak detectability: count local maxima above mean + 2.5σ per second, capped at 5 Hz.
    thr = np.mean(data) + 2.5 * std
    peaks = np.where((data[1:-1] > data[:-2]) & (data[1:-1] > data[2:]) & (data[1:-1] > thr))[0]
    peak_rate = len(peaks) / (len(data) / sfreq)
    score += min(peak_rate, 5.0)

    return score


def _score_gsr_channel(data, sfreq):
    """Score GSR/EDA channel quality for automatic channel selection.

    Returns a scalar score; the channel with the highest score is kept.
    Two penalty components:
      - log(std): rewards larger signal amplitude (log-transform because std is in
        physical signal units while penalty ratios are dimensionless).
      - Saturation penalty: punishes time spent near the signal rails (clipping).
      - Jump penalty: punishes sudden transients exceeding 5σ of the diff distribution.

    Plateau detection is omitted deliberately: healthy GSR/EDA signals are
    legitimately slow-moving and would falsely trigger a plateau penalty.

    Note: The signal median is NOT used in scoring. GSR recordings may be offset,
    inverted, or voltage-like, so a non-positive median is not a reliable quality
    indicator. Median and signal range are printed for inspection only.
    """
    if data.size < 10:
        return -np.inf
    if not np.isfinite(data).all():
        return -np.inf
    std = np.std(data)
    if std <= 0:
        return -np.inf

    data_min = np.min(data)
    data_max = np.max(data)
    data_range = data_max - data_min
    if data_range == 0:
        return -np.inf

    score = np.log(std)

    # Saturation: fraction of time within 0.5% of the signal rails → electrode clipping.
    # No plateau check — healthy EDA signals are legitimately slow and nearly flat.
    sat_eps = 0.005 * data_range
    sat_frac = np.mean((data >= data_max - sat_eps) | (data <= data_min + sat_eps))
    score -= 5.0 * sat_frac

    # Jump penalty: fraction of consecutive-sample differences exceeding 5σ of the diff distribution.
    diffs = np.diff(data)
    diff_std = np.std(diffs)
    jump_thr = 5.0 * diff_std if diff_std > 0 else 0.0
    jump_frac = np.mean(np.abs(diffs) > jump_thr) if jump_thr > 0 else 0.0
    score -= 5.0 * jump_frac

    return score


def _trim_signal_edges(data, sfreq, trim_sec=10.0):
    """Trim edge samples from a 1D signal; return (trimmed, trim_samp)."""
    trim_samp = int(round(trim_sec * sfreq))
    if trim_samp <= 0:
        return np.asarray(data).copy(), 0
    if data.size <= (2 * trim_samp):
        return np.asarray(data).copy(), 0
    return np.asarray(data)[trim_samp:-trim_samp].copy(), trim_samp


def manual_confirm_channel_choice(modality, channel_names, kept_auto, scores, sfreq, signals):
    """Interactive QC for two-channel selection; returns final kept channel."""
    if AUTO_BATCH_MODE and AUTO_BATCH_ACCEPT_ECG_GSR:
        print(
            f"  AUTO-BATCH: manual {modality} confirmation was called, "
            f"but auto-batch mode is enabled. Keeping automatic choice: {kept_auto}"
        )
        return kept_auto
    if len(channel_names) != 2:
        raise ValueError("manual_confirm_channel_choice expects exactly two channels")

    ch1, ch2 = channel_names
    sig1 = np.ascontiguousarray(np.asarray(signals[ch1], dtype=np.float64).ravel())
    sig2 = np.ascontiguousarray(np.asarray(signals[ch2], dtype=np.float64).ravel())
    if sig1.size == 0 or sig2.size == 0:
        raise ValueError("Empty signal passed to manual_confirm_channel_choice")
    if sig1.size != sig2.size:
        raise ValueError(
            f"{modality} QC signals have different lengths: {ch1}={sig1.size}, {ch2}={sig2.size}"
        )
    keep_set = {kept_auto}
    drop_auto = ch2 if kept_auto == ch1 else ch1

    try:
        t1 = np.arange(sig1.size, dtype=np.float64) / float(sfreq)
        t2 = np.arange(sig2.size, dtype=np.float64) / float(sfreq)
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6))
        fig.suptitle(
            f"{modality} channel QC — AUTO KEEP: {kept_auto} — trimmed filtered view\n"
            "(first/last 10 s excluded when possible)"
        )

        axes[0].plot(t1, sig1, color='C0', linewidth=0.8)
        axes[0].set_title(
            f"{ch1} | score={scores[ch1]:.4f} | "
            f"AUTO {'KEEP' if ch1 in keep_set else 'DROP'}"
        )
        axes[0].set_ylabel("Amplitude")

        axes[1].plot(t2, sig2, color='C1', linewidth=0.8)
        axes[1].set_title(
            f"{ch2} | score={scores[ch2]:.4f} | "
            f"AUTO {'KEEP' if ch2 in keep_set else 'DROP'}"
        )
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("Amplitude")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show(block=False)
        plt.pause(0.1)
        input("Inspect the plot window, then return here and press Enter to continue... ")
        plt.close(fig)
    except Exception as exc:
        plt.close('all')
        raise RuntimeError(
            f"Mandatory {modality} channel QC plotting failed; aborting file. Details: {exc}"
        ) from exc

    while True:
        accept = input(f"Accept automatic {modality} choice? [Y/n]: ").strip().lower()
        if accept in ('', 'y', 'yes'):
            kept_final = kept_auto
            break
        if accept in ('n', 'no'):
            while True:
                chosen = input(
                    f"Which {modality} channel should be kept? ({ch1}/{ch2}): "
                ).strip()
                if chosen in channel_names:
                    kept_final = chosen
                    break
                print(f"  Invalid choice. Enter exactly '{ch1}' or '{ch2}'.")
            break
        print("  Please enter Y/yes, N/no, or press Enter for yes.")

    dropped_final = drop_auto if kept_final == kept_auto else kept_auto
    print(f"  {modality} final kept: {kept_final}; dropped: {dropped_final}")
    return kept_final


def select_best_ecg_channel(raw):
    """Keep only the best ECG channel based on conservative scoring."""
    ecg_chs = _get_channels_by_type(raw, 'ecg')
    if len(ecg_chs) <= 1:
        kept = ecg_chs[0] if ecg_chs else None
        print(f"  ECG kept: {kept if kept else 'none'}; dropped: []")
        return kept, []

    sfreq = raw.info['sfreq']
    scores = {}
    filtered_signals = {}
    trim_failed = False
    for ch in ecg_chs:
        sig = raw.get_data(picks=[ch]).squeeze()
        # Band-pass filter for ECG scoring only
        sig_filt = mne.filter.filter_data(sig, sfreq, l_freq=0.5, h_freq=40.0, **FIR_KW)
        sig_trim, trim_samp = _trim_signal_edges(sig_filt, sfreq, trim_sec=10.0)
        if trim_samp == 0:
            trim_failed = True
        filtered_signals[ch] = sig_trim
        scores[ch] = _score_ecg_channel(sig_trim, sfreq)

    if trim_failed:
        print("  Signal too short for 10 s edge trim; using full filtered signal for ECG scoring/QC.")

    for ch in ecg_chs:
        print(f"  ECG score {ch}: {scores[ch]:.4f}")

    kept_auto = max(scores, key=scores.get)
    if AUTO_BATCH_MODE and AUTO_BATCH_ACCEPT_ECG_GSR:
        kept = kept_auto
        print(
            f"  AUTO-BATCH: accepting automatic ECG choice without "
            f"plot/manual confirmation: {kept}"
        )
    else:
        kept = manual_confirm_channel_choice(
            modality='ECG',
            channel_names=ecg_chs,
            kept_auto=kept_auto,
            scores=scores,
            sfreq=sfreq,
            signals=filtered_signals,
        )
    dropped = [ch for ch in ecg_chs if ch != kept]
    raw.drop_channels(dropped)
    print(f"  ECG kept: {kept}; dropped: {dropped}")
    return kept, dropped


def select_best_gsr_channel(raw):
    """Keep only the best GSR channel based on conservative scoring."""
    gsr_chs = _get_channels_by_type(raw, 'gsr')
    if len(gsr_chs) <= 1:
        kept = gsr_chs[0] if gsr_chs else None
        print(f"  GSR kept: {kept if kept else 'none'}; dropped: []")
        return kept, []

    sfreq = raw.info['sfreq']
    scores = {}
    filtered_signals = {}
    trim_failed = False
    for ch in gsr_chs:
        sig = raw.get_data(picks=[ch]).squeeze()
        sig_filt = mne.filter.filter_data(sig, sfreq, l_freq=None, h_freq=5.0, **FIR_KW)
        sig_trim, trim_samp = _trim_signal_edges(sig_filt, sfreq, trim_sec=10.0)
        if trim_samp == 0:
            trim_failed = True
        filtered_signals[ch] = sig_trim
        scores[ch] = _score_gsr_channel(sig_trim, sfreq)

    if trim_failed:
        print("  Signal too short for 10 s edge trim; using full filtered signal for GSR scoring/QC.")

    for ch in gsr_chs:
        sig = filtered_signals[ch]
        print(
            f"  GSR score {ch}: {scores[ch]:.4f} | "
            f"median={np.median(sig):.4g} | range={np.ptp(sig):.4g}"
        )

    kept_auto = max(scores, key=scores.get)
    if AUTO_BATCH_MODE and AUTO_BATCH_ACCEPT_ECG_GSR:
        kept = kept_auto
        print(
            f"  AUTO-BATCH: accepting automatic GSR choice without "
            f"plot/manual confirmation: {kept}"
        )
    else:
        kept = manual_confirm_channel_choice(
            modality='GSR',
            channel_names=gsr_chs,
            kept_auto=kept_auto,
            scores=scores,
            sfreq=sfreq,
            signals=filtered_signals,
        )
    dropped = [ch for ch in gsr_chs if ch != kept]
    raw.drop_channels(dropped)
    print(f"  GSR kept: {kept}; dropped: {dropped}")
    return kept, dropped


# ============================================================================
# CONTINUOUS FILTERING (PRE-BLOCK EXTRACTION)
# ============================================================================
def filter_continuous_raw(raw):
    """Apply modality-specific filters to continuous data before block extraction."""
    eeg_chs = _get_channels_by_type(raw, 'eeg')
    ecg_chs = _get_channels_by_type(raw, 'ecg')
    gsr_chs = _get_channels_by_type(raw, 'gsr')
    resp_chs = _get_channels_by_type(raw, 'resp')

    if eeg_chs:
        print("  EEG: 0.5-40 Hz band-pass (continuous)")
        raw.filter(l_freq=0.5, h_freq=40.0, picks=eeg_chs, **FIR_KW)
    if ecg_chs:
        print("  ECG: 0.5-40 Hz band-pass (continuous)")
        raw.filter(l_freq=0.5, h_freq=40.0, picks=ecg_chs, **FIR_KW)
    if gsr_chs:
        print("  GSR: DC-5 Hz low-pass (continuous)")
        raw.filter(l_freq=None, h_freq=5.0, picks=gsr_chs, **FIR_KW)
    if resp_chs:
        print("  Respiration: DC-2 Hz low-pass (continuous)")
        raw.filter(l_freq=None, h_freq=2.0, picks=resp_chs, **FIR_KW)


# ============================================================================
# 1. LOADING
# ============================================================================
def _map_bids_type_to_mne(bids_type):
    """Map BIDS channel types to MNE channel types (case-insensitive)."""
    t = str(bids_type).strip().upper()
    if t == 'EEG' or t.startswith('EEG'):
        return 'eeg'
    if t in ('ECG', 'EKG') or 'ECG' in t or 'EKG' in t:
        return 'ecg'
    if t in ('GSR', 'EDA') or 'GSR' in t or 'EDA' in t:
        return 'gsr'
    if t in ('RESP', 'RESPIRATION', 'RSP') or 'RESP' in t:
        return 'resp'
    if t.startswith('EOG'):
        return 'eog'
    return 'misc'


def _derive_bids_sidecars(edf_path):
    """Return sidecar paths for one BIDS EEG EDF run."""
    if not edf_path.name.endswith('_eeg.edf'):
        raise ValueError(f"Expected BIDS EEG file ending with '_eeg.edf': {edf_path}")

    stem = edf_path.name[:-len('_eeg.edf')]
    eeg_json = edf_path.with_name(f"{stem}_eeg.json")
    channels_tsv = edf_path.with_name(f"{stem}_channels.tsv")
    events_tsv = edf_path.with_name(f"{stem}_events.tsv")
    return stem, eeg_json, channels_tsv, events_tsv


def load_multimodal_raw(edf_path):
    """Load one BIDS EDF run + sidecars and return Raw, run metadata, events_df.

    Channel types:
        Taken from channels.tsv and mapped to MNE types.

    Also validates sidecar existence, EDF/TSV consistency, expected multimodal
    layout warnings, and JSON sampling frequency consistency.
    """
    edf_path = Path(edf_path)
    stem, eeg_json_path, channels_tsv_path, events_tsv_path = _derive_bids_sidecars(edf_path)

    missing = [p for p in (eeg_json_path, channels_tsv_path, events_tsv_path) if not p.exists()]
    if missing:
        raise ValueError(
            "Missing required BIDS sidecar(s): "
            + ", ".join([str(p) for p in missing])
        )

    raw = mne.io.read_raw_edf(str(edf_path), preload=True)
    channels_df = pd.read_csv(channels_tsv_path, sep='\t')
    events_df = load_events_df(events_tsv_path)
    with open(eeg_json_path, 'r', encoding='utf-8') as f:
        eeg_json = json.load(f)

    print(f"  Loaded EDF: {edf_path.name}")
    print(f"  Events rows: {len(events_df)}")

    json_sfreq = eeg_json.get('SamplingFrequency', None)
    if json_sfreq is not None:
        try:
            jsf = float(json_sfreq)
            if abs(jsf - float(raw.info['sfreq'])) > 1e-6:
                warnings.warn(
                    f"SamplingFrequency mismatch for {edf_path.name}: "
                    f"JSON={jsf}, EDF={raw.info['sfreq']}"
                )
                print(
                    "  WARNING: SamplingFrequency mismatch "
                    f"(JSON={jsf}, EDF={raw.info['sfreq']})"
                )
        except Exception:
            warnings.warn(f"Could not parse SamplingFrequency from {eeg_json_path.name}")

    # Channels.tsv validation and channel-name preference
    channels_df.columns = [str(c).strip() for c in channels_df.columns]
    cols_lower = {c.lower(): c for c in channels_df.columns}
    if 'name' not in cols_lower:
        raise ValueError(f"channels.tsv is missing required 'name' column: {channels_tsv_path}")
    if 'type' not in cols_lower:
        raise ValueError(f"channels.tsv is missing required 'type' column: {channels_tsv_path}")

    name_col = cols_lower['name']
    type_col = cols_lower['type']
    status_col = cols_lower.get('status', None)

    tsv_names = [str(x).strip() for x in channels_df[name_col].tolist()]
    if len(tsv_names) != len(raw.ch_names):
        warnings.warn(
            f"EDF/TSV channel count mismatch for {edf_path.name}: "
            f"EDF={len(raw.ch_names)}, channels.tsv={len(tsv_names)}"
        )
        print(
            "  WARNING: EDF/TSV channel count mismatch "
            f"(EDF={len(raw.ch_names)}, channels.tsv={len(tsv_names)})"
        )

    # Prefer channels.tsv names when one-to-one mapping by position is available.
    if len(tsv_names) == len(raw.ch_names):
        rename_map = {
            old: new for old, new in zip(raw.ch_names, tsv_names)
            if old != new and new
        }
        if rename_map:
            raw.rename_channels(rename_map)
            print(f"  Applied {len(rename_map)} channel rename(s) from channels.tsv")

    # Set channel types from channels.tsv (case-insensitive robust mapping).
    tsv_type_map = {}
    for _, row in channels_df.iterrows():
        ch_name = str(row[name_col]).strip()
        ch_type = _map_bids_type_to_mne(row[type_col])
        if ch_name:
            tsv_type_map[ch_name] = ch_type

    set_type_map = {ch: tsv_type_map[ch] for ch in raw.ch_names if ch in tsv_type_map}
    if set_type_map:
        raw.set_channel_types(set_type_map)

    bids_marked_bad = []
    if status_col is not None:
        for _, row in channels_df.iterrows():
            st = str(row[status_col]).strip().lower()
            if st == 'bad':
                ch = str(row[name_col]).strip()
                if ch in raw.ch_names:
                    bids_marked_bad.append(ch)

    if bids_marked_bad:
        print(f"  channels.tsv marked bad channels ({len(bids_marked_bad)}): {sorted(set(bids_marked_bad))}")

    # Safety checks versus expected g.tec multimodal layout.
    expected_upper = {x.upper() for x in ALL_CHANNELS}
    actual_upper = {x.upper() for x in raw.ch_names}
    missing_expected = [x for x in ALL_CHANNELS if x.upper() not in actual_upper]
    unexpected = [x for x in raw.ch_names if x.upper() not in expected_upper]

    if missing_expected:
        print(f"  WARNING: expected channels missing ({len(missing_expected)}): {missing_expected}")
    if unexpected:
        print(f"  WARNING: unexpected channels present ({len(unexpected)}): {unexpected}")

    matched_expected = len(actual_upper.intersection(expected_upper))
    n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
    if matched_expected < 55 or len(raw.ch_names) < 60 or n_eeg < 50:
        raise ValueError(
            "Severe channel-layout mismatch; preprocessing may be unreliable. "
            f"matched_expected={matched_expected}, total_channels={len(raw.ch_names)}, "
            f"eeg_channels={n_eeg}. File: {edf_path.name}"
        )

    return raw, {
        'source_run': edf_path.name,
        'stem': stem,
        'bids_marked_bad': sorted(set(bids_marked_bad)),
    }, events_df


# ============================================================================
# 2-3. MONTAGE
# ============================================================================
def set_eeg_montage(raw):
    """Rename frontopolar channels and assign a standard 10-20 montage.

    FP1 -> Fp1, FP2 -> Fp2, FPz -> Fpz  (MNE naming convention).
    Channels absent from the montage are silently skipped (on_missing='ignore').
    Only EEG channels receive electrode positions.
    """
    rename_map = {old: new for old, new in RENAME_TO_1020.items()
                  if old in raw.ch_names}
    if rename_map:
        raw.rename_channels(rename_map)
        print(f"  Renamed channels: {rename_map}")

    montage = mne.channels.make_standard_montage('standard_1020')
    raw.set_montage(montage, on_missing='ignore')

    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    eeg_names = [raw.ch_names[i] for i in eeg_picks]
    matched = [ch for ch in eeg_names if ch in montage.ch_names]
    unmatched = [ch for ch in eeg_names if ch not in montage.ch_names]
    print(f"  Montage: {len(matched)}/{len(eeg_names)} EEG channels have positions")
    if unmatched:
        print(f"  Without positions: {unmatched}")


# ============================================================================
# 4. DROP EAR REFERENCES
# ============================================================================
def drop_ear_channels(raw):
    """Drop A1/A2 ear-reference channels from the Raw object.

    A1/A2 have no scalp position in standard_1020, cannot be interpolated,
    and would corrupt the average EEG reference.  They are dropped *after*
    loading and montage assignment so the raw initially contains all 69
    recorded channels for full transparency.
    """
    to_drop = [ch for ch in EAR_CHANNELS if ch in raw.ch_names]
    if to_drop:
        raw.drop_channels(to_drop)
        print(f"  Dropped ear-reference channels: {to_drop}")
    else:
        print("  A1/A2 not present — nothing to drop")


# ============================================================================
# 5. BAD CHANNEL DETECTION
# ============================================================================
def detect_bad_eeg_channels(raw, pre_marked_bad=None):
    """Detect bad EEG channels with pyprep and MARK them in raw.info['bads'].

    A temporary 0.5-40 Hz filtered EEG-only copy is used for reliable
    detection.  The main raw data is NOT modified and bad channels are NOT
    removed — they remain in the data matrix at their original positions.

    Any pre-marked bad channels (for example from BIDS channels.tsv status)
    are combined with pyprep detections.

    Returns the sorted combined list of bad EEG channel names.
    """
    print("  Running pyprep bad-channel detection...")
    eeg_names = set(raw.copy().pick('eeg').ch_names)
    # Normalize BIDS-style names to MNE convention, robust to case and whitespace.
    # "FP1", "fp1", " FP1 " all map to "Fp1".
    _rename_upper = {k.upper(): v for k, v in RENAME_TO_1020.items()}
    pre_marked_bad = [
        _rename_upper.get(str(ch).strip().upper(), str(ch).strip())
        for ch in (pre_marked_bad or [])
    ]
    pre_marked_eeg_bad = sorted([ch for ch in pre_marked_bad if ch in eeg_names])

    raw_det = raw.copy().pick('eeg')
    raw_det.info['bads'] = list(pre_marked_eeg_bad)
    raw_det.filter(l_freq=0.5, h_freq=40.0, **FIR_KW)

    nc = NoisyChannels(raw_det)
    nc.find_bad_by_nan_flat()
    nc.find_bad_by_deviation()
    nc.find_bad_by_correlation()

    auto_bad_chs = sorted(set(
        list(getattr(nc, "bad_by_nan", []))
        + list(getattr(nc, "bad_by_flat", []))
        + list(getattr(nc, "bad_by_nan_flat", []))  # some pyprep installs report NaN and flat detections in one combined attribute
        + list(getattr(nc, "bad_by_deviation", []))
        + list(getattr(nc, "bad_by_correlation", []))
    ))

    bad_chs = sorted(set(auto_bad_chs + pre_marked_eeg_bad))
    raw.info['bads'] = bad_chs
    if pre_marked_eeg_bad:
        print(f"  Included {len(pre_marked_eeg_bad)} EEG bad channel(s) from channels.tsv: {pre_marked_eeg_bad}")
    if bad_chs:
        print(f"  Marked {len(bad_chs)} bad EEG channel(s): {bad_chs}")
    else:
        print("  No bad EEG channels detected")
    return bad_chs


# ============================================================================
# 6-9. ICA PIPELINE
# ============================================================================
def prompt_manual_ica_exclude(artifact_inds, n_components, eog_advisory=None):
    """Prompt user for final ICA exclusions and validate robustly.

    The entered list REPLACES the auto-detected artifact list entirely.

    Parameters
    ----------
    artifact_inds : list[int]
        Auto-detected artifact component indices.
    n_components : int
        Number of fitted ICA components.
    eog_advisory : dict, optional
        {proxy_name: [ic_inds]} for advisory EOG proxies not auto-excluded.

    Returns
    -------
    list[int]
        Sorted unique component indices selected by the user.
        This list replaces the auto-detected list entirely.
    """
    eog_advisory = eog_advisory or {}
    advisory_flat = sorted(set().union(*eog_advisory.values())) if eog_advisory else []

    print("\n" + "=" * 60)
    print("  MANUAL OVERRIDE SELECTED")
    print("=" * 60)
    print()
    print("  Auto-detected artifact ICs were:")
    print(f"    {artifact_inds if artifact_inds else '[]'}")

    if advisory_flat:
        print()
        print("  Advisory EOG ICs not auto-excluded:")
        for _pname, _pinds in eog_advisory.items():
            if _pinds:
                print(f"    {_pname}: {_pinds}")
    elif eog_advisory:
        print()
        print("  Advisory EOG proxies were evaluated, but no advisory ICs were detected.")

    print()
    print(f"  Valid IC index range: 0 to {n_components - 1}")
    print()
    print("  IMPORTANT:")
    print("  You must now enter the COMPLETE FINAL exclusion list.")
    print("  This REPLACES the auto-detected list entirely.")

    if artifact_inds and advisory_flat:
        combined = sorted(set(artifact_inds) | set(advisory_flat))
        ex = advisory_flat[0]
        print(f"  If you type only \"{ex}\", then ONLY IC{ex} will be excluded.")
        print("  Auto artifacts will NOT be included unless you type them too.")
        print("  To keep auto artifacts AND add advisory ICs, type:")
        print(f"    {','.join(str(i) for i in combined)}")
    elif artifact_inds:
        print("  To keep the auto list unchanged, type:")
        print(f"    {','.join(str(i) for i in artifact_inds)}")
    elif advisory_flat:
        print("  To include advisory ICs, type:")
        print(f"    {','.join(str(i) for i in advisory_flat)}")

    print()
    while True:
        user_text = input(
            "Enter COMPLETE FINAL ICA components to exclude for this file "
            "(comma-separated), or press Enter for none: "
        ).strip()

        if user_text == '':
            return []

        tokens = [tok.strip() for tok in user_text.split(',') if tok.strip()]
        if not tokens:
            return []

        try:
            parsed = [int(tok) for tok in tokens]
        except ValueError:
            print("  Invalid input: use integers separated by commas (e.g., 0, 2, 5)")
            continue

        out_of_range = [idx for idx in parsed if idx < 0 or idx >= n_components]
        if out_of_range:
            print(f"  Invalid IC indices (out of range): {sorted(set(out_of_range))}")
            continue

        return sorted(set(parsed))


def make_stimulus_locked_ica_epochs(raw_ica, event_desc='stimulus',
                                    tmin=0.0, tmax=2.0):
    """Create stimulus-locked epochs for ICA property plots.

    Each epoch starts at a stimulus annotation and spans [tmin, tmax] seconds.
    This is used only for ICA inspection plots, not for ICA fitting or cleaning.
    """
    events, event_id = mne.events_from_annotations(
        raw_ica,
        regexp=None,
        verbose=False,
    )

    if len(event_id) == 0 or events.size == 0:
        raise RuntimeError(
            "No annotations/events found in raw_ica. "
            "Cannot make stimulus-locked ICA property plots."
        )

    matching_ids = [
        code for desc, code in event_id.items()
        if str(desc).strip().lower() == event_desc.lower()
    ]

    if not matching_ids:
        available = sorted(str(k) for k in event_id.keys())
        raise RuntimeError(
            f"Could not find annotation description exactly matching "
            f"'{event_desc}'. Available annotation descriptions: {available}"
        )

    stim_events = events[np.isin(events[:, 2], matching_ids)].copy()
    if stim_events.size == 0:
        raise RuntimeError(
            f"Found event_id entry for '{event_desc}', but no matching events."
        )

    # Recode all matching stimulus events to one common event code.
    stim_events[:, 2] = 1

    epochs = mne.Epochs(
        raw_ica,
        stim_events,
        event_id={event_desc: 1},
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True,
        proj=False,
        reject_by_annotation=True,
        verbose=False,
    )

    if len(epochs) == 0:
        raise RuntimeError(
            f"All stimulus-locked epochs were dropped. "
            f"Cannot make ICA property plots for '{event_desc}'."
        )

    print(
        f"  Created {len(epochs)} stimulus-locked ICA inspection epochs: "
        f"{tmin:.3f} to {tmax:.3f} s around '{event_desc}'"
    )
    return epochs


def format_ica_property_time_axes(figs, ic, tmin=0.0, tmax=2.0):
    """Add visible time ticks to ICA property figures."""
    if not isinstance(figs, (list, tuple)):
        figs = [figs]

    ticks = np.arange(tmin, tmax + 1e-9, 0.5)

    for fig in figs:
        fig.suptitle(
            f"ICA{ic:03d}",
            fontsize=14,
        )

        for ax in fig.axes:
            
            if ax.get_title().strip() == "epochs image and ERP/ERF":
                ax.set_title("Stimulus-locked epochs and ERP", fontsize=12)
            xlabel = str(ax.get_xlabel())

            is_time_axis = "Time" in xlabel
            if is_time_axis:
                ax.set_xlim(tmin, tmax)
                ax.set_xticks(ticks)
                ax.tick_params(axis='x', labelbottom=True)
                ax.set_xlabel("Time from stimulus onset (s)")

        fig.canvas.draw_idle()

    return figs


def save_stimulus_locked_ica_property_plots(
        ica, stim_epochs, ic_inds, out_dir, group_name,
        tmin=0.0, tmax=2.0, dpi=150):
    """Save stimulus-locked ICA property plots as PNG files.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        Fitted ICA object.
    stim_epochs : mne.Epochs
        Stimulus-locked epochs used only for diagnostic plots.
    ic_inds : list[int]
        ICA component indices to save.
    out_dir : path-like
        Destination directory for this group.
    group_name : str
        Label used in print messages and filenames, e.g. 'artifact' or
        'brain'.
    tmin, tmax : float
        Time limits used for the stimulus-locked plot x-axis.
    dpi : int
        PNG resolution.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not ic_inds:
        print(f"  No {group_name} IC property plots to save.")
        return []

    saved_paths = []
    print(
        f"  Saving stimulus-locked IC property plots for {len(ic_inds)} "
        f"{group_name} IC(s) to: {out_dir}"
    )

    for ic in ic_inds:
        with contextlib.redirect_stdout(io.StringIO()):
            figs = ica.plot_properties(
                stim_epochs,
                picks=[ic],
                show=False,
                verbose=False,
            )
        figs = format_ica_property_time_axes(
            figs,
            ic=ic,
            tmin=tmin,
            tmax=tmax,
        )
        if not isinstance(figs, (list, tuple)):
            figs = [figs]

        for fig_i, fig in enumerate(figs, start=1):
            suffix = f"_part-{fig_i:02d}" if len(figs) > 1 else ""
            filename = f"ICA{ic:03d}_{group_name}_stimlocked_properties{suffix}.png"
            fig_path = out_dir / filename
            fig.savefig(fig_path, dpi=dpi, bbox_inches='tight')
            saved_paths.append(str(fig_path))
            plt.close(fig)

        # Close anything Matplotlib/MNE may have left behind for this IC.
        plt.close('all')

    print(f"  Saved {len(saved_paths)} {group_name} ICA property image(s).")
    return saved_paths


def run_ica_pipeline(
    raw,
    original_bad_eeg,
    retained_ecg,
    ica_qc_dir=None,
    ica_qc_property_mode="artifact_advisory",
):
    """Fit ICA, auto-detect artefacts, manually review, then apply ICA.

    This function assumes bad-channel interpolation and average EEG
    re-referencing were already applied to `raw` before it is called.

    a) Copy raw, high-pass EEG at 1 Hz for ICA fitting.
    b) Fit ICA on interpolated+rereferenced EEG channels.
    c) Detect ECG artefact components (if ECG channels exist).
    d) Detect EOG artefact components via virtual EOG from frontal EEG.
    e) Detect muscle artefact components.
    f) Print artifact summary.
    g) Optionally save stimulus-locked ICA property PNGs; save JSON; open source-trace GUIs.
    h) Prompt for final manual exclusions and apply ICA.

    Parameters
    ----------
    ica_qc_property_mode : str
        "full" saves artifact + brain/non-artifact + advisory EOG property PNGs.
        "artifact_advisory" saves only artifact + advisory EOG property PNGs.
        "none" skips all ICA property PNGs.
        JSON summary and source-trace GUIs are always produced regardless of mode.

    Returns the fitted ICA object with ica.exclude set.
    """
    valid_ica_qc_modes = {"full", "artifact_advisory", "none"}
    if ica_qc_property_mode not in valid_ica_qc_modes:
        raise ValueError(
            f"Invalid ica_qc_property_mode={ica_qc_property_mode!r}; "
            f"expected one of {sorted(valid_ica_qc_modes)}"
        )
    # ---- a) ICA-fitting copy: 1 Hz high-pass on EEG only, then downsample ----
    print("  Creating ICA-fitting copy (1 Hz high-pass on EEG)...")

    # Full-rate ICA-preprocessed copy: same channels/timeline as raw, but EEG
    # high-passed at 1 Hz.  This object is kept only as the source for the
    # downsampled ICA fitting/QC copy.
    raw_ica_fullrate = raw.copy()
    raw_ica_fullrate.filter(l_freq=1.0, h_freq=None, picks='eeg', **FIR_KW)

    # ICA is fitted and visually inspected on a downsampled copy for speed/convergence.
    # The final ICA solution is still applied to the original full-rate `raw` later.
    if raw_ica_fullrate.info["sfreq"] > ICA_FIT_SFREQ:
        print(
            f"  Resampling ICA fitting/QC copy from "
            f"{raw_ica_fullrate.info['sfreq']:.1f} Hz to {ICA_FIT_SFREQ:.1f} Hz "
            f"for ICA speed/convergence."
        )
        raw_ica = raw_ica_fullrate.copy().resample(ICA_FIT_SFREQ, npad="auto")
    else:
        print(
            f"  ICA fitting/QC copy already at "
            f"{raw_ica_fullrate.info['sfreq']:.1f} Hz; no resampling needed."
        )
        raw_ica = raw_ica_fullrate.copy()

    print(f"  ICA fitting/QC copy sampling rate: {raw_ica.info['sfreq']:.1f} Hz")
    print(f"  Main raw sampling rate preserved for final output: {raw.info['sfreq']:.1f} Hz")
    print("  ICA fitting/QC uses downsampled data only.")
    print("  Final cleaned data will remain at original sampling rate.")
    print(f"  ICA fitting/QC annotations present: {len(raw_ica.annotations)}")

    # ICA is intentionally after interpolation; do not exclude previously bad
    # channels from fitting once they have been interpolated.
    raw_ica.info['bads'] = []

    n_eeg_after_drop = len(_get_channels_by_type(raw_ica, 'eeg'))
    n_interpolated = len(original_bad_eeg)
    expected_rank = n_eeg_after_drop - 1 - n_interpolated
    expected_rank = max(1, min(expected_rank, n_eeg_after_drop))

    raw_rank = raw_ica.copy().pick('eeg')
    rank_dict = mne.compute_rank(raw_rank)
    computed_rank_val = rank_dict.get('eeg', None)
    print(f"  ICA expected_rank: {expected_rank}")
    print(f"  ICA computed_rank: {computed_rank_val}")
    if computed_rank_val is not None and computed_rank_val != expected_rank:
        print(
            "  WARNING: expected_rank differs from computed_rank; "
            "using expected_rank by design"
        )

    # Use expected_rank as n_components per compromise; clamp for safety.
    n_components = expected_rank
    print(
        f"  Fitting ICA with n_components={n_components}, "
        f"max_iter={ICA_MAX_ITER}, "
        f"on {n_eeg_after_drop} EEG channels "
        f"(task-only, interpolated + average-referenced)"
    )
    ica = ICA(
        n_components=n_components,
        random_state=42,
        method='fastica',
        max_iter=ICA_MAX_ITER,
    )
    n_bad_ann = sum(
        str(desc).lower().startswith("bad")
        for desc in raw_ica.annotations.description
    )
    print(f"  ICA fit reject_by_annotation=True; bad annotations present: {n_bad_ann}")

    ica_convergence_warnings = []
    ica_fit_warning_records = []

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")

        ica.fit(
            raw_ica,
            picks='eeg',
            reject_by_annotation=True,
        )

    for _warn in caught_warnings:
        _category_name = getattr(_warn.category, "__name__", str(_warn.category))
        _message = str(_warn.message)

        _record = {
            "category": _category_name,
            "message": _message,
        }
        ica_fit_warning_records.append(_record)

        is_convergence_warning = (
            "ConvergenceWarning" in _category_name
            or "FastICA did not converge" in _message
            or "did not converge" in _message.lower()
        )

        if is_convergence_warning:
            ica_convergence_warnings.append(_record)

        print(f"  WARNING during ICA fit [{_category_name}]: {_message}")

    ica_converged = len(ica_convergence_warnings) == 0

    if ica_converged:
        print("  ICA convergence status: CONVERGED / no FastICA convergence warning captured.")
    else:
        print("  " + "!" * 68)
        print("  WARNING: ICA convergence status: NOT CONVERGED")
        print(f"  Captured {len(ica_convergence_warnings)} ICA convergence warning(s).")
        print("  This file will be marked in ICA QC JSON and run metadata.")
        print("  " + "!" * 68)

        if AUTO_BATCH_MODE and AUTO_BATCH_FAIL_ON_ICA_NONCONVERGENCE:
            raise RuntimeError(
                "AUTO_BATCH_FAIL_ON_ICA_NONCONVERGENCE=True and ICA did not converge. "
                "Aborting this file so it is counted as failed."
            )

    def _print_top_scores(label, inds, scores, top_n=5):
        if scores is None:
            print(f"    {label}: no scores returned")
            return
        score_arr = np.asarray(scores, dtype=float).ravel()
        if score_arr.size == 0:
            print(f"    {label}: empty scores")
            return

        print(f"    {label} artifact ICs: {inds if inds else []}")
        if inds:
            pairs = sorted(
                [(int(i), float(score_arr[i])) for i in inds
                 if i < score_arr.size and np.isfinite(score_arr[i])],
                key=lambda x: abs(x[1]), reverse=True
            )[:top_n]
            if pairs:
                score_txt = ", ".join([f"IC {i}: {s:.4f}" for i, s in pairs])
                print(f"    {label} scores: {score_txt}")
        else:
            print(f"    {label} scores: none detected")

    def _print_top_abs_scores(label, scores, top_n=10):
        """Print top top_n IC indices ranked by absolute score, for all proxies."""
        if scores is None:
            return
        score_arr = np.asarray(scores, dtype=float).ravel()
        if score_arr.size == 0:
            return
        finite_mask = np.isfinite(score_arr)
        if not np.any(finite_mask):
            return
        order = np.argsort(np.where(finite_mask, np.abs(score_arr), -np.inf))[::-1]
        top = [int(i) for i in order[:top_n] if finite_mask[i]]
        txt = ", ".join([f"IC{i}: {float(score_arr[i]):+.4f}" for i in top])
        print(f"    {label} top abs scores: {txt}")

    def _make_virtual_eog_proxies(ica_raw, bad_eeg_set):
        """Build VEOG and HEOG virtual signals for multi-proxy EOG detection.

        Returns a list of proxy dicts, each with keys:
          name             – proxy label string
          signal           – 1-D array of shape (n_times,)
          use_for_auto_eog – True → detections go into eog_inds automatically
                             False → advisory only, printed but not auto-excluded
          quality          – "auto_clean_veog" | "auto_single_good_fp_warning" |
                             "advisory_interpolated_veog" |
                             "auto_clean_heog_pair" | "advisory_interpolated_heog_pair"
          channels         – list of raw channel names used
          reason           – human-readable note
        """
        ch_names = set(ica_raw.ch_names)
        bad_set  = set(bad_eeg_set)
        proxies  = []

        # --- VEOG: mean of Fp1/Fpz/Fp2 ---
        # use_for_auto_eog depends on how many Fp channels are genuinely clean:
        #   ≥2 good  → auto, quality "auto_clean_veog"
        #   1 good   → auto with warning, quality "auto_single_good_fp_warning"
        #   0 good   → advisory only, quality "advisory_interpolated_veog"
        #   none present → skip
        fp_all  = [c for c in ['Fp1', 'Fpz', 'Fp2'] if c in ch_names]
        fp_good = [c for c in fp_all if c not in bad_set]
        if not fp_all:
            print("  Warning: no Fp1/Fpz/Fp2 channels found; VEOG proxy skipped.")
        else:
            n_good = len(fp_good)
            if n_good >= 2:
                quality        = "auto_clean_veog"
                use_for_auto   = True
                fp_use         = fp_good
                reason         = f"≥2 good Fp channels: {fp_use}"
            elif n_good == 1:
                quality        = "auto_single_good_fp_warning"
                use_for_auto   = True
                fp_use         = fp_good
                reason         = f"only 1 good Fp channel ({fp_good[0]}); others bad/interpolated"
                print(f"  ! Warning: VEOG_Fp_mean — {reason}; "
                      f"using auto EOG detection with single-channel mean.")
            else:
                quality        = "advisory_interpolated_veog"
                use_for_auto   = False
                fp_use         = fp_all   # use all (interpolated) for signal but not auto
                reason         = (f"all Fp channels ({fp_all}) are bad/interpolated; "
                                  f"VEOG is advisory only")
                print(f"  ! Warning: VEOG_Fp_mean — {reason}")
            data = ica_raw.get_data(picks=fp_use)
            proxies.append({
                "name": "VEOG_Fp_mean",
                "signal": data.mean(axis=0),
                "use_for_auto_eog": use_for_auto,
                "quality": quality,
                "channels": fp_use,
                "reason": reason,
            })

        # --- HEOG: left − right differences ---
        heog_pairs = [
            ("HEOG_Fp1_minus_Fp2", "Fp1", "Fp2"),
            ("HEOG_AF7_minus_AF8", "AF7", "AF8"),
            ("HEOG_F7_minus_F8",   "F7",  "F8"),
            ("HEOG_F9_minus_F10",  "F9",  "F10"),
            ("HEOG_FT7_minus_FT8", "FT7", "FT8"),
        ]
        for name, lch, rch in heog_pairs:
            if lch not in ch_names or rch not in ch_names:
                continue                        # skip if either side is absent
            lch_bad = lch in bad_set
            rch_bad = rch in bad_set
            clean   = not lch_bad and not rch_bad
            ldata   = ica_raw.get_data(picks=[lch])[0]
            rdata   = ica_raw.get_data(picks=[rch])[0]
            proxies.append({
                "name": name,
                "signal": ldata - rdata,
                "use_for_auto_eog": clean,
                "quality": "auto_clean_heog_pair" if clean else "advisory_interpolated_heog_pair",
                "channels": [lch, rch],
                "reason": (
                    "both channels originally good" if clean
                    else f"left_bad={lch_bad}, right_bad={rch_bad}"
                ),
            })

        return proxies

    # ---- c) Detect ECG artefact components ----
    ecg_inds = []
    ecg_scores = None
    ecg_chs = _get_channels_by_type(raw_ica, 'ecg')
    if retained_ecg and retained_ecg in ecg_chs:
        ecg_chs = [retained_ecg]

    if ecg_chs:
        try:
            try:
                ecg_inds, ecg_scores = ica.find_bads_ecg(
                    raw_ica,
                    ch_name=ecg_chs[0],
                    reject_by_annotation=True,
                )
            except TypeError:
                ecg_inds, ecg_scores = ica.find_bads_ecg(
                    raw_ica,
                    ch_name=ecg_chs[0],
                )
            ecg_inds = sorted(set(int(i) for i in ecg_inds))
        except Exception as exc:
            print(f"  Warning: ECG artefact detection failed — {exc}")
    else:
        print("  No ECG channel found for ECG IC auto-detection")

    def _get_top_abs_score_records(scores, top_n=10):
        """Return list of {ic, score} dicts for the top-N ICs by absolute score."""
        if scores is None:
            return []
        score_arr = np.asarray(scores, dtype=float).ravel()
        if score_arr.size == 0:
            return []
        finite_mask = np.isfinite(score_arr)
        if not np.any(finite_mask):
            return []
        order = np.argsort(np.where(finite_mask, np.abs(score_arr), -np.inf))[::-1]
        top = [int(i) for i in order[:top_n] if finite_mask[i]]
        return [{"ic": int(i), "score": float(score_arr[i])} for i in top]

    _quality_tag = {
        "auto_clean_veog":              "AUTO, clean VEOG",
        "auto_single_good_fp_warning":  "AUTO, single-channel VEOG warning",
        "advisory_interpolated_veog":   "ADVISORY, interpolated VEOG",
        "auto_clean_heog_pair":         "AUTO, clean HEOG pair",
        "advisory_interpolated_heog_pair": "ADVISORY, interpolated HEOG pair",
    }

    # ---- d) Detect EOG artefact components (VEOG + HEOG multi-proxy) ----
    eog_inds                  = []   # auto (clean-proxy) detections only
    eog_scores                = None  # VEOG scores kept for ECG/Muscle summary compat.
    eog_advisory: dict        = {}   # {proxy_name: [ic_inds]} — advisory, NOT auto-excluded
    eog_detections_per_proxy  = {}   # full per-proxy record → JSON
    eog_scores_summary_per_proxy = {}  # per-proxy with top scores → JSON + compact terminal

    _proxies = _make_virtual_eog_proxies(raw_ica, original_bad_eeg)
    if not _proxies:
        print("  Warning: no usable channels for EOG proxy detection")
    else:
        print(f"\n  ── EOG detection: {len(_proxies)} proxy channel(s) ──")
        _sfreq = raw_ica.info['sfreq']
        for _px in _proxies:
            _proxy_name = _px["name"]
            _use_auto   = _px["use_for_auto_eog"]
            _quality    = _px["quality"]

            # Warnings for advisory proxies are printed inside _make_virtual_eog_proxies
            # (single-channel VEOG warning and advisory_interpolated_* warnings).
            # For HEOG advisory, print here since it wasn't shown there.
            if _quality == "advisory_interpolated_heog_pair":
                print(f"  ! Warning: {_proxy_name} — {_px['reason']} "
                      f"→ advisory only (will NOT be auto-excluded)")

            _eog_info = mne.create_info(['__virt_eog__'], sfreq=_sfreq,
                                        ch_types=['eog'])
            _virt_arr = mne.io.RawArray(_px["signal"][np.newaxis, :], _eog_info,
                                        verbose=False)
            _raw_virt = raw_ica.copy()
            _raw_virt.add_channels([_virt_arr], force_update_info=True)
            try:
                _p_inds, _p_scores = ica.find_bads_eog(
                    _raw_virt,
                    ch_name='__virt_eog__',
                    threshold=2.0,
                    reject_by_annotation=True,
                )
                _p_inds = sorted(set(int(i) for i in _p_inds))
            except Exception as _exc:
                print(f"  {_proxy_name}: detection failed — {_exc}")
                _p_inds, _p_scores = [], None

            # Assign tag for clean terminal output (Problem 8)
            if _quality == "auto_clean_veog":
                _tag = "AUTO, clean VEOG"
            elif _quality == "auto_single_good_fp_warning":
                _tag = "AUTO, single-channel VEOG warning"
            elif _quality == "advisory_interpolated_veog":
                _tag = "ADVISORY, interpolated VEOG"
            elif _quality == "auto_clean_heog_pair":
                _tag = "AUTO, clean HEOG pair"
            else:
                _tag = "ADVISORY, interpolated HEOG pair"

            print(f"  {_proxy_name} [{_tag}]: detected ICs {_p_inds}")
            _print_top_abs_scores(_proxy_name, _p_scores)

            # Save full per-proxy detection record for JSON and compact summary
            _top_recs = _get_top_abs_score_records(_p_scores, top_n=10)
            eog_detections_per_proxy[_proxy_name] = {
                "detected_ics": _p_inds,
                "quality": _quality,
                "use_for_auto_eog": bool(_use_auto),
                "channels": list(_px["channels"]),
                "reason": _px["reason"],
            }
            eog_scores_summary_per_proxy[_proxy_name] = {
                "detected_ics": _p_inds,
                "quality": _quality,
                "use_for_auto_eog": bool(_use_auto),
                "channels": list(_px["channels"]),
                "reason": _px["reason"],
                "top_abs_scores": _top_recs,
            }

            if _proxy_name.startswith('VEOG') and _p_scores is not None:
                eog_scores = _p_scores   # keep for summary

            if _use_auto:
                eog_inds = sorted(set(eog_inds) | set(_p_inds))
            else:
                eog_advisory[_proxy_name] = _p_inds
                if _p_inds:
                    print(f"  NOTE: {_proxy_name} detections {_p_inds} "
                          f"were NOT added to automatic EOG exclusions.")

    # ---- e) Detect muscle artefact components — keep top 15 by score ----
    muscle_inds       = []
    muscle_inds_all   = []   # full list before top-15 cap
    muscle_scores     = None
    muscle_scores_by_ic = {}  # {str(ic_idx): score} for JSON
    muscle_cap_applied  = False
    try:
        _muscle_detected, muscle_scores = ica.find_bads_muscle(raw_ica)
        muscle_inds_all = sorted(set(int(i) for i in _muscle_detected))
        _score_arr_m = np.asarray(muscle_scores, dtype=float).ravel()
        muscle_scores_by_ic = {
            str(int(i)): float(_score_arr_m[int(i)])
            for i in muscle_inds_all
            if int(i) < _score_arr_m.size and np.isfinite(_score_arr_m[int(i)])
        }
        print(f"  Muscle: {len(muscle_inds_all)} IC(s) detected before cap: {muscle_inds_all}")
        if len(muscle_inds_all) > 15:
            muscle_cap_applied = True
            muscle_inds = sorted(
                sorted(muscle_inds_all, key=lambda i: _score_arr_m[i], reverse=True)[:15]
            )
            print(f"  Muscle top-15 cap applied: True  |  kept: {muscle_inds}")
        else:
            muscle_inds = list(muscle_inds_all)
            print(f"  Muscle top-15 cap applied: False  |  kept: {muscle_inds}")
    except Exception as exc:
        print(f"  Warning: muscle artefact detection failed — {exc}")

    # ---- f) Combine artifact ICs and print summary ----
    artifact_inds = sorted(set(ecg_inds + eog_inds + muscle_inds))

    # Flatten advisory EOG ICs (union across all advisory proxies)
    advisory_eog_inds = sorted(set().union(*eog_advisory.values())) if eog_advisory else []

    print("\n" + "─" * 60)
    print("  ICA ARTIFACT DETECTION SUMMARY")
    print("─" * 60)
    print(f"  ECG    ICs (auto):          {ecg_inds if ecg_inds else '[]'}")
    print(f"  EOG    ICs (auto):          {eog_inds if eog_inds else '[]'}")
    if advisory_eog_inds:
        print(f"  EOG    ICs (advisory, NOT auto-excluded): {advisory_eog_inds}")
        print("    (per-proxy scores were printed above during detection)")
        for _pname, _pinds in eog_advisory.items():
            if _pinds:
                print(f"    {_pname}: {_pinds}")
    elif eog_advisory:
        print("  EOG    ICs (advisory):      [] — advisory proxies evaluated but no ICs detected")
    else:
        print("  EOG    ICs (advisory):      [] (no advisory proxies)")
    print(f"  Muscle ICs (auto):          {muscle_inds if muscle_inds else '[]'}")
    if muscle_cap_applied:
        print(f"  Muscle ICs (all before cap): {muscle_inds_all}")
    print("─" * 60)
    print(f"  Combined artifact ICs:      {artifact_inds if artifact_inds else '[]'}")
    print("─" * 60)
    _print_top_scores("ECG", ecg_inds, ecg_scores)
    _print_top_scores("Muscle", muscle_inds, muscle_scores, top_n=15)

    # Compact EOG score summary (Change 9)
    if eog_scores_summary_per_proxy:
        print("\n  EOG score summary by proxy:")
        for _pname, _prec in eog_scores_summary_per_proxy.items():
            _ptag = _quality_tag.get(_prec["quality"], _prec["quality"])
            print(f"    {_pname} [{_ptag}]")
            print(f"      channels: {_prec['channels']}")
            print(f"      detected ICs: {_prec['detected_ics']}")
            if _prec["top_abs_scores"]:
                _sc_str = ", ".join(
                    f"IC{r['ic']}={r['score']:+.4f}"
                    for r in _prec["top_abs_scores"][:10]
                )
                print(f"      top abs scores: {_sc_str}")
            if not _prec["use_for_auto_eog"]:
                print("      NOTE: advisory only; not auto-excluded")

    # ---- g) Save stimulus-locked ICA property plots + JSON + open source-trace GUIs ----
    try:
        all_ic_inds = list(range(int(ica.n_components_)))
        artifact_set = set(artifact_inds)
        brain_inds = [idx for idx in all_ic_inds if idx not in artifact_set]

        if ica_qc_dir is None:
            ica_qc_dir = Path.cwd() / "ica_qc_outputs"
        else:
            ica_qc_dir = Path(ica_qc_dir)

        properties_root  = ica_qc_dir / "stimulus_locked_properties"
        artifact_dir     = properties_root / "artifact_ics"
        brain_dir        = properties_root / "brain_ics"
        advisory_eog_dir = properties_root / "advisory_eog_not_auto_excluded"
        ica_qc_dir.mkdir(parents=True, exist_ok=True)

        save_artifact_property_images  = ica_qc_property_mode in ("full", "artifact_advisory")
        save_brain_property_images     = ica_qc_property_mode == "full"
        save_advisory_property_images  = ica_qc_property_mode in ("full", "artifact_advisory")
        need_stim_epochs = (
            save_artifact_property_images
            or save_brain_property_images
            or (save_advisory_property_images and bool(advisory_eog_inds))
        )

        print(f"\n  ICA QC property plot mode: {ica_qc_property_mode}")
        stim_epochs = None
        if need_stim_epochs:
            stim_epochs = make_stimulus_locked_ica_epochs(
                raw_ica, event_desc='stimulus', tmin=0.0, tmax=2.0,
            )
        else:
            print("  Skipping all ICA QC property image saving (ica_qc_property_mode='none').")

        if save_artifact_property_images:
            print("  Saving auto-artifact IC property plots.")
            save_stimulus_locked_ica_property_plots(
                ica=ica, stim_epochs=stim_epochs, ic_inds=artifact_inds,
                out_dir=artifact_dir, group_name="artifact",
                tmin=0.0, tmax=2.0, dpi=150,
            )
        else:
            print("  Skipping auto-artifact IC property plots.")

        if save_brain_property_images:
            print("  Saving brain/non-artifact IC property plots.")
            save_stimulus_locked_ica_property_plots(
                ica=ica, stim_epochs=stim_epochs, ic_inds=brain_inds,
                out_dir=brain_dir, group_name="brain",
                tmin=0.0, tmax=2.0, dpi=150,
            )
        else:
            print("  Skipping brain/non-artifact IC property plots.")

        if save_advisory_property_images and advisory_eog_inds:
            print("  Saving advisory EOG IC property plots.")
            save_stimulus_locked_ica_property_plots(
                ica=ica, stim_epochs=stim_epochs, ic_inds=advisory_eog_inds,
                out_dir=advisory_eog_dir, group_name="advisory_eog",
                tmin=0.0, tmax=2.0, dpi=150,
            )
        elif advisory_eog_inds:
            print("  Skipping advisory EOG IC property plots.")

        if need_stim_epochs:
            if save_artifact_property_images:
                print(f"  Artifact IC images:      {artifact_dir}")
            if save_brain_property_images:
                print(f"  Brain IC images:         {brain_dir}")
            if save_advisory_property_images and advisory_eog_inds:
                print(f"  Advisory EOG IC images:  {advisory_eog_dir}")
        else:
            print("  ICA QC property PNG saving skipped by selected mode.")

        # Build proxy metadata list for JSON
        _proxy_details = [
            {
                "name": _px["name"],
                "quality": _px["quality"],
                "use_for_auto_eog": _px["use_for_auto_eog"],
                "channels": _px["channels"],
                "reason": _px["reason"],
            }
            for _px in _proxies
        ]

        summary_path = ica_qc_dir / "ica_qc_component_groups.json"
        summary_payload = {
            "artifact_ics": artifact_inds,
            "brain_ics": brain_inds,
            "ecg_artifact_ics": ecg_inds,
            "eog_artifact_ics": eog_inds,
            "eog_advisory_ics": {k: v for k, v in eog_advisory.items()},
            "eog_detections_per_proxy": eog_detections_per_proxy,
            "eog_scores_summary_per_proxy": eog_scores_summary_per_proxy,
            "muscle_artifact_ics": muscle_inds,
            "muscle_artifact_ics_all_before_cap": muscle_inds_all,
            "muscle_artifact_ics_kept_after_cap": muscle_inds,
            "muscle_top15_cap_applied": bool(muscle_cap_applied),
            "muscle_scores_by_ic": muscle_scores_by_ic,
            "stimulus_locked_epoch_window_seconds": [0.0, 2.0],
            "ica_qc_property_mode": ica_qc_property_mode,
            "save_artifact_property_images": bool(save_artifact_property_images),
            "save_brain_property_images": bool(save_brain_property_images),
            "save_advisory_property_images": bool(save_advisory_property_images),
            "artifact_properties_dir": str(artifact_dir) if save_artifact_property_images else None,
            "brain_properties_dir": str(brain_dir) if save_brain_property_images else None,
            "advisory_eog_properties_dir": (
                str(advisory_eog_dir)
                if (save_advisory_property_images and advisory_eog_inds)
                else None
            ),
            "eog_proxy_details": _proxy_details,
            "ica_max_iter": int(ICA_MAX_ITER),
            "ica_fit_sfreq_target": float(ICA_FIT_SFREQ),
            "ica_fit_sfreq_actual": float(raw_ica.info["sfreq"]),
            "main_raw_sfreq": float(raw.info["sfreq"]),
            "ica_fit_was_downsampled": bool(raw_ica.info["sfreq"] < raw.info["sfreq"]),
            "auto_batch_mode": bool(AUTO_BATCH_MODE),
            "ica_exclusion_decision_mode": (
                "auto_accept_all_auto_detected_artifact_ics"
                if (AUTO_BATCH_MODE and AUTO_BATCH_ACCEPT_ICA_AUTO_EXCLUSIONS)
                else "manual_terminal_confirmation"
            ),
            "ica_converged": bool(ica_converged),
            "ica_convergence_warnings": ica_convergence_warnings,
            "ica_fit_warnings": ica_fit_warning_records,
            "auto_batch_fail_on_ica_nonconvergence": bool(AUTO_BATCH_FAIL_ON_ICA_NONCONVERGENCE),
        }
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary_payload, f, indent=2)
        print(f"  Component group summary: {summary_path}")

        if AUTO_BATCH_MODE:
            print("  AUTO-BATCH: skipping ICA source-trace GUI windows.")
        else:
            # Open source-trace GUIs immediately (no pause before first one).
            print("\n  Opening interactive source traces for brain/non-auto-artifact ICs first...")
            if brain_inds:
                ica.plot_sources(raw_ica, picks=brain_inds, show=True)
                plt.show(block=False)
                plt.pause(0.1)
                input(
                    "Inspect the brain/non-auto-artifact IC source traces, then return here "
                    "and press Enter to open artifact IC source traces... "
                )
            else:
                print("  No brain/non-auto-artifact IC source traces to plot.")

            if artifact_inds:
                print("  Opening interactive source traces for auto artifact ICs second...")
                ica.plot_sources(raw_ica, picks=artifact_inds, show=True)
                plt.show(block=False)
                plt.pause(0.1)
                input(
                    "Inspect the artifact IC source traces, then return here "
                    "and press Enter to confirm or override the artifact exclusions... "
                )
            else:
                print("  No artifact IC source traces to plot.")
                input(
                    "No artifact source-trace GUI was opened. Return here and "
                    "press Enter to confirm or override the artifact exclusions... "
                )

    except Exception as exc:
        plt.close('all')
        raise RuntimeError(
            f"Mandatory ICA QC step failed; aborting file. Details: {exc}"
        ) from exc

    # ---- h) Confirm auto-exclusion of all artifact ICs, or fall back to manual selection ----
    n_components_fitted = int(ica.n_components_)

    # Re-print advisory EOG status at decision time — only if ICs were actually detected.
    if advisory_eog_inds:
        print("\n  ── Advisory EOG detections (NOT in auto-exclusion list) ──")
        for _pname, _pinds in eog_advisory.items():
            if _pinds:
                print(f"    {_pname}: {_pinds}")
        print("  These ICs were detected by proxies built from interpolated channels.")
        print("  You may add them manually below if you consider them artifactual.")
    elif eog_advisory:
        print("\n  Advisory EOG proxies were evaluated, but no advisory ICs were detected.")

    print(f"\n  Artifact ICs to exclude ({len(artifact_inds)}): {artifact_inds}")
    if AUTO_BATCH_MODE and AUTO_BATCH_ACCEPT_ICA_AUTO_EXCLUSIONS:
        print(
            f"  AUTO-BATCH: automatically accepting all auto-detected artifact ICs "
            f"({len(artifact_inds)}): {artifact_inds}"
        )
        manual_exclude = list(artifact_inds)
    else:
        while True:
            confirm = input(
                f"Automatically exclude all {len(artifact_inds)} artifact ICs? [Y/n]: "
            ).strip().lower()
            if confirm in ('', 'y', 'yes'):
                manual_exclude = artifact_inds
                print("  Auto-exclusion confirmed.")
                break
            if confirm in ('n', 'no'):
                manual_exclude = prompt_manual_ica_exclude(
                    artifact_inds, n_components_fitted, eog_advisory=eog_advisory
                )
                break
            print("  Please enter Y/yes or N/no.")

    # Close all open figures before finalizing exclusion list.
    # MNE's source-browser GUI can write back to ica.exclude when its window is
    # closed; reassigning AFTER plt.close('all') prevents that silent overwrite.
    plt.close('all')
    ica.exclude = list(manual_exclude)
    print(f"  Final ICA exclusions ({len(ica.exclude)}): {ica.exclude}")

    exclude_to_apply = list(ica.exclude)
    if len(manual_exclude) > 0 and len(exclude_to_apply) == 0:
        raise RuntimeError(
            "BUG: manual_exclude is non-empty but exclude_to_apply is empty "
            "immediately before ICA apply."
        )

    # ica.apply modifies only the EEG channels that ICA was fit on;
    # ECG / GSR / Respiration channels are left untouched.
    # ICA was fitted on the downsampled copy but is applied to the original full-rate raw.
    print("  Applying ICA solution to original full-rate task-only Raw.")
    print("DEBUG — ica.exclude immediately before apply:", ica.exclude)
    ica.apply(raw, exclude=exclude_to_apply)
    print(
        "  ICA solution was fitted on downsampled ICA copy, "
        "but applied to the original full-rate main raw."
    )

    ica_fit_info = {
        "ica_converged": bool(ica_converged),
        "ica_convergence_warnings": ica_convergence_warnings,
        "ica_fit_warnings": ica_fit_warning_records,
        "ica_max_iter": int(ICA_MAX_ITER),
        "ica_fit_sfreq_target": float(ICA_FIT_SFREQ),
        "ica_fit_sfreq_actual": float(raw_ica.info["sfreq"]),
        "main_raw_sfreq": float(raw.info["sfreq"]),
        "ica_fit_was_downsampled": bool(raw_ica.info["sfreq"] < raw.info["sfreq"]),
    }
    return ica, expected_rank, computed_rank_val, n_interpolated, ica_fit_info


# ============================================================================
# 10. INTERPOLATE BAD CHANNELS (before ICA)
# ============================================================================
def interpolate_bad_channels(raw, bad_channels):
    """Interpolate previously marked bad EEG channels (spherical spline).

    Called BEFORE ICA in this pipeline. raw.info['bads'] is set to the
    original bad list, interpolation is applied, then raw.info['bads'] is
    cleared so ICA can use the interpolated channels.
    """
    if not bad_channels:
        print("  No bad channels to interpolate")
        return

    raw.info['bads'] = list(bad_channels)
    print(f"  Interpolating {len(bad_channels)} channel(s): {bad_channels}")
    raw.interpolate_bads(reset_bads=True)
    print("  Interpolation done; raw.info['bads'] cleared")


# ============================================================================
# 11. AVERAGE REFERENCE (before ICA)
# ============================================================================
def apply_average_reference(raw):
    """Apply average EEG re-reference directly (not as a projection).

    In this pipeline, average reference is applied BEFORE ICA.
    """
    raw.set_eeg_reference("average", projection=False)
    print("  Average EEG reference applied")


# ============================================================================
# ANNOTATION → PLOT-TIME CONVERSION
# ============================================================================
def get_annotation_plot_times(raw_obj):
    """Convert raw_obj annotations to zero-based plot-time coordinates.

    raw_obj.get_data() always returns a zero-based time vector (times[0] = 0),
    but raw_obj.annotations.onset may be stored in the original recording's
    absolute time frame (offset by raw_obj.first_samp / sfreq).

    This helper uses mne.events_from_annotations so that sample indices are
    correctly offset by raw_obj.first_samp, and then converts to seconds with:
        t_plot = (event_sample - raw_obj.first_samp) / sfreq

    Returns
    -------
    boundary_times : list of float
        Zero-based plot times (s) for annotations whose description contains
        'boundary' (case-insensitive).
    trigger_times : dict {str -> list of float}
        Zero-based plot times (s) per non-boundary annotation label.
    """
    sfreq  = raw_obj.info['sfreq']
    t_max  = raw_obj.n_times / sfreq
    tol    = 1.0 / sfreq            # one-sample tolerance for edge events

    boundary_times = []
    trigger_times  = {}

    try:
        events, event_id = mne.events_from_annotations(
            raw_obj, regexp=None, verbose=False
        )
    except Exception:
        events   = np.zeros((0, 3), dtype=int)
        event_id = {}

    if events.size > 0:
        id_to_desc = {v: k for k, v in event_id.items()}
        for sample, _, ev_id in events:
            t_plot = (int(sample) - raw_obj.first_samp) / sfreq
            if not (-tol <= t_plot <= t_max + tol):
                continue
            t_plot = float(np.clip(t_plot, 0.0, t_max))
            desc = id_to_desc.get(int(ev_id), '')
            if 'boundary' in desc.lower():
                boundary_times.append(t_plot)
            else:
                trigger_times.setdefault(desc, []).append(t_plot)

    return boundary_times, trigger_times


# ============================================================================
# PREPROCESSING COMPARISON PLOTS
# ============================================================================
# ============================================================================
# BAD-SEGMENT DETECTION HELPERS
# ============================================================================
def _mask_to_annotations(
    bad_mask,
    sfreq,
    description,
    min_duration_sec=0.10,
    pad_sec=0.25,
    merge_gap_sec=0.10,
    t_max_sec=None,
):
    """Convert a boolean sample mask into MNE bad annotations.

    Onsets are zero-based relative to the start of the task-only Raw object.
    This function does not modify data.
    """
    bad_mask = np.asarray(bad_mask, dtype=bool).ravel()
    if bad_mask.size == 0 or not np.any(bad_mask):
        return mne.Annotations([], [], [], orig_time=None)

    n = bad_mask.size
    if t_max_sec is None:
        t_max_sec = n / float(sfreq)

    padded = np.concatenate([[False], bad_mask, [False]])
    changes = np.diff(padded.astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    intervals = []
    for s, e in zip(starts, ends):
        onset = s / float(sfreq)
        offset = e / float(sfreq)
        onset = max(0.0, onset - pad_sec)
        offset = min(float(t_max_sec), offset + pad_sec)
        if offset <= onset:
            continue
        if (offset - onset) < min_duration_sec:
            continue
        intervals.append((onset, offset))

    if not intervals:
        return mne.Annotations([], [], [], orig_time=None)

    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [intervals[0]]
    for onset, offset in intervals[1:]:
        prev_onset, prev_offset = merged[-1]
        if onset <= prev_offset + merge_gap_sec:
            merged[-1] = (prev_onset, max(prev_offset, offset))
        else:
            merged.append((onset, offset))

    onsets = [float(a) for a, b in merged]
    durations = [float(b - a) for a, b in merged]
    descriptions = [description] * len(onsets)

    return mne.Annotations(
        onset=onsets,
        duration=durations,
        description=descriptions,
        orig_time=None,
    )


def _combine_annotations(annotation_list):
    """Combine multiple MNE Annotations objects into one object with orig_time=None."""
    onsets = []
    durations = []
    descriptions = []

    for ann in annotation_list:
        if ann is None or len(ann) == 0:
            continue
        onsets.extend([float(x) for x in ann.onset])
        durations.extend([float(x) for x in ann.duration])
        descriptions.extend([str(x) for x in ann.description])

    if not onsets:
        return mne.Annotations([], [], [], orig_time=None)

    order = np.argsort(onsets)
    onsets = [onsets[i] for i in order]
    durations = [durations[i] for i in order]
    descriptions = [descriptions[i] for i in order]

    return mne.Annotations(
        onset=onsets,
        duration=durations,
        description=descriptions,
        orig_time=None,
    )


def _rename_annotations_description(annotations, new_description):
    """Return copy of annotations with all descriptions replaced."""
    if annotations is None or len(annotations) == 0:
        return mne.Annotations([], [], [], orig_time=None)

    return mne.Annotations(
        onset=[float(x) for x in annotations.onset],
        duration=[float(x) for x in annotations.duration],
        description=[new_description] * len(annotations),
        orig_time=None,
    )


def _annotations_to_zero_based_task_time(annotations, raw_ref, new_description):
    """Convert annotations to zero-based task-only time coordinates.

    Parameters
    ----------
    annotations : mne.Annotations
        Annotations returned by an MNE detector such as annotate_muscle_zscore.
        Their onsets may be expressed in the Raw object's original time frame.
    raw_ref : mne.io.Raw
        The task-only Raw object on which the detector was run.
    new_description : str
        Description to assign to all returned annotations.

    Returns
    -------
    mne.Annotations
        Annotations with orig_time=None and onsets in zero-based task-only seconds.

    Notes
    -----
    This function is needed because downstream code assumes badseg_annotations
    are zero-based relative to the task-only Raw. Later, preprocess_file(...)
    re-anchors them to raw_task's orig_time before attaching them to raw_task.
    """
    if annotations is None or len(annotations) == 0:
        return mne.Annotations([], [], [], orig_time=None)

    sfreq = float(raw_ref.info["sfreq"])
    t_max = raw_ref.n_times / sfreq

    # raw_ref.first_time is the safest MNE representation of the first sample
    # time in seconds. Fallback to first_samp / sfreq if needed.
    try:
        first_time = float(raw_ref.first_time)
    except Exception:
        first_time = float(raw_ref.first_samp) / sfreq

    onsets = []
    durations = []
    descriptions = []

    for onset, duration in zip(annotations.onset, annotations.duration):
        onset = float(onset)
        duration = float(duration)
        if duration <= 0:
            continue

        # Candidate A: annotation onset already zero-based.
        cand_zero = onset

        # Candidate B: annotation onset is in raw time and must be shifted by
        # raw_ref.first_time.
        cand_shifted = onset - first_time

        def _overlap_len(start):
            end = start + duration
            return max(0.0, min(end, t_max) - max(start, 0.0))

        overlap_zero = _overlap_len(cand_zero)
        overlap_shifted = _overlap_len(cand_shifted)

        # Choose the coordinate system that gives the larger valid overlap with
        # the task-only Raw duration.
        if overlap_shifted > overlap_zero:
            onset_zero = cand_shifted
        else:
            onset_zero = cand_zero

        start = max(0.0, onset_zero)
        end = min(t_max, onset_zero + duration)

        if end > start:
            onsets.append(float(start))
            durations.append(float(end - start))
            descriptions.append(str(new_description))

    if not onsets:
        return mne.Annotations([], [], [], orig_time=None)

    return mne.Annotations(
        onset=onsets,
        duration=durations,
        description=descriptions,
        orig_time=None,
    )


def _annotation_union_duration_sec(annotations, description_prefix="bad"):
    """Compute total duration of annotation intervals after merging overlaps.

    This avoids double-counting when different bad-segment detectors mark the
    same time span with overlapping annotations.
    """
    if annotations is None or len(annotations) == 0:
        return 0.0, []

    intervals = []
    for onset, duration, desc in zip(
        annotations.onset,
        annotations.duration,
        annotations.description,
    ):
        if description_prefix is not None:
            if not str(desc).lower().startswith(str(description_prefix).lower()):
                continue

        start = float(onset)
        end = float(onset) + float(duration)
        if end > start:
            intervals.append((start, end))

    if not intervals:
        return 0.0, []

    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [intervals[0]]

    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    total = float(sum(end - start for start, end in merged))
    return total, merged


def detect_bad_eeg_segments_for_ica(raw_task_highfreq, out_dir=None, stem=None):
    """Detect huge transient EEG artifacts and return bad annotations.

    This function is designed for a task-only Raw copy created BEFORE the main
    40 Hz EEG low-pass. It detects:
      1. high-frequency muscle bursts using MNE annotate_muscle_zscore
      2. broadband multi-channel bursts using robust channel-wise z-scores

    It does not modify the input raw object.
    It does not delete samples.
    It returns annotations whose descriptions start with "bad".
    """
    if not BADSEG_ENABLE:
        print("  Bad-segment detection disabled.")
        return mne.Annotations([], [], [], orig_time=None), {
            "enabled": False,
            "n_annotations": 0,
            "total_bad_duration_sec": 0.0,
        }

    print("  Detecting bad EEG time segments for ICA rejection...")

    eeg_chs = _get_channels_by_type(raw_task_highfreq, "eeg")
    if not eeg_chs:
        print("  No EEG channels found for bad-segment detection.")
        return mne.Annotations([], [], [], orig_time=None), {
            "enabled": True,
            "reason": "no_eeg_channels",
            "n_annotations": 0,
            "total_bad_duration_sec": 0.0,
        }

    sfreq = float(raw_task_highfreq.info["sfreq"])
    t_max_sec = raw_task_highfreq.n_times / sfreq

    annots = []
    qc = {
        "enabled": True,
        "sfreq": sfreq,
        "n_times": int(raw_task_highfreq.n_times),
        "duration_sec": float(t_max_sec),
        "muscle_z_threshold": float(BADSEG_MUSCLE_Z_THRESHOLD),
        "muscle_filter_freq": list(BADSEG_MUSCLE_FILTER_FREQ),
        "robust_z_threshold": float(BADSEG_ROBUST_Z_THRESHOLD),
        "min_bad_channel_fraction": float(BADSEG_MIN_BAD_CHANNEL_FRACTION),
        "min_duration_sec": float(BADSEG_MIN_DURATION_SEC),
        "pad_sec": float(BADSEG_PAD_SEC),
        "merge_gap_sec": float(BADSEG_MERGE_GAP_SEC),
    }

    # ------------------------------------------------------------------
    # 1) High-frequency muscle annotation using MNE.
    # ------------------------------------------------------------------
    muscle_annotations = mne.Annotations([], [], [], orig_time=None)
    muscle_scores = None

    nyquist = sfreq / 2.0
    if nyquist <= BADSEG_MUSCLE_FILTER_FREQ[1]:
        print(
            f"  Skipping high-frequency muscle detector: "
            f"Nyquist={nyquist:.1f} Hz is too low for "
            f"{BADSEG_MUSCLE_FILTER_FREQ} Hz."
        )
        qc["muscle_detector_skipped"] = True
        qc["muscle_detector_skip_reason"] = "nyquist_too_low"
    else:
        try:
            raw_muscle = raw_task_highfreq.copy().pick("eeg")
            muscle_annotations, muscle_scores = annotate_muscle_zscore(
                raw_muscle,
                threshold=BADSEG_MUSCLE_Z_THRESHOLD,
                ch_type="eeg",
                min_length_good=BADSEG_MUSCLE_MIN_LENGTH_GOOD,
                filter_freq=BADSEG_MUSCLE_FILTER_FREQ,
            )

            muscle_annotations = _annotations_to_zero_based_task_time(
                muscle_annotations,
                raw_muscle,
                "bad_muscle_zscore",
            )
            annots.append(muscle_annotations)

            if len(muscle_annotations):
                _muscle_min_onset = float(np.min(muscle_annotations.onset))
                _muscle_max_end = float(
                    np.max(muscle_annotations.onset + muscle_annotations.duration)
                )
                print(
                    f"  Muscle-zscore annotations converted to zero-based task time: "
                    f"onset range {_muscle_min_onset:.3f}–{_muscle_max_end:.3f} s "
                    f"within task duration {t_max_sec:.3f} s"
                )

            if muscle_scores is not None:
                score_arr = np.asarray(muscle_scores, dtype=float).ravel()
                qc["muscle_score_max"] = float(np.nanmax(score_arr)) if score_arr.size else None
                qc["muscle_score_median"] = float(np.nanmedian(score_arr)) if score_arr.size else None

            qc["muscle_n_annotations"] = int(len(muscle_annotations))
            qc["muscle_total_duration_sec"] = (
                float(np.sum(muscle_annotations.duration))
                if len(muscle_annotations)
                else 0.0
            )

            print(
                f"  Muscle-zscore bad segments: {len(muscle_annotations)} "
                f"segment(s), total {qc['muscle_total_duration_sec']:.2f} s"
            )
        except Exception as exc:
            print(f"  Warning: high-frequency muscle bad-segment detection failed — {exc}")
            qc["muscle_detector_failed"] = True
            qc["muscle_detector_error"] = str(exc)

    # ------------------------------------------------------------------
    # 2) Broadband robust burst detector.
    # ------------------------------------------------------------------
    broad_annotations = mne.Annotations([], [], [], orig_time=None)

    try:
        raw_broad = raw_task_highfreq.copy().pick("eeg")

        h_freq = min(BADSEG_BROADBAND_H_FREQ, nyquist - 1.0)
        if h_freq <= BADSEG_BROADBAND_L_FREQ:
            raise RuntimeError(
                f"Cannot run broadband detector: h_freq={h_freq} <= "
                f"l_freq={BADSEG_BROADBAND_L_FREQ}"
            )

        raw_broad.filter(
            l_freq=BADSEG_BROADBAND_L_FREQ,
            h_freq=h_freq,
            picks="eeg",
            **FIR_KW,
        )

        data = raw_broad.get_data(picks="eeg")

        med = np.nanmedian(data, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(data - med), axis=1, keepdims=True)

        robust_scale = 1.4826 * mad
        robust_scale[robust_scale < 1e-15] = np.nan

        robust_z = np.abs((data - med) / robust_scale)

        channel_extreme = robust_z > BADSEG_ROBUST_Z_THRESHOLD
        bad_channel_fraction = np.nanmean(channel_extreme, axis=0)

        bad_mask = bad_channel_fraction >= BADSEG_MIN_BAD_CHANNEL_FRACTION

        broad_annotations = _mask_to_annotations(
            bad_mask,
            sfreq=sfreq,
            description="bad_broadband_eeg_burst",
            min_duration_sec=BADSEG_MIN_DURATION_SEC,
            pad_sec=BADSEG_PAD_SEC,
            merge_gap_sec=BADSEG_MERGE_GAP_SEC,
            t_max_sec=t_max_sec,
        )
        annots.append(broad_annotations)

        qc["broadband_n_annotations"] = int(len(broad_annotations))
        qc["broadband_total_duration_sec"] = (
            float(np.sum(broad_annotations.duration))
            if len(broad_annotations)
            else 0.0
        )
        qc["broadband_bad_channel_fraction_max"] = float(np.nanmax(bad_channel_fraction))
        qc["broadband_bad_channel_fraction_median"] = float(np.nanmedian(bad_channel_fraction))
        qc["broadband_detector_h_freq_used"] = float(h_freq)

        print(
            f"  Broadband robust-z bad segments: {len(broad_annotations)} "
            f"segment(s), total {qc['broadband_total_duration_sec']:.2f} s"
        )
    except Exception as exc:
        print(f"  Warning: broadband bad-segment detection failed — {exc}")
        qc["broadband_detector_failed"] = True
        qc["broadband_detector_error"] = str(exc)

    combined = _combine_annotations(annots)

    sum_unmerged_bad_duration = float(np.sum(combined.duration)) if len(combined) else 0.0
    union_bad_duration, union_bad_intervals = _annotation_union_duration_sec(
        combined,
        description_prefix="bad",
    )
    bad_fraction = union_bad_duration / t_max_sec if t_max_sec > 0 else 0.0

    qc["n_annotations"] = int(len(combined))
    qc["total_bad_duration_sec"] = float(union_bad_duration)
    qc["total_bad_duration_sec_union"] = float(union_bad_duration)
    qc["total_bad_duration_sec_sum_unmerged"] = float(sum_unmerged_bad_duration)
    qc["bad_duration_fraction"] = float(bad_fraction)
    qc["n_bad_union_intervals"] = int(len(union_bad_intervals))
    qc["bad_union_intervals_sec"] = [
        {"onset": float(start), "duration": float(end - start)}
        for start, end in union_bad_intervals
    ]
    qc["descriptions"] = (
        sorted(set(str(x) for x in combined.description))
        if len(combined)
        else []
    )

    print(
        f"  Combined bad EEG annotations: {len(combined)} annotation(s), "
        f"{len(union_bad_intervals)} merged bad interval(s), "
        f"union duration {union_bad_duration:.2f} s "
        f"({100.0 * bad_fraction:.2f}% of task-only data)"
    )
    if abs(sum_unmerged_bad_duration - union_bad_duration) > 1e-6:
        print(
            f"  Note: unmerged bad-annotation duration sum was "
            f"{sum_unmerged_bad_duration:.2f} s; overlaps were not double-counted "
            f"in the union duration."
        )

    if bad_fraction > BADSEG_WARN_IF_BAD_FRACTION_ABOVE:
        print(
            "  WARNING: A large fraction of task-only EEG was marked bad "
            f"({100.0 * bad_fraction:.2f}%). Inspect this file carefully."
        )

    if out_dir is not None and stem is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        annot_tsv = out_dir / f"{stem}_desc-badsegments_annotations.tsv"
        summary_json = out_dir / f"{stem}_desc-badsegments_summary.json"

        if len(combined):
            df = pd.DataFrame({
                "onset_sec_taskonly": [float(x) for x in combined.onset],
                "duration_sec": [float(x) for x in combined.duration],
                "description": [str(x) for x in combined.description],
            })
        else:
            df = pd.DataFrame(
                columns=["onset_sec_taskonly", "duration_sec", "description"]
            )

        df.to_csv(annot_tsv, sep="\t", index=False)

        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(qc, f, indent=2)

        print(f"  Bad-segment annotations saved: {annot_tsv}")
        print(f"  Bad-segment summary saved:     {summary_json}")

        qc["annotations_tsv"] = str(annot_tsv)
        qc["summary_json"] = str(summary_json)

    return combined, qc


def _plot_preprocessing_comparison(
        sfreq, step,
        ecg_before, ecg_after, ecg_name,
        gsr_before, gsr_after, gsr_name,
        resp_before, resp_after, resp_name,
        eeg_before, eeg_before_names,
        eeg_after,  eeg_after_names,
        out_dir, stem,
        boundary_times_after=None,
        trigger_times_after=None,
        bad_annotation_spans=None):
    """Show and save before-vs-after preprocessing comparison plots.

    Physiological signals: 3 figures, each with 2 subplots (before / after).
    EEG: 2 separate figures — all channels stacked, before and after.
    All figures are shown interactively (non-blocking) then saved as PNG.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_sfreq = sfreq / step  # effective sample rate of the pre-downsampled data

    def make_t(n):
        return np.arange(n) / eff_sfreq

    # ---- 1-3: Physiological channels ----
    physio = [
        (ecg_before,  ecg_after,  ecg_name,  'ECG',          'ecg'),
        (gsr_before,  gsr_after,  gsr_name,  'GSR',          'gsr'),
        (resp_before, resp_after, resp_name, 'Respiration',   'resp'),
    ]
    for sig_b, sig_a, ch_name, label, tag in physio:
        if sig_b is None and sig_a is None:
            continue

        fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=False)
        fig.suptitle(f"{label} ({ch_name}) — before vs after preprocessing", fontsize=12)

        if sig_b is not None:
            axes[0].plot(make_t(len(sig_b)), sig_b, lw=0.5, color='steelblue')
            axes[0].set_title(f"Before (same task-only intervals, before preprocessing, {len(sig_b) / eff_sfreq:.0f} s)")
        else:
            axes[0].text(0.5, 0.5, 'Not available', ha='center', va='center',
                         transform=axes[0].transAxes, fontsize=12)
            axes[0].set_title("Before — not available")
        axes[0].set_ylabel("Amplitude")
        axes[0].grid(True, alpha=0.3)

        if sig_a is not None:
            axes[1].plot(make_t(len(sig_a)), sig_a, lw=0.5, color='darkorange')
            axes[1].set_title(f"After (same task-only intervals, after preprocessing, {len(sig_a) / eff_sfreq:.0f} s)")
        else:
            axes[1].text(0.5, 0.5, 'Not available', ha='center', va='center',
                         transform=axes[1].transAxes, fontsize=12)
            axes[1].set_title("After — not available")
        axes[1].set_ylabel("Amplitude")
        axes[1].set_xlabel("Time (s)")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        fpath = out_dir / f"{stem}_{tag}_before_after.png"
        fig.savefig(str(fpath), dpi=120, bbox_inches='tight')
        plt.show(block=False)
        print(f"    {label} comparison saved: {fpath}")

    # ---- 4-5: EEG stacked plots ----
    def _stacked_eeg(data, ch_names, title, color, ecg_sig=None, ecg_name=None):
        n_ch = data.shape[0]
        n_rows = n_ch + (1 if ecg_sig is not None else 0)
        t = make_t(data.shape[1])
        ch_stds = np.std(data, axis=1)
        med_std = float(np.median(ch_stds[ch_stds > 0])) if np.any(ch_stds > 0) else 1.0
        offset = 5.0 * med_std if (np.isfinite(med_std) and med_std > 0) else 1.0

        fig, ax = plt.subplots(figsize=(16, max(12, n_rows * 0.28)))
        fig.suptitle(title, fontsize=11)
        for i, (row, name) in enumerate(zip(data, ch_names)):
            ax.plot(t, row + i * offset, lw=0.4, color=color, alpha=0.8)
        tick_pos   = [i * offset for i in range(n_ch)]
        tick_labels = list(ch_names)
        if ecg_sig is not None:
            ecg_std = float(np.std(ecg_sig))
            ecg_norm = ecg_sig / ecg_std * med_std if ecg_std > 0 else ecg_sig
            ax.plot(t, ecg_norm + n_ch * offset, lw=0.6, color='darkgreen', alpha=0.9)
            tick_pos.append(n_ch * offset)
            tick_labels.append(ecg_name or 'ECG')
        ax.set_yticks(tick_pos)
        ax.set_yticklabels(tick_labels, fontsize=5.5)
        ax.set_xlabel("Time (s)")
        ax.set_xlim(t[0], t[-1])
        ax.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()
        return fig

    if eeg_before is not None:
        n_ch = eeg_before.shape[0]
        dur  = eeg_before.shape[1] / eff_sfreq
        fig = _stacked_eeg(eeg_before, eeg_before_names,
                           f"EEG BEFORE preprocessing — {n_ch} channels ({dur:.0f} s, same task-only intervals)",
                           'steelblue')
        fpath = out_dir / f"{stem}_eeg_before.png"
        fig.savefig(str(fpath), dpi=120, bbox_inches='tight')
        plt.show(block=False)
        print(f"    EEG before saved: {fpath}")

    if eeg_after is not None:
        n_ch = eeg_after.shape[0]
        dur  = eeg_after.shape[1] / eff_sfreq
        _suptitle_after = (
            f"EEG AFTER preprocessing — {n_ch} channels "
            f"({dur:.0f} s, same task-only intervals)"
        )
        if bad_annotation_spans:
            _suptitle_after += " — bad segments shaded red"
        fig = _stacked_eeg(eeg_after, eeg_after_names,
                           _suptitle_after,
                           'darkorange',
                           ecg_sig=ecg_after, ecg_name=ecg_name)
        ax = fig.axes[0]
        _bad_span_handle = None
        if bad_annotation_spans:
            x0, x1 = ax.get_xlim()
            _first_span = True
            for span in bad_annotation_spans:
                onset = float(span["onset"])
                offset = onset + float(span["duration"])
                if offset < x0 or onset > x1:
                    continue
                label = "bad segment annotation" if _first_span else None
                patch = ax.axvspan(
                    max(onset, x0),
                    min(offset, x1),
                    alpha=0.20,
                    color="red",
                    label=label,
                    zorder=0,
                )
                if _first_span:
                    _bad_span_handle = patch
                    _first_span = False
        if boundary_times_after:
            for bt in boundary_times_after:
                ax.axvline(bt, color='red', lw=1.0, linestyle='--', alpha=0.7, label='_boundary')
        legend_handles = []
        if _bad_span_handle is not None:
            legend_handles.append(_bad_span_handle)
        if trigger_times_after:
            palette = ['gold', 'deepskyblue', 'magenta', 'lime', 'orange',
                       'orchid', 'turquoise', 'tomato', 'yellowgreen', 'cornflowerblue']
            for idx, (label, onsets) in enumerate(sorted(trigger_times_after.items())):
                clr = palette[idx % len(palette)]
                line = None
                for t_on in onsets:
                    line = ax.axvline(t_on, color=clr, lw=0.6, alpha=0.45)
                if line is not None:
                    line.set_label(label)
                    legend_handles.append(line)
        if legend_handles:
            ax.legend(handles=legend_handles, fontsize=6, loc='upper right',
                      framealpha=0.6, ncol=min(len(legend_handles), 4))
        fpath = out_dir / f"{stem}_eeg_after.png"
        fig.savefig(str(fpath), dpi=120, bbox_inches='tight')
        plt.show(block=False)
        print(f"    EEG after saved: {fpath}")

    plt.pause(0.1)
    input("Inspect the 5 preprocessing comparison plots, then close the windows "
          "and press Enter to finish... ")
    plt.close('all')


# ============================================================================
# FILE-LEVEL PIPELINE
# ============================================================================
def preprocess_file(edf_file_path, output_folder, ica_qc_property_mode="artifact_advisory"):
    """Run the full preprocessing pipeline on one BIDS EDF run.

    Parameters
    ----------
    ica_qc_property_mode : str
        "full" saves artifact + brain/non-artifact + advisory EOG property PNGs.
        "artifact_advisory" saves only artifact + advisory EOG property PNGs.
        "none" skips all ICA property PNGs.
        ICA fitting, JSON summary, and source-trace GUIs are unaffected.

    Saves:
      - <stem>_desc-preprocessed_eeg.fif  (multimodal cleaned Raw)
      - <stem>_desc-preprocessed_ica.fif  (ICA solution)
    """
    valid_ica_qc_modes = {"full", "artifact_advisory", "none"}
    if ica_qc_property_mode not in valid_ica_qc_modes:
        raise ValueError(
            f"Invalid ica_qc_property_mode={ica_qc_property_mode!r}; "
            f"expected one of {sorted(valid_ica_qc_modes)}"
        )

    if AUTO_BATCH_MODE:
        ica_qc_property_mode = AUTO_BATCH_ICA_QC_PROPERTY_MODE
        print(
            f"  AUTO-BATCH: forcing ICA QC property plot mode to "
            f"{ica_qc_property_mode!r}"
        )

    edf_path = Path(edf_file_path)
    filename = edf_path.name
    print(f"\n{'='*70}")
    print(f"Processing: {filename}")
    print(f"{'='*70}")

    try:
        # 1-2. Load EDF run and sidecars, assign names/types from BIDS sidecars
        print("1. Loading EDF run + BIDS sidecars...")
        raw, run_meta, events_df = load_multimodal_raw(edf_path)

        # 3-4. Rename FP -> Fp and set standard 10-20 montage
        print("2. Setting EEG montage (standard 10-20)...")
        set_eeg_montage(raw)

        # 5. Drop A1/A2 — ear references without scalp positions
        print("3. Dropping A1/A2 ear-reference channels...")
        drop_ear_channels(raw)

        # 6. Keep only one good ECG channel and one good GSR channel
        print("4. Selecting best ECG and GSR channels...")
        retained_ecg, _ = select_best_ecg_channel(raw)
        retained_gsr, _ = select_best_gsr_channel(raw)

        # Capture a snapshot of raw BEFORE filtering/extraction, with the same
        # retained channel set.  Used for same-interval before/after comparison plots.
        raw_before_preproc_for_qc = raw.copy()

        # High-frequency copy for bad-segment detection.
        # This must be created BEFORE the main 40 Hz EEG low-pass so that high-frequency
        # muscle activity is still available for annotation-based rejection from ICA.
        raw_for_badseg_detection = raw.copy()

        # 7. Continuous-recording filtering per modality
        print("5. Filtering continuous recording (pre-block extraction)...")
        filter_continuous_raw(raw)

        # 8-10. Task-only block extraction with padding and merging
        try:
            subj = next(p for p in edf_path.parts if p.startswith('sub-'))
            sess = next(p for p in edf_path.parts if p.startswith('ses-'))
        except StopIteration:
            raise ValueError(f"Could not infer sub-/ses- from path: {edf_path}")

        intervals, block_method, task, task_spec = build_keep_intervals(
            events_df, raw, subj, sess, run_meta['stem']
        )
        pad_samp = int(round(2.0 * raw.info['sfreq']))
        n_times = raw.n_times
        padded = []
        for start, end in intervals:
            start = max(0, start - pad_samp)
            end = min(n_times - 1, end + pad_samp)
            padded.append((start, end))

        merged_intervals = merge_intervals(padded)
        if not merged_intervals:
            raise ValueError(f"No valid task intervals after merging for {filename}")

        raw_task = concatenate_intervals(raw, merged_intervals)
        n_intervals_kept = len(merged_intervals)

        # Same-interval before snapshot: extract the same task blocks from the
        # unfiltered/unprocessed copy so before/after plots share a time axis.
        raw_before_preproc_taskonly = concatenate_intervals(
            raw_before_preproc_for_qc.copy(), merged_intervals
        )

        # Same task-only intervals, but from the pre-40-Hz copy, used only for
        # bad-segment detection.
        raw_badseg_taskonly = concatenate_intervals(
            raw_for_badseg_detection.copy(),
            merged_intervals,
        )

        # 11. Detect bad EEG channels on task-only data
        print("6. Detecting bad EEG channels (task-only)...")
        original_bad_channels = detect_bad_eeg_channels(
            raw_task, pre_marked_bad=run_meta['bids_marked_bad']
        )

        # 12. Interpolate bad EEG channels
        print("7. Interpolating bad EEG channels (task-only)...")
        interpolate_bad_channels(raw_task, original_bad_channels)

        # 13. Apply average EEG reference
        print("8. Applying average EEG re-reference (task-only)...")
        apply_average_reference(raw_task)

        # Prepare output folder early so ICA QC images and bad-segment QC can be
        # saved there.
        out_dir = Path(output_folder) / subj / sess / 'eeg'
        out_dir.mkdir(parents=True, exist_ok=True)
        badseg_qc_dir = out_dir / f"{run_meta['stem']}_desc-badsegment_qc"
        ica_qc_dir = out_dir / f"{run_meta['stem']}_desc-ica_qc"

        # 13b. Bad-segment detection on the pre-40-Hz task-only copy.
        print("8b. Detecting bad EEG time segments for ICA rejection...")
        badseg_annotations, badseg_qc = detect_bad_eeg_segments_for_ica(
            raw_badseg_taskonly,
            out_dir=badseg_qc_dir,
            stem=run_meta["stem"],
        )

        # Validate that badseg_annotations are already zero-based task-time
        # before re-anchoring. detect_bad_eeg_segments_for_ica(...) is contracted
        # to return annotations with orig_time=None and onsets in zero-based
        # task-only seconds (for both the muscle-zscore and broadband detectors).
        _task_dur_for_badseg = raw_task.n_times / raw_task.info["sfreq"]
        for _on, _dur, _desc in zip(
            badseg_annotations.onset,
            badseg_annotations.duration,
            badseg_annotations.description,
        ):
            if str(_desc).lower().startswith("bad"):
                if float(_on) < -1e-6 or (float(_on) + float(_dur)) > (_task_dur_for_badseg + 1e-6):
                    print(
                        f"  WARNING: zero-based badseg annotation outside task-only range "
                        f"BEFORE re-anchoring: {_desc}, onset={_on}, duration={_dur}, "
                        f"task_dur={_task_dur_for_badseg}"
                    )

        # detect_bad_eeg_segments_for_ica(...) returns zero-based task-time annotations
        # with orig_time=None. If raw_task has orig_time, re-anchor them before adding.
        # When raw_task.annotations carries the EDF measurement date as orig_time,
        # its onsets are stored as absolute seconds since meas_date. Build/extract
        # a zero-based "task-time" view that we can compare against task duration
        # and use for plotting.
        _badseg_orig_time = raw_task.annotations.orig_time
        _badseg_first_time = (
            raw_task.first_samp / raw_task.info["sfreq"]
            if _badseg_orig_time is not None
            else 0.0
        )

        if len(badseg_annotations) > 0:
            # badseg_annotations were built with orig_time=None and zero-based
            # task-time onsets. Re-anchor to raw_task's orig_time so MNE will
            # concatenate them.
            if _badseg_orig_time is not None:
                badseg_annotations_aligned = mne.Annotations(
                    onset=[
                        float(o) + _badseg_first_time
                        for o in badseg_annotations.onset
                    ],
                    duration=[float(d) for d in badseg_annotations.duration],
                    description=[str(x) for x in badseg_annotations.description],
                    orig_time=_badseg_orig_time,
                )
            else:
                badseg_annotations_aligned = badseg_annotations
            raw_task.set_annotations(
                raw_task.annotations + badseg_annotations_aligned
            )
            print(
                f"  Added {len(badseg_annotations)} bad-segment annotation(s) "
                "to raw_task for ICA reject_by_annotation."
            )
        else:
            print("  No bad EEG time segments detected.")

        _task_dur = raw_task.n_times / raw_task.info["sfreq"]
        for _on, _dur, _desc in zip(
            raw_task.annotations.onset,
            raw_task.annotations.duration,
            raw_task.annotations.description,
        ):
            if str(_desc).lower().startswith("bad"):
                _on_task = float(_on) - _badseg_first_time
                if _on_task < -1e-6 or (_on_task + float(_dur)) > (_task_dur + 1e-6):
                    print(
                        f"  WARNING: bad annotation outside task-only range: "
                        f"{_desc}, onset_task={_on_task}, duration={_dur}, "
                        f"task_dur={_task_dur}"
                    )

        _bad_dur, _bad_union_intervals = _annotation_union_duration_sec(
            badseg_annotations,
            description_prefix="bad",
        )
        _bad_pct = 100.0 * _bad_dur / _task_dur if _task_dur > 0 else 0.0
        print(
            f"  Bad EEG segment annotations before ICA: "
            f"{len(badseg_annotations)} annotation(s), "
            f"{len(_bad_union_intervals)} merged interval(s), "
            f"{_bad_dur:.2f} s union duration "
            f"({_bad_pct:.2f}% of task-only data)."
        )
        print("  ICA fitting will ignore these segments via reject_by_annotation=True.")

        # 14-18. ICA pipeline on task-only data
        print("9. Running ICA pipeline (task-only)...")
        ica, expected_rank, computed_rank, n_interpolated, ica_fit_info = run_ica_pipeline(
            raw_task,
            original_bad_eeg=original_bad_channels,
            retained_ecg=retained_ecg,
            ica_qc_dir=ica_qc_dir,
            ica_qc_property_mode=ica_qc_property_mode,
        )

        # 19. Save
        print("10. Saving...")
        n_eeg = len(mne.pick_types(raw_task.info, eeg=True, exclude=[]))
        n_ecg = len(_get_channels_by_type(raw_task, 'ecg'))
        n_gsr = len(_get_channels_by_type(raw_task, 'gsr'))
        n_resp = len(_get_channels_by_type(raw_task, 'resp'))
        ica_excl = list(getattr(ica, "exclude", []))

        if AUTO_BATCH_MODE:
            ica_decision_text = (
                f"ICA exclusions automatically accepted from auto-detected artifact ICs "
                f"({len(ica_excl)}): {ica_excl}. "
            )
        else:
            ica_decision_text = (
                f"ICA manually reviewed; components excluded "
                f"({len(ica_excl)}): {ica_excl}. "
            )

        ica_convergence_text = (
            "ICA converged. "
            if ica_fit_info.get("ica_converged", False)
            else "WARNING: ICA did not converge; see ICA QC JSON. "
        )

        color_version = task_spec.get('color_version', None)
        color_note = ""
        if task == 'color' and color_version:
            color_note = f"Color version: {color_version}. "

        raw_task.info['description'] = (
            f"Preprocessed BIDS EDF multimodal run. "
            f"Source run: {run_meta['source_run']}. "
            f"Block extraction: {block_method}; intervals kept after merging: "
            f"{n_intervals_kept}. "
            f"ECG retained: {retained_ecg if retained_ecg else 'none'}. "
            f"GSR retained: {retained_gsr if retained_gsr else 'none'}. "
            f"channels.tsv bad channels ({len(run_meta['bids_marked_bad'])}): "
            f"{run_meta['bids_marked_bad'] if run_meta['bids_marked_bad'] else 'none'}. "
            f"Dropped: A1, A2 (ear references, no scalp positions). "
            f"FP1/FP2/FPz renamed to Fp1/Fp2/Fpz (MNE convention). "
            f"Original bad EEG channels detected ({len(original_bad_channels)}): "
            f"{original_bad_channels if original_bad_channels else 'none'}. "
            f"Interpolated EEG channels: {n_interpolated}. "
            f"Average reference applied before ICA. "
            f"ICA expected_rank={expected_rank}, computed_rank={computed_rank}. "
            + ica_decision_text
            + ica_convergence_text
            + f"Filters — EEG: 0.5-40 Hz; ECG: 0.5-40 Hz; "
            f"GSR: low-pass 5 Hz; Resp: low-pass 2 Hz; "
            f"ICA copy EEG high-pass 1 Hz. "
            f"GSR/Resp were not recentered. "
            f"Final padded/merged extraction intervals saved to JSON sidecar. "
            f"{color_note}"
            f"Layout: {n_eeg} EEG, {n_ecg} ECG, {n_gsr} GSR, {n_resp} Resp."
        )

        out_base = run_meta['stem']
        out_path = out_dir / f"{out_base}_desc-preprocessed_eeg.fif"
        raw_task.save(str(out_path), fmt='single', overwrite=True)
        print(f"   ✓ Raw saved:  {out_path}")

        badseg_union_duration_sec, badseg_union_intervals = _annotation_union_duration_sec(
            badseg_annotations,
            description_prefix="bad",
        )
        badseg_sum_unmerged_duration_sec = (
            float(np.sum(badseg_annotations.duration))
            if len(badseg_annotations)
            else 0.0
        )

        intervals_path = out_dir / f"{out_base}_desc-keptintervals_samples.json"
        interval_payload = {
            'source_run': run_meta['source_run'],
            'block_method': block_method,
            'merged_intervals_samples': merged_intervals,
            'pad_seconds': 2.0,
            'sfreq': float(raw.info['sfreq']),
            "bad_segment_detection": badseg_qc,
            "n_bad_segment_annotations": int(len(badseg_annotations)),
            "bad_segment_total_duration_sec": float(badseg_union_duration_sec),
            "bad_segment_total_duration_sec_union": float(badseg_union_duration_sec),
            "bad_segment_total_duration_sec_sum_unmerged": float(badseg_sum_unmerged_duration_sec),
            "bad_segment_n_union_intervals": int(len(badseg_union_intervals)),
            "bad_segment_union_intervals_sec": [
                {"onset": float(start), "duration": float(end - start)}
                for start, end in badseg_union_intervals
            ],
            "bad_segment_descriptions": (
                sorted(set(str(x) for x in badseg_annotations.description))
                if len(badseg_annotations)
                else []
            ),
            "ica_fit_info": ica_fit_info,
            "ica_converged": bool(ica_fit_info.get("ica_converged", False)),
            "ica_convergence_warnings": ica_fit_info.get("ica_convergence_warnings", []),
            "auto_batch_mode": bool(AUTO_BATCH_MODE),
            "auto_batch_accept_ecg_gsr": bool(AUTO_BATCH_ACCEPT_ECG_GSR),
            "auto_batch_accept_ica_auto_exclusions": bool(AUTO_BATCH_ACCEPT_ICA_AUTO_EXCLUSIONS),
            "auto_batch_skip_all_plots": bool(AUTO_BATCH_SKIP_ALL_PLOTS),
            "auto_batch_output_folder_name": AUTO_BATCH_OUTPUT_FOLDER_NAME,
            "auto_batch_fail_on_ica_nonconvergence": bool(AUTO_BATCH_FAIL_ON_ICA_NONCONVERGENCE),
            "ica_exclusion_decision_mode": (
                "auto_accept_all_auto_detected_artifact_ics"
                if AUTO_BATCH_MODE
                else "manual_terminal_confirmation"
            ),
        }
        with open(intervals_path, 'w', encoding='utf-8') as f:
            json.dump(interval_payload, f, indent=2)
        print(f"   ✓ Intervals saved: {intervals_path}")

        ica_path = out_dir / f"{out_base}_desc-preprocessed_ica.fif"
        ica.save(str(ica_path), overwrite=True)
        print(f"   ✓ ICA saved:  {ica_path}")

        print(f"   Channels ({len(raw_task.ch_names)}): {raw_task.ch_names}")
        print(f"   Samples: {raw_task.n_times}")
        print(f"{'='*70}\n")

        # 11. Preprocessing comparison plots (same task-only intervals before and after)
        if AUTO_BATCH_MODE and AUTO_BATCH_SKIP_ALL_PLOTS:
            print("11. Preprocessing comparison plots...")
            print("  AUTO-BATCH: skipping all preprocessing comparison plots.")
            return True

        print("11. Preprocessing comparison plots...")
        print("  Preprocessing comparison uses same task-only intervals for BEFORE and AFTER.")
        print(f"  Before QC task-only samples: {raw_before_preproc_taskonly.n_times}")
        print(f"  After preprocessed task-only samples: {raw_task.n_times}")
        if raw_before_preproc_taskonly.n_times != raw_task.n_times:
            _n_plot = min(raw_before_preproc_taskonly.n_times, raw_task.n_times)
            print(f"  Sample count differs by "
                  f"{abs(raw_before_preproc_taskonly.n_times - raw_task.n_times)} — "
                  f"trimming arrays to {_n_plot} samples for plotting only.")
        else:
            _n_plot = raw_task.n_times

        # Annotation coordinate fix: use zero-based plot times from raw_task.
        _plot_boundary_times, _plot_trigger_times = get_annotation_plot_times(raw_task)

        # Diagnostic
        print(f"    [DIAG] raw_task.first_samp  = {raw_task.first_samp}")
        print(f"    [DIAG] raw_task duration    = {raw_task.n_times / raw_task.info['sfreq']:.2f} s")
        print(f"    [DIAG] boundary plot times (first 5): {_plot_boundary_times[:5]}")

        _plot_sfreq = float(raw_task.info['sfreq'])
        _plot_step  = max(1, int(round(_plot_sfreq / 100.0)))

        # Channel lists from before/after
        _bef_ecg  = _get_channels_by_type(raw_before_preproc_taskonly, 'ecg')
        _bef_gsr  = _get_channels_by_type(raw_before_preproc_taskonly, 'gsr')
        _bef_resp = _get_channels_by_type(raw_before_preproc_taskonly, 'resp')
        _bef_eeg  = _get_channels_by_type(raw_before_preproc_taskonly, 'eeg')
        _aft_ecg  = _get_channels_by_type(raw_task, 'ecg')
        _aft_gsr  = _get_channels_by_type(raw_task, 'gsr')
        _aft_resp = _get_channels_by_type(raw_task, 'resp')
        _aft_eeg  = _get_channels_by_type(raw_task, 'eeg')

        # Align EEG to intersection in after-channel order
        _eeg_common = [ch for ch in _aft_eeg if ch in _bef_eeg]

        def _trim(arr1d):
            return arr1d[:_n_plot:_plot_step]

        def _trim2d(arr2d):
            return arr2d[:, :_n_plot:_plot_step]

        _ecg_bef = _trim(raw_before_preproc_taskonly.get_data(picks=[retained_ecg])[0]) \
            if retained_ecg and retained_ecg in _bef_ecg else None
        _ecg_aft = _trim(raw_task.get_data(picks=[_aft_ecg[0]])[0]) if _aft_ecg else None
        _gsr_bef = _trim(raw_before_preproc_taskonly.get_data(picks=[retained_gsr])[0]) \
            if retained_gsr and retained_gsr in _bef_gsr else None
        _gsr_aft = _trim(raw_task.get_data(picks=[_aft_gsr[0]])[0]) if _aft_gsr else None
        _resp_bef = _trim(raw_before_preproc_taskonly.get_data(picks=[_bef_resp[0]])[0]) \
            if _bef_resp else None
        _resp_aft = _trim(raw_task.get_data(picks=[_aft_resp[0]])[0]) if _aft_resp else None
        _eeg_bef = _trim2d(raw_before_preproc_taskonly.get_data(picks=_eeg_common)) \
            if _eeg_common else None
        _eeg_aft = _trim2d(raw_task.get_data(picks=_eeg_common)) if _eeg_common else None

        _resp_name = _bef_resp[0] if _bef_resp else (_aft_resp[0] if _aft_resp else 'Respiration')

        bad_annotation_spans = []
        _bad_span_orig_time = raw_task.annotations.orig_time
        _bad_span_first_time = (
            raw_task.first_samp / raw_task.info["sfreq"]
            if _bad_span_orig_time is not None
            else 0.0
        )
        for _on, _dur, _desc in zip(
            raw_task.annotations.onset,
            raw_task.annotations.duration,
            raw_task.annotations.description,
        ):
            _desc_str = str(_desc)
            if _desc_str.lower().startswith("bad"):
                bad_annotation_spans.append(
                    {
                        "onset": float(_on) - _bad_span_first_time,
                        "duration": float(_dur),
                        "description": _desc_str,
                    }
                )

        _plot_preprocessing_comparison(
            sfreq=_plot_sfreq,
            step=_plot_step,
            ecg_before=_ecg_bef,
            ecg_after=_ecg_aft,
            ecg_name=retained_ecg or 'ECG',
            gsr_before=_gsr_bef,
            gsr_after=_gsr_aft,
            gsr_name=retained_gsr or 'GSR',
            resp_before=_resp_bef,
            resp_after=_resp_aft,
            resp_name=_resp_name,
            eeg_before=_eeg_bef,
            eeg_before_names=_eeg_common,
            eeg_after=_eeg_aft,
            eeg_after_names=_eeg_common,
            out_dir=out_dir,
            stem=run_meta['stem'],
            boundary_times_after=_plot_boundary_times,
            trigger_times_after=_plot_trigger_times,
            bad_annotation_spans=bad_annotation_spans,
        )
        return True

    except Exception as e:
        print(f"✗ ERROR processing {filename}: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        plt.close('all')


# ============================================================================
# BATCH PROCESSING
# ============================================================================
def process_all_participants(
    base_folder,
    output_parent_folder,
    ica_qc_property_mode="artifact_advisory",
    start_from_file=None,
):
    """Process every BIDS EDF run under sub-*/ses-*/eeg/*_eeg.edf.

    Parameters
    ----------
    start_from_file : path-like or None
        If None, process from the beginning as usual.
        If a path is provided, skip all batch files until that exact file is
        reached, then process that file and all following files in normal batch
        order.
    """
    print(f"\n{'='*80}")
    print("PREPROCESSING PIPELINE")
    print(f"{'='*80}")
    print(f"Data folder:   {base_folder}")
    print(f"Output folder: {output_parent_folder}\n")

    start_from_path = Path(start_from_file).resolve() if start_from_file is not None else None
    started = start_from_path is None
    found_start_file = started
    skipped_before_start = 0

    if start_from_path is not None:
        print(f"Batch resume/start file: {start_from_path}")
        print("Files before this start file will be skipped, not counted as failures.")
        print()

    try:
        participant_dirs = sorted(
            d.name for d in Path(base_folder).glob('sub-*') if d.is_dir()
        )
    except Exception as e:
        print(f"✗ Cannot read participant folders: {e}")
        return

    if not participant_dirs:
        print("✗ No participant folders found")
        return

    print(f"Found {len(participant_dirs)} participant(s): "
          f"{', '.join(participant_dirs)}")
    print("Skipping participant 006 (only one session for now)\n")

    total_ok, total_fail = 0, 0
    included_count = 0

    for pid in participant_dirs:
        if pid == "sub-006":
            print("[sub-006] skipped (only one session for now)")
            continue

        included_count += 1
        sub_path = Path(base_folder) / pid
        ses_dirs = sorted([d for d in sub_path.glob('ses-*') if d.is_dir()])
        if not ses_dirs:
            print(f"[{pid}] ⊘ No session folders\n")
            continue

        for ses_dir in ses_dirs:
            eeg_dir = ses_dir / 'eeg'
            if not eeg_dir.is_dir():
                print(f"[{pid} {ses_dir.name}] ⊘ No eeg folder")
                continue

            files = sorted(eeg_dir.glob('*_eeg.edf'))
            if not files:
                print(f"[{pid} {ses_dir.name}] ⊘ No *_eeg.edf files")
                continue

            print(f"[{pid} {ses_dir.name}] {len(files)} run(s)")
            for f in files:
                f_resolved = Path(f).resolve()

                if not started:
                    if f_resolved == start_from_path:
                        started = True
                        found_start_file = True
                        try:
                            rel_start = f.relative_to(base_folder)
                        except Exception:
                            rel_start = f
                        print()
                        print(f"Reached selected batch start file: {rel_start}")
                        print("Starting/resuming processing from here.")
                        print()
                    else:
                        skipped_before_start += 1
                        try:
                            rel_skip = f.relative_to(base_folder)
                        except Exception:
                            rel_skip = f
                        print(f"  ⏭ Skipping before selected start file: {rel_skip}")
                        continue

                if preprocess_file(
                    str(f),
                    output_parent_folder,
                    ica_qc_property_mode=ica_qc_property_mode,
                ):
                    total_ok += 1
                else:
                    total_fail += 1

    if start_from_path is not None and not found_start_file:
        print()
        print("WARNING: The requested batch start file was never reached.")
        print(f"Requested start file: {start_from_path}")
        print("No files were processed after that start point.")

    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Participants found:    {len(participant_dirs)}")
    print(f"Participants included: {included_count}")
    print(f"Skipped before selected start file: {skipped_before_start}")
    print(f"Processed:    {total_ok}")
    print(f"Failed:       {total_fail}")
    print(f"{'='*80}\n")


# ============================================================================
# MAIN
# ============================================================================
def _ask_ica_qc_property_mode():
    """Ask which ICA property PNGs to save.

    Returns
    -------
    str
        One of:
        - "full"
        - "artifact_advisory"
        - "none"
    """
    print()
    print("ICA QC property plot saving mode:")
    print("  1. full              = save artifact + brain/non-artifact + advisory EOG property PNGs")
    print("  2. artifact_advisory = save only auto-artifact + advisory EOG property PNGs")
    print("  3. none              = save no ICA property PNGs")
    print()
    while True:
        ans = input(
            "Choose ICA QC property plot mode [1/full, 2/artifact, 3/none; default=2]: "
        ).strip().lower()

        if ans in ("", "2", "artifact", "artifacts", "artifact_advisory",
                   "artifact+advisory", "artifact-advisory"):
            return "artifact_advisory"
        if ans in ("1", "full", "all"):
            return "full"
        if ans in ("3", "none", "no", "n"):
            return "none"

        print("  Invalid choice. Enter 1/full, 2/artifact, or 3/none.")


def _format_rel_path_for_display(path, base_folder):
    """Return a readable path relative to base_folder when possible."""
    path = Path(path)
    try:
        return str(path.relative_to(base_folder))
    except Exception:
        return str(path)


def _is_batch_skipped_file(path):
    """Return True for files intentionally skipped in batch mode."""
    return any(part == "sub-006" for part in Path(path).parts)


def _ask_batch_start_file(all_edfs, data_folder):
    """Ask which EDF file the batch should start from.

    Parameters
    ----------
    all_edfs : list[pathlib.Path]
        The same numbered file list printed in the main file picker.
    data_folder : str or pathlib.Path
        Root BIDS data folder, used only for readable display.

    Returns
    -------
    pathlib.Path or None
        None means start from the beginning of the normal batch order.
        A Path means skip all earlier files until that file is reached.
    """
    if not all_edfs:
        return None

    print()
    print("Batch start point:")
    print("  Press Enter to start from the first batch-eligible file.")
    print("  Or enter a file number from the list above to start from that file.")
    print("  Example: if files 1-3 already finished, enter 4.")
    print()

    while True:
        ans = input("Start batch from file number [default=first file] > ").strip().strip('"')

        if ans == "":
            print("  Batch will start from the beginning.")
            return None

        if not ans.isdigit():
            print("  Please enter a file number from the list above, or press Enter for the beginning.")
            continue

        idx = int(ans)
        if not (1 <= idx <= len(all_edfs)):
            print(f"  Invalid file number. Enter 1–{len(all_edfs)}, or press Enter.")
            continue

        start_file = all_edfs[idx - 1]

        if _is_batch_skipped_file(start_file):
            rel = _format_rel_path_for_display(start_file, data_folder)
            print()
            print(f"  File {idx} is inside sub-006 and is intentionally skipped in batch mode:")
            print(f"    {rel}")
            print("  Choose another start file, or run this file as a single file instead.")
            print()
            continue

        rel = _format_rel_path_for_display(start_file, data_folder)
        print(f"  Batch will start from file {idx}: {rel}")
        return start_file


if __name__ == "__main__":
    data_folder   = r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf"
    output_folder = r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\preprocessed_data"

    # Redirect this auto-batch copy's output into the dedicated
    # batch_preprocessed_data folder alongside (not into) the manual one.
    output_folder = str(Path(output_folder).parent / AUTO_BATCH_OUTPUT_FOLDER_NAME)

    if not os.path.isdir(data_folder):
        print(f"✗ Data folder not found: {data_folder}")
        exit(1)

    os.makedirs(output_folder, exist_ok=True)

    print("=" * 72)
    print("FULLY AUTOMATED BATCH PREPROCESSING")
    print("=" * 72)
    print(f"Data folder:   {data_folder}")
    print(f"Auto-batch output folder: {output_folder}")
    print("Interactive plotting/prompts: disabled")
    print("ECG/GSR choice: automatic")
    print("ICA QC property plots: none")
    print("ICA source GUIs: disabled")
    print("ICA exclusions: automatic artifact ICs accepted")
    print("=" * 72)

    process_all_participants(
        data_folder,
        output_folder,
        ica_qc_property_mode=AUTO_BATCH_ICA_QC_PROPERTY_MODE,
        start_from_file=None,
    )
