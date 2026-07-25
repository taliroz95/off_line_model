"""CONTINUOUS multimodal clean-data deliverable (cognitive-load study) — 2026-07-20 build.

Copy of preprocessing_15072026.py, changed ONLY to fulfil the PI's request: for every
recording, output exactly ONE continuous multimodal FIF that holds the CLEANED signal of
every modality, all aligned sample-for-sample on the ORIGINAL full recording timeline
(baseline + all task blocks + inter-block periods) at the original 1200 Hz. Nothing is
cropped or concatenated in the final file.

What is different from 15072026 (which stays frozen and untouched):
  * Physiology is CLEANED ON THE ORIGINAL CONTINUOUS TIMELINE (before any task cropping /
    padding / merging / concatenation), not on the concatenated task copy.
  * The fitted ICA is APPLIED to the FULL CONTINUOUS 1200 Hz EEG; the ICA is still FITTED
    on the temporary task-period 300 Hz / 1 Hz-HP copy (that 300 Hz object never becomes
    the saved file). The ocular source time courses are captured on the FULL continuous
    EEG and cleaned with nk.eog_clean.
  * The final file contains ONLY cleaned signals: cleaned EEG (eeg) + ECG_clean (ecg) +
    EDA_clean (gsr) + RSP_clean (resp) + EOG_vertical (eog) + EOG_horizontal (eog), in
    that channel order. The raw ECG/GSR/Respiration channels are REMOVED. No derived
    EDA_tonic/EDA_phasic/RSP_rate/RSP_amplitude channels, and no *_clean-suffixed EOG.
  * NO event detection / decomposition here (no R-peaks, SCR, respiration events, blinks,
    tonic/phasic split, rate/amplitude). Those move downstream to a future extractor.
    (nk.ecg_peaks is still used ONLY inside select_best_ecg_channel for lead QC, which the
    task explicitly requires to keep; it produces no output.)

The original EDF files are never modified and remain the permanent raw-data source, so
excluding the raw physiology channels from this clean file destroys no data. This output
is a NEW deliverable; it does not replace or touch the frozen 15072026 results, and the
frozen 15072026 extractors cannot consume it (a matching extractor comes later).
Config-driven (no input()); standalone (imports no other project script).
"""

import os
import re
import json
import inspect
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

# ---------------------------------------------------------------------------------------------------
# 20072026 RUN CONFIGURATION (config-driven; no input()). The final continuous multimodal file stays at
# 1200 Hz; the ONLY 300 Hz data is the temporary ICA-fitting copy (and, later, a downstream EEG-only copy).
OUTPUT_ROOT = Path(
    r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_20072026")
DATA_FOLDER = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
RUN_MODE = "single"          # "single" (one SINGLE_FILE) or "batch" (whole DATA_FOLDER)
SINGLE_FILE = None           # absolute path to one *_eeg.edf when RUN_MODE == "single"
OVERWRITE = False            # HARD RULE: must stay False; the script fails at startup if it is ever True

# ---- startup safety guards (fail loudly, never silently) --------------------------------------------
if OVERWRITE:
    raise RuntimeError("preprocessing_20072026: OVERWRITE must be False (never overwrite previous data).")
if OUTPUT_ROOT.name != "batch_preprocessed_data_20072026":
    raise RuntimeError(
        f"preprocessing_20072026: OUTPUT_ROOT must end in 'batch_preprocessed_data_20072026', "
        f"got {OUTPUT_ROOT.name!r} — refusing to write to any previous preprocessing folder.")

# Respiration cleaning method: mirror exactly what nk.rsp_process() would use for its cleaning stage, so
# RSP_clean is identical to the 15072026 RSP_Clean (verified bit-identical for khodadad2018 on nk 0.2.13),
# WITHOUT calling rsp_process. Derived from the installed NeuroKit signature, with a safe fallback.
try:
    RSP_CLEAN_METHOD = inspect.signature(nk.rsp_process).parameters["method"].default
    if not isinstance(RSP_CLEAN_METHOD, str):
        RSP_CLEAN_METHOD = "khodadad2018"
except Exception:
    RSP_CLEAN_METHOD = "khodadad2018"

# The five cleaned non-EEG channels that go into the final file, with their MNE channel types and order.
FINAL_PHYSIO_NAMES = ["ECG_clean", "EDA_clean", "RSP_clean", "EOG_vertical", "EOG_horizontal"]
FINAL_PHYSIO_TYPES = ["ecg", "gsr", "resp", "eog", "eog"]
# Channels that must NOT appear in a valid final file (raw physio + derived/decomposed + *_clean EOG).
FORBIDDEN_CHANNELS = ["ECG1", "ECG2", "GSR1", "GSR2", "Respiration",
                      "EDA_tonic", "EDA_phasic", "RSP_rate", "RSP_amplitude",
                      "EOG_vertical_clean", "EOG_horizontal_clean"]

# ---------------------------------------------------------------------------------------------------
# INTENDED DOWNSTREAM FEATURE-EXTRACTION POLICY (documentation only — NOT implemented here; do NOT modify
# any extractor / feature CSV / normalization / classification / result now). A future extractor should:
#   * compute a modality's features ONLY when its cleaned channel is present and marked available
#     (see availability booleans in the batch summary); an EEG-only file yields EEG features only;
#   * NEVER fabricate feature values for an unavailable modality — no zero-filling, no automatic mean
#     imputation, no placeholder rows;
#   * build each model on the feature-set-specific subset of recordings, e.g.
#       - EEG-only            : every behaviourally valid recording with valid EEG;
#       - EEG+ECG             : recordings with valid EEG AND ECG;
#       - EEG+respiration     : recordings with valid EEG AND respiration;
#       - EEG+EDA             : exclude only recordings where EDA is unavailable;
#       - full EEG+ECG+EDA+RSP : only recordings with every modality that feature set requires;
#   * keep one model's SVM input table rectangular — identical feature columns for every row used in that
#     model (never variable-length feature vectors); recording subsetting (not imputation) handles absence.
# EOG_vertical/EOG_horizontal are EXPLORATORY EEG-derived signals, not part of the PI's planned modalities
# or planned feature set; their presence/absence never determines inclusion in the planned analyses.
# ---------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------
# Physiology is CLEANED HERE (neurokit2) on the ORIGINAL CONTINUOUS timeline and the cleaned signals go
# into the final continuous file as ECG_clean / EDA_clean / RSP_clean. The per-session GSR gain-error
# rescale is applied to the raw GSR BEFORE cleaning (same JSON + behaviour as 15072026). Only the CLEANED
# signals are kept (raw physio removed); NO derived tonic/phasic/rate/amplitude and NO event detection.
_HERE_15 = Path(__file__).resolve().parent
TASK_DISPLAY_15 = {"color": "colors", "nback": "nback", "rotation": "rotation", "switch": "switch"}
# STRICT load: the GSR gain-correction JSON MUST exist next to this script and be valid JSON, or we fail
# at startup (never silently default to {}). Normal recordings absent from the JSON still use gain 1.0.
_GSR_RESCALE_PATH = _HERE_15 / "_channel_gsr_rescale_v2.json"
if not _GSR_RESCALE_PATH.is_file():
    raise FileNotFoundError(
        f"preprocessing_20072026: required GSR-rescale JSON not found next to the script: {_GSR_RESCALE_PATH}")
try:
    with open(_GSR_RESCALE_PATH, encoding="utf-8") as _f:
        GSR_RESCALE_15 = json.load(_f)
except json.JSONDecodeError as _e:
    raise ValueError(f"preprocessing_20072026: {_GSR_RESCALE_PATH} is not valid JSON: {_e}") from _e
if not isinstance(GSR_RESCALE_15, dict):
    raise ValueError(f"preprocessing_20072026: {_GSR_RESCALE_PATH} must contain a JSON object (got "
                     f"{type(GSR_RESCALE_15).__name__}).")
print(f"[20072026] GSR-rescale JSON: {_GSR_RESCALE_PATH}  ({len(GSR_RESCALE_15)} corrections loaded)")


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


def _validate_cleaned_signal(name, sig, n_expected):
    """Return (ok, reason) for a freshly created optional channel: length == n_expected, all finite,
    max != min (non-constant), and not all-exactly-zero. No arbitrary amplitude thresholds are applied."""
    sig = np.asarray(sig, float)
    if sig.shape[-1] != int(n_expected):
        return False, f"invalid length {sig.shape[-1]} != {n_expected}"
    if not np.isfinite(sig).all():
        return False, f"{int((~np.isfinite(sig)).sum())} non-finite value(s)"
    if float(np.max(sig)) == float(np.min(sig)):
        return False, "constant (max == min)"
    if not np.any(sig != 0.0):
        return False, "all exactly zero"
    return True, ""


def clean_physio_continuous(raw, retained_ecg, retained_gsr, gsr_gain, n_expected,
                            ecg_select_reason="", eda_select_reason=""):
    """Attempt ECG / EDA / respiration cleaning INDEPENDENTLY on the ORIGINAL CONTINUOUS timeline. Each
    modality is optional: a failure of one NEVER raises for the whole recording (only that modality's op is
    guarded). Returns (signals, meta): `signals` holds ONLY the successfully cleaned + validated arrays
    (subset of ECG_clean/EDA_clean/RSP_clean); `meta` holds availability booleans and precise reasons. GSR
    is rescaled by `gsr_gain` BEFORE nk.eda_clean. Respiration uses nk.rsp_clean(method=RSP_CLEAN_METHOD)
    (the exact cleaning stage of nk.rsp_process, without calling rsp_process). NO decomposition, rate,
    amplitude, or event detection. No placeholder/zero/NaN signal is ever produced."""
    fs = float(raw.info["sfreq"])
    signals = {}
    meta = {"ecg_available": False, "ecg_unavailable_reason": None,
            "eda_available": False, "eda_unavailable_reason": None,
            "rsp_available": False, "rsp_unavailable_reason": None}

    # ---- ECG (from the selected lead; skipped when no usable ECG) ----
    if retained_ecg is None:
        meta["ecg_unavailable_reason"] = ecg_select_reason or "no usable ECG channel"
    elif retained_ecg not in raw.ch_names:
        meta["ecg_unavailable_reason"] = f"selected ECG channel {retained_ecg} not present"
    else:
        try:
            ecg = np.asarray(raw.get_data(picks=[retained_ecg]).squeeze(), float)
            c = np.asarray(nk.ecg_clean(np.nan_to_num(ecg, nan=np.nanmedian(ecg)), sampling_rate=fs), float)
            ok, reason = _validate_cleaned_signal("ECG_clean", c, n_expected)
            if ok:
                signals["ECG_clean"] = c; meta["ecg_available"] = True
            else:
                meta["ecg_unavailable_reason"] = f"ECG_clean invalid: {reason}"
        except Exception as exc:
            meta["ecg_unavailable_reason"] = f"nk.ecg_clean failed: {exc}"

    # ---- EDA/GSR (gain applied BEFORE cleaning; skipped when no usable GSR) ----
    if retained_gsr is None:
        meta["eda_unavailable_reason"] = eda_select_reason or "no usable GSR channel"
    elif retained_gsr not in raw.ch_names:
        meta["eda_unavailable_reason"] = f"selected GSR channel {retained_gsr} not present"
    else:
        try:
            eda = np.asarray(raw.get_data(picks=[retained_gsr]).squeeze(), float) * float(gsr_gain)
            c = np.asarray(nk.eda_clean(np.nan_to_num(eda, nan=np.nanmedian(eda)), sampling_rate=fs), float)
            ok, reason = _validate_cleaned_signal("EDA_clean", c, n_expected)
            if ok:
                signals["EDA_clean"] = c; meta["eda_available"] = True
            else:
                meta["eda_unavailable_reason"] = f"EDA_clean invalid: {reason}"
        except Exception as exc:
            meta["eda_unavailable_reason"] = f"nk.eda_clean failed: {exc}"

    # ---- Respiration (skipped when no respiration channel) ----
    rsp_chs = [n for n, ty in zip(raw.ch_names, raw.get_channel_types()) if ty == "resp"]
    if not rsp_chs:
        meta["rsp_unavailable_reason"] = "no respiration channel present"
    else:
        try:
            rsp = np.asarray(raw.get_data(picks=[rsp_chs[0]]).squeeze(), float)
            c = np.asarray(nk.rsp_clean(np.nan_to_num(rsp, nan=np.nanmedian(rsp)),
                                        sampling_rate=fs, method=RSP_CLEAN_METHOD), float)
            ok, reason = _validate_cleaned_signal("RSP_clean", c, n_expected)
            if ok:
                signals["RSP_clean"] = c; meta["rsp_available"] = True
            else:
                meta["rsp_unavailable_reason"] = f"RSP_clean invalid: {reason}"
        except Exception as exc:
            meta["rsp_unavailable_reason"] = f"nk.rsp_clean failed: {exc}"

    avail = [k for k in ("ECG_clean", "EDA_clean", "RSP_clean") if k in signals]
    print(f"   continuous physiology cleaned (gsr_gain x{gsr_gain:.4g}; RSP '{RSP_CLEAN_METHOD}'): "
          f"available={avail or 'none'}")
    return signals, meta


def clean_eog_sources_independent(ica, raw, veog_ic, heog_ic, fs, n_expected):
    """Reconstruct the EXPLORATORY EOG-like signals from the fitted ICA ocular components on the FULL
    continuous EEG and clean each with nk.eog_clean, INDEPENDENTLY. Must be called BEFORE ica.apply (the
    sources are read from the pre-cleaned EEG). Returns (signals, meta). Failure of one source (missing IC,
    out-of-range index, source-extraction error, nk.eog_clean error, or validation failure) omits ONLY that
    source and records a reason; it never removes the other and never gates ICA application or saving. No
    fabricated component, zeros, NaNs, or uncleaned source is ever stored."""
    signals = {}
    meta = {"eog_vertical_available": False, "eog_vertical_unavailable_reason": None,
            "eog_horizontal_available": False, "eog_horizontal_unavailable_reason": None}
    try:
        src = ica.get_sources(raw).get_data()
    except Exception as exc:
        meta["eog_vertical_unavailable_reason"] = f"ICA source extraction failed: {exc}"
        meta["eog_horizontal_unavailable_reason"] = f"ICA source extraction failed: {exc}"
        return signals, meta
    for name, ic, key in (("EOG_vertical", veog_ic, "eog_vertical"),
                          ("EOG_horizontal", heog_ic, "eog_horizontal")):
        if ic is None:
            meta[f"{key}_unavailable_reason"] = "no ocular ICA component identified"
            continue
        if int(ic) >= src.shape[0] or int(ic) < 0:
            meta[f"{key}_unavailable_reason"] = f"ICA component index {ic} out of range"
            continue
        try:
            c = np.asarray(nk.eog_clean(np.asarray(src[int(ic)], float), sampling_rate=fs), float)
        except Exception as exc:
            meta[f"{key}_unavailable_reason"] = f"nk.eog_clean failed: {exc}"
            continue
        ok, reason = _validate_cleaned_signal(name, c, n_expected)
        if ok:
            signals[name] = c; meta[f"{key}_available"] = True
        else:
            meta[f"{key}_unavailable_reason"] = f"{name} invalid: {reason}"
    return signals, meta


def add_final_physio_eog(final, available_signals, first_samp):
    """Append ONLY the available optional cleaned channels to `final` (which holds cleaned EEG), in the
    canonical order ECG_clean, EDA_clean, RSP_clean, EOG_vertical, EOG_horizontal, each with its MNE type.
    Accepts anything from EEG-only (no optional signals) through all five. Never fabricates a channel and
    never uses a fixed five-name vstack."""
    fs = float(final.info["sfreq"])
    names, types, rows = [], [], []
    for nm, ty in zip(FINAL_PHYSIO_NAMES, FINAL_PHYSIO_TYPES):
        if nm in available_signals:
            names.append(nm); types.append(ty); rows.append(np.asarray(available_signals[nm], float))
    if not names:
        print("   no optional non-EEG channels available -> saving cleaned EEG-only file")
        return final
    info = mne.create_info(names, fs, ch_types=types)
    new_raw = mne.io.RawArray(np.vstack(rows), info, first_samp=int(first_samp), verbose="ERROR")
    final.add_channels([new_raw], force_update_info=True)
    print(f"   appended optional cleaned channels {names} (types {types})")
    return final

# (Run configuration lives at the top of the file: OUTPUT_ROOT / DATA_FOLDER / RUN_MODE / SINGLE_FILE /
# OVERWRITE. "single" = one SINGLE_FILE; "batch" = the whole DATA_FOLDER.)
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


# NOTE (20072026): R-peak detection / correction and the R-peak JSON outputs are REMOVED here — event
# detection is out of scope and moves to a future downstream extractor. (nk.ecg_peaks survives ONLY inside
# select_best_ecg_channel's lead-QC metric, which the task requires; it produces no output.)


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
    """Select the cleaner ECG lead by isoelectric-baseline SNR (existing scoring + tie logic); drop the
    other. MODALITY-SPECIFIC failure (does NOT raise): returns (retained_or_None, dropped, scores, reason).
    If no candidate has a finite score (or none exists), retained is None with a reason and ECG becomes an
    unavailable modality — the recording still proceeds on EEG and the other signals. Never defaults to
    ECG1 on two -inf scores."""
    chs = _get_channels_by_type(raw, 'ecg')
    fs = raw.info['sfreq']
    if not chs:
        return None, [], {}, "no ECG channel present"
    snr = {c: _nk_ecg_quality(raw.get_data(picks=[c]).squeeze(), fs) for c in chs}
    if not any(np.isfinite(v) for v in snr.values()):
        print("  ECG unusable (all isoelectric-SNR non-finite): "
              + ", ".join(f"{c}={snr[c]}" for c in chs))
        return None, [], snr, "no usable ECG channel (all isoelectric-SNR scores non-finite)"
    kept = _choose_ecg(snr['ECG1'], snr['ECG2']) if {'ECG1', 'ECG2'} <= set(chs) else max(snr, key=snr.get)
    dropped = [c for c in chs if c != kept]
    if dropped:
        raw.drop_channels(dropped)
    print(f"  ECG kept: {kept}  (isoelectric-SNR: " + ", ".join(f"{c}={snr[c]:.2f}" for c in chs) + ")")
    return kept, dropped, snr, ""


def select_best_gsr_channel(raw):
    """Select the usable GSR channel by amplitude-band + onset-trimmed smoothness; drop the other.
    MODALITY-SPECIFIC failure (does NOT raise): returns (retained_or_None, dropped, scores, reason). If no
    candidate has a finite score (including the known no-battery/noise case), retained is None with a reason
    and EDA becomes an unavailable modality. Never defaults to GSR1 on two -inf scores."""
    chs = _get_channels_by_type(raw, 'gsr')
    fs = raw.info['sfreq']
    if not chs:
        return None, [], {}, "no GSR channel present"
    qual = {c: _nk_gsr_quality(raw.get_data(picks=[c]).squeeze(), fs) for c in chs}
    if not any(np.isfinite(v) for v in qual.values()):
        print("  GSR unusable (all quality scores non-finite): "
              + ", ".join(f"{c}={qual[c]}" for c in chs))
        return None, [], qual, "no usable GSR channel (all quality scores non-finite)"
    kept = max(qual, key=qual.get)
    dropped = [c for c in chs if c != kept]
    if dropped:
        raw.drop_channels(dropped)
    print(f"  GSR kept: {kept}  (quality: " + ", ".join(f"{c}={qual[c]:.2f}" for c in chs) + ")")
    return kept, dropped, qual, ""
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

    # ---- Cardiac ICs (ONLY when a usable ECG lead was selected; never fall back to an arbitrary raw ECG) ----
    ecg_inds = []
    if retained_ecg is not None and retained_ecg in _get_channels_by_type(raw_ica, 'ecg'):
        try:
            inds, _ = ica.find_bads_ecg(raw_ica, ch_name=retained_ecg)
            ecg_inds = sorted({int(i) for i in inds})
        except Exception as exc:
            print(f"  Warning: ECG IC detection failed — {exc}")
    else:
        print("  ECG unavailable -> skipping ECG-based ICA cardiac-component detection "
              "(ocular/muscle detection continues).")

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

    # NOTE (20072026): ICA is FITTED here (on the task-concatenated copy) and its exclusions are recorded,
    # but it is NOT applied here. Capturing the ocular sources and applying ICA both happen on the FULL
    # CONTINUOUS EEG inside preprocess_file. ica.exclude is already set above.
    eog_kept = []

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
def _summarize_warnings(caught):
    """Compact, de-duplicated one-line summary of captured warnings ('Category: first line')."""
    seen = []
    for w in (caught or []):
        cat = getattr(w.category, "__name__", "Warning")
        body = str(w.message).strip()
        msg = body.splitlines()[0][:140] if body else ""
        key = f"{cat}: {msg}".strip()
        if key not in seen:
            seen.append(key)
    return " | ".join(seen[:8])


def _expected_output_path(edf_path, output_folder):
    """Derive (subj, sess, stem, out_path) from the EDF path WITHOUT loading the recording."""
    edf_path = Path(edf_path)
    subj = next((p for p in edf_path.parts if p.startswith('sub-')), None)
    sess = next((p for p in edf_path.parts if p.startswith('ses-')), None)
    name = edf_path.name
    stem = name[:-len('_eeg.edf')] if name.endswith('_eeg.edf') else edf_path.stem
    out_path = Path(output_folder) / str(subj) / str(sess) / 'eeg' / f"{stem}_desc-clean_multimodal.fif"
    return subj, sess, stem, out_path


def _validate_existing_output(out_path):
    """Validate an existing output FIF against the 20072026 layout under the OPTIONAL-modality policy.
    Returns (ok, reason, info). Valid when: opens with MNE, sfreq == 1200 Hz, n_times > 0, has EEG, contains
    NONE of the forbidden raw/derived channels, and EVERY non-EEG channel present is one of the allowed
    OPTIONAL channels with the correct type. The five optional channels are NOT required — EEG-only and any
    partial-modality subset are structurally valid. Each optional channel that IS present is data-validated
    (readable, finite, non-constant, not all-zero, exactly n_times long). The EDF is never read here."""
    allowed = dict(zip(FINAL_PHYSIO_NAMES, FINAL_PHYSIO_TYPES))    # name -> required MNE type
    try:
        hdr = mne.io.read_raw_fif(str(out_path), preload=False, verbose="ERROR")
    except Exception as exc:
        return False, f"unreadable by MNE: {exc}", {}
    info = {"sfreq": float(hdr.info["sfreq"]), "n_times": int(hdr.n_times),
            "n_eeg": len(mne.pick_types(hdr.info, eeg=True, exclude=[]))}
    if abs(info["sfreq"] - 1200.0) > 1e-6:
        return False, f"sfreq {info['sfreq']} != 1200 Hz", info
    if info["n_times"] <= 0:
        return False, f"n_times {info['n_times']} <= 0", info
    if info["n_eeg"] <= 0:
        return False, "no EEG channels present", info
    present_forbidden = [c for c in FORBIDDEN_CHANNELS if c in hdr.ch_names]
    if present_forbidden:
        return False, f"contains forbidden channels: {present_forbidden}", info
    types = dict(zip(hdr.ch_names, hdr.get_channel_types()))
    present_optional = []
    for c in hdr.ch_names:
        if types.get(c) == "eeg":
            continue
        if c not in allowed:
            return False, f"unexpected non-EEG channel present: {c}", info
        if types.get(c) != allowed[c]:
            return False, f"channel {c} has type {types.get(c)} != {allowed[c]}", info
        present_optional.append(c)
    for c in present_optional:                                    # data-validate each present optional channel
        try:
            d = np.asarray(hdr.get_data(picks=[c]).squeeze(), float)
        except Exception as exc:
            return False, f"optional channel {c} unreadable: {exc}", info
        ok, reason = _validate_cleaned_signal(c, d, info["n_times"])
        if not ok:
            return False, f"optional channel {c} invalid: {reason}", info
    info["duration_sec"] = round(info["n_times"] / info["sfreq"], 2)
    info["present_optional"] = present_optional
    return True, "", info


# optional channel name -> (availability key, unavailable-reason key)
_OPTIONAL_MAP = {
    "ECG_clean":      ("ecg_available", "ecg_unavailable_reason"),
    "EDA_clean":      ("eda_available", "eda_unavailable_reason"),
    "RSP_clean":      ("rsp_available", "rsp_unavailable_reason"),
    "EOG_vertical":   ("eog_vertical_available", "eog_vertical_unavailable_reason"),
    "EOG_horizontal": ("eog_horizontal_available", "eog_horizontal_unavailable_reason"),
}
AVAIL_REASON_KEYS = [rk for (_ak, rk) in _OPTIONAL_MAP.values()]


def _fmt_scores(d):
    """Compact 'ECG1=.., ECG2=..' string for candidate quality scores (or '' if none)."""
    return ", ".join(f"{k}={v:.3g}" for k, v in (d or {}).items()) if d else ""


def _availability_fields(physio_meta, eog_meta, available_signals):
    """Assemble availability booleans + reasons + summary strings from the modality cleaning metadata."""
    m = {}
    for k in ("ecg_available", "eda_available", "rsp_available"):
        m[k] = bool(physio_meta.get(k))
    for k in ("ecg_unavailable_reason", "eda_unavailable_reason", "rsp_unavailable_reason"):
        m[k] = physio_meta.get(k)
    for k in ("eog_vertical_available", "eog_horizontal_available"):
        m[k] = bool(eog_meta.get(k))
    for k in ("eog_vertical_unavailable_reason", "eog_horizontal_unavailable_reason"):
        m[k] = eog_meta.get(k)
    m["available_non_eeg_channels"] = ",".join(n for n in FINAL_PHYSIO_NAMES if n in available_signals)
    m["unavailable_modalities"] = ",".join(n for n in FINAL_PHYSIO_NAMES if n not in available_signals)
    return m


def _availability_from_present(present_optional):
    """Infer availability booleans/reasons for a skipped_existing output from the channels present in it
    (original per-modality reasons are not stored in the FIF; the batch layer restores them from the prior
    summary row when available)."""
    present = set(present_optional or [])
    m = {}
    for nm, (akey, rkey) in _OPTIONAL_MAP.items():
        ok = nm in present
        m[akey] = ok
        m[rkey] = None if ok else "channel absent in existing output; original reason not stored"
    m["available_non_eeg_channels"] = ",".join(n for n in FINAL_PHYSIO_NAMES if n in present)
    m["unavailable_modalities"] = ",".join(n for n in FINAL_PHYSIO_NAMES if n not in present)
    return m


def preprocess_file(edf_file_path, output_folder):
    """20072026: build ONE continuous CLEAN FIF on the original full 1200 Hz timeline. Cleaned EEG is
    REQUIRED; ECG_clean/EDA_clean/RSP_clean and the EXPLORATORY EOG_vertical/EOG_horizontal are each
    INDEPENDENTLY OPTIONAL — a failed or absent modality is simply omitted and documented, never placeholder/
    zero/NaN-filled and never all-or-nothing. Physiology is cleaned on the CONTINUOUS timeline; ICA is fitted
    on the temporary 300 Hz task copy and applied to the FULL continuous 1200 Hz EEG. Nothing is cropped or
    concatenated in the output; the original annotations/timeline are preserved.

    Returns a STATUS string: "success" | "skipped_existing" | "failed_existing_invalid" | "failed" |
    "excluded_subject". Never overwrites/renames an existing file; existing outputs are validated first."""
    global LAST_PREPROCESS_ERROR, LAST_PREPROCESS_OUTPUTS
    LAST_PREPROCESS_ERROR = LAST_PREPROCESS_OUTPUTS = None
    edf_path = Path(edf_file_path)
    print(f"\n{'='*70}\nProcessing (20072026 continuous multimodal): {edf_path.name}\n{'='*70}")

    subj, sess, stem, out_path = _expected_output_path(edf_path, output_folder)
    task = _get_task_from_stem(stem)
    if subj is None or sess is None:
        LAST_PREPROCESS_ERROR = f"Could not infer sub-/ses- from path: {edf_path}"
        print("  ERROR:", LAST_PREPROCESS_ERROR)
        LAST_PREPROCESS_OUTPUTS = {"status": "failed", "source_run": edf_path.name, "subject": subj,
                                   "session": sess, "task": task, "stem": stem,
                                   "output_fif_path": str(out_path), "warnings": "",
                                   "error_reason": LAST_PREPROCESS_ERROR}
        return "failed"

    # ---- sub-006 is GLOBALLY EXCLUDED (below-chance behaviour across tasks -> did not meaningfully perform
    #      the experiment; not invited for session 2). NOT a sensor-level exclusion. Never preprocess or save
    #      any 20072026 output for sub-006. ----
    if subj == "sub-006":
        msg = ("sub-006 globally excluded (below-chance behavioural performance across tasks; not invited "
               "for session 2). Not a sensor-specific exclusion. Not preprocessing and not saving any output.")
        print("  EXCLUDED:", msg)
        LAST_PREPROCESS_OUTPUTS = {"status": "excluded_subject", "source_run": edf_path.name, "subject": subj,
                                   "session": sess, "task": task, "stem": stem,
                                   "output_fif_path": str(out_path), "warnings": "", "error_reason": msg}
        return "excluded_subject"

    # ---- EARLY existence check: VALIDATE an existing output BEFORE any expensive processing (no EDF load) ----
    if out_path.exists():
        ok_v, reason, info = _validate_existing_output(out_path)
        base = {"source_run": edf_path.name, "subject": subj, "session": sess, "task": task, "stem": stem,
                "output_fif_path": str(out_path), "file_size_bytes": int(out_path.stat().st_size),
                "warnings": "", **info}
        if ok_v:
            print(f"   valid output already exists -> SKIP (not reprocessed, not overwritten): {out_path}")
            avail = _availability_from_present(info.get("present_optional", []))   # infer from channels present
            LAST_PREPROCESS_OUTPUTS = {"status": "skipped_existing", "error_reason": None, **avail, **base}
            return "skipped_existing"
        msg = f"existing output failed validation: {reason}"
        print(f"   {msg}\n   -> {out_path} (NOT overwritten, NOT deleted, NOT reprocessed)")
        LAST_PREPROCESS_ERROR = msg
        LAST_PREPROCESS_OUTPUTS = {"status": "failed_existing_invalid", "error_reason": msg, **base}
        return "failed_existing_invalid"

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Core EEG path: any genuine failure here (load, layout, filtering, interpolation, ICA, save)
            # propagates to the outer handler and fails the whole recording (not hidden).
            raw, run_meta, events_df = load_multimodal_raw(edf_path)
            set_eeg_montage(raw)
            drop_ear_channels(raw)
            retained_ecg, _ecg_drop, ecg_scores, ecg_reason = select_best_ecg_channel(raw)   # modality-optional
            retained_gsr, _gsr_drop, gsr_scores, gsr_reason = select_best_gsr_channel(raw)   # modality-optional
            filter_continuous_raw(raw)                          # EEG 0.5-40 Hz on the continuous timeline
            stem = run_meta['stem']; task = _get_task_from_stem(stem)

            # ---- original-timeline invariants (the final file is asserted against these) ----
            orig_sfreq = float(raw.info['sfreq']); orig_n = int(raw.n_times); orig_first = int(raw.first_samp)
            orig_annot = raw.annotations.copy()
            if abs(orig_sfreq - 1200.0) > 1e-6:
                raise ValueError(f"Expected a 1200 Hz recording; got {orig_sfreq} Hz for {stem}")

            # ---- (1) CLEAN PHYSIOLOGY ON THE CONTINUOUS TIMELINE, each modality INDEPENDENTLY optional ----
            gsr_gain = _gsr_gain_for(subj, sess, task)
            physio_signals, physio_meta = clean_physio_continuous(
                raw, retained_ecg, retained_gsr, gsr_gain, orig_n,
                ecg_select_reason=ecg_reason, eda_select_reason=gsr_reason)

            # ---- (2) TEMPORARY task-concatenated copy: ONLY for bad-channel detection + ICA fitting ----
            intervals, block_method, _t, task_spec = build_keep_intervals(events_df, raw, subj, sess, stem)
            pad = int(round(2.0 * orig_sfreq))
            padded = [(max(0, s - pad), min(orig_n - 1, e + pad)) for s, e in intervals]
            merged = merge_intervals(padded)
            if not merged:
                raise ValueError(f"No task intervals after merging for {edf_path.name}")
            raw_task_forica = concatenate_intervals(raw, merged)   # temporary; never saved
            original_bad = detect_bad_eeg_channels(raw_task_forica, pre_marked_bad=run_meta['bids_marked_bad'])
            interpolate_bad_channels(raw_task_forica, original_bad)
            apply_average_reference(raw_task_forica)
            ica, expected_rank, computed_rank, n_interp, ica_fit_info = run_ica_pipeline(
                raw_task_forica, original_bad_eeg=original_bad, retained_ecg=retained_ecg)
            veog_ic = ica_fit_info.get('veog_ic'); heog_ic = ica_fit_info.get('heog_ic')

            # ---- (3) FULL CONTINUOUS EEG: same interpolation + average reference; capture the EXPLORATORY
            #      ocular sources BEFORE applying ICA, then APPLY ICA regardless of EOG availability ----
            interpolate_bad_channels(raw, original_bad)         # identical detected bad-channel list
            apply_average_reference(raw)
            eog_signals, eog_meta = clean_eog_sources_independent(
                ica, raw, veog_ic, heog_ic, orig_sfreq, orig_n)   # optional; never gates ICA/EEG saving
            ica.apply(raw, exclude=list(ica.exclude))           # clean EEG on the FULL continuous timeline

            # ---- (4) ASSEMBLE: cleaned EEG (required) + ONLY the available optional cleaned channels ----
            available_signals = {**physio_signals, **eog_signals}
            final = raw.copy().pick('eeg')                      # cleaned EEG only; keeps annotations/timeline
            add_final_physio_eog(final, available_signals, orig_first)
            final.set_annotations(orig_annot)                   # preserve the original continuous annotations

            # ---- (5) RECORDING-LEVEL ASSERTIONS (kept regardless of which optional channels exist) ----
            assert abs(float(final.info['sfreq']) - orig_sfreq) < 1e-6, "final sfreq changed"
            assert abs(float(final.info['sfreq']) - 1200.0) < 1e-6, "final sfreq is not 1200 Hz"
            assert int(final.n_times) == orig_n, "final n_times changed"
            assert int(final.first_samp) == orig_first, "final first_samp changed"
            assert len(final.annotations) == len(orig_annot), "original annotations not preserved"
            assert not any("boundary" in str(d).lower() for d in final.annotations.description), \
                "unexpected concatenation seam annotation in the final file"

            avail = _availability_fields(physio_meta, eog_meta, available_signals)
            present = [n for n in FINAL_PHYSIO_NAMES if n in available_signals]
            unavail = [n for n in FINAL_PHYSIO_NAMES if n not in available_signals]
            n_eeg = len(mne.pick_types(final.info, eeg=True, exclude=[]))
            cv = task_spec.get('color_version')
            final.info['description'] = (
                f"20072026 CONTINUOUS clean file for run {run_meta['source_run']}. Full original 1200 Hz "
                f"timeline preserved (no crop/concat). ICA fitted on 300 Hz task copy -> {int(ica.n_components_)} "
                f"comps, exclusions ({len(ica.exclude)}): {ica.exclude}; APPLIED to full 1200 Hz continuous EEG. "
                f"Bad EEG ({len(original_bad)}): {original_bad or 'none'}; average reference. Physiology cleaned "
                f"on the continuous timeline. ECG retained: {retained_ecg}; GSR retained: {retained_gsr} "
                f"(gsr_gain x{gsr_gain:.4g}). AVAILABLE optional channels: {present or 'none (EEG-only)'}; "
                f"UNAVAILABLE: {unavail or 'none'}. EOG_vertical/EOG_horizontal are EXPLORATORY EEG-derived ICA "
                f"ocular sources (veog_ic={veog_ic}, heog_ic={heog_ic}); their absence does NOT invalidate the "
                f"recording. Raw physio removed; NO tonic/phasic/rate/amplitude; NO event detection. "
                + (f"Color version: {cv}. " if task == 'color' and cv else "")
                + f"Layout: {n_eeg} EEG + {len(present)} optional cleaned channel(s).")

            # ---- (6) SAVE — one file per recording; overwrite HARD-CODED False (no overwrite, no rename) ----
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists():                               # appeared during processing -> never clobber
                raise FileExistsError(f"Output appeared during processing; refusing to overwrite: {out_path}")
            final.save(str(out_path), fmt='single', overwrite=False)
            print(f"   saved continuous file: {out_path}  ({final.n_times} samples @ {orig_sfreq:g} Hz; "
                  f"optional channels: {present or 'none (EEG-only)'})")

        warn_msgs = _summarize_warnings(caught)
        LAST_PREPROCESS_OUTPUTS = {
            "status": "success", "source_run": run_meta['source_run'], "subject": subj, "session": sess,
            "task": task, "stem": stem, "output_fif_path": str(out_path),
            "sfreq": orig_sfreq, "n_times": orig_n, "duration_sec": round(orig_n / orig_sfreq, 2),
            "n_eeg": n_eeg, "retained_ecg": retained_ecg, "retained_gsr": retained_gsr,
            "gsr_gain": (float(gsr_gain) if physio_meta.get("eda_available") else None),
            "ecg_scores": _fmt_scores(ecg_scores), "gsr_scores": _fmt_scores(gsr_scores),
            "bad_eeg": list(original_bad), "ica_converged": bool(ica_fit_info.get("ica_converged")),
            "ica_n_components": int(ica.n_components_), "ica_exclusions": [int(x) for x in ica.exclude],
            "veog_ic": veog_ic, "heog_ic": heog_ic, "file_size_bytes": int(out_path.stat().st_size),
            "warnings": warn_msgs, "error_reason": None, "ica_fit_info": ica_fit_info, **avail}
        return "success"
    except Exception as exc:
        LAST_PREPROCESS_ERROR = str(exc)
        print(f"  ERROR processing {edf_path.name}: {exc}")
        import traceback
        traceback.print_exc()
        LAST_PREPROCESS_OUTPUTS = {"status": "failed", "source_run": edf_path.name, "subject": subj,
                                   "session": sess, "task": task, "stem": stem,
                                   "output_fif_path": str(out_path),
                                   "warnings": _summarize_warnings(locals().get("caught")),
                                   "error_reason": str(exc)}
        return "failed"


# ============================================================================
# BATCH
# ============================================================================
SUMMARY_COLUMNS = [
    "source_run", "subject", "session", "task", "status", "output_fif_path", "sfreq", "n_times",
    "duration_sec", "n_eeg", "retained_ecg", "retained_gsr", "gsr_gain", "ecg_scores", "gsr_scores",
    "bad_eeg", "ica_converged", "ica_n_components", "ica_exclusions", "veog_ic", "heog_ic",
    "ecg_available", "ecg_unavailable_reason", "eda_available", "eda_unavailable_reason",
    "rsp_available", "rsp_unavailable_reason", "eog_vertical_available", "eog_vertical_unavailable_reason",
    "eog_horizontal_available", "eog_horizontal_unavailable_reason", "available_non_eeg_channels",
    "unavailable_modalities", "file_size_bytes", "warnings", "error_reason"]
SUMMARY_CSV_NAME = "batch_20072026_summary.csv"


def _summary_record(outputs):
    """One rich row for the batch summary from LAST_PREPROCESS_OUTPUTS (any status)."""
    o = outputs or {}
    row = {c: o.get(c) for c in SUMMARY_COLUMNS}
    be = o.get("bad_eeg")
    row["bad_eeg"] = ",".join(map(str, be)) if isinstance(be, (list, tuple)) else be
    ex = o.get("ica_exclusions")
    row["ica_exclusions"] = json.dumps(list(ex)) if isinstance(ex, (list, tuple)) else ex
    return row


def _stem_of(row):
    """Recording stem for a summary row (from 'stem', else derived from the output filename)."""
    return row.get("stem") or Path(str(row.get("output_fif_path", ""))).name.replace(
        "_desc-clean_multimodal.fif", "")


def _load_existing_summary(output_parent_folder):
    """Resume support: return {stem: row} from a prior summary CSV (exactly one row per stem). A prior
    'success'/'skipped_existing' whose output file has since vanished is dropped so it is re-attempted;
    prior 'failed'/'failed_existing_invalid' rows are kept (and will be retried and REPLACED)."""
    path = Path(output_parent_folder) / SUMMARY_CSV_NAME
    if not path.is_file():
        return {}
    try:
        prev = pd.read_csv(path).to_dict("records")
    except Exception as exc:
        print(f"  (could not read existing summary {path}: {exc}; starting a fresh summary)")
        return {}
    by_stem = {}
    for r in prev:
        stem = _stem_of(r)
        if not stem:
            continue
        status = str(r.get("status"))
        outp = str(r.get("output_fif_path", ""))
        if status in ("success", "skipped_existing") and not (outp and Path(outp).is_file()):
            continue                                          # output vanished -> drop so it is re-attempted
        by_stem[stem] = r                                     # one row per stem (last CSV occurrence wins)
    return by_stem


def _save_summary(records_by_stem, output_parent_folder):
    """Write exactly one row per recording stem. 'stem' is kept after the declared summary columns."""
    out = Path(output_parent_folder)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(records_by_stem.values()))
    cols = SUMMARY_COLUMNS + [c for c in df.columns if c not in SUMMARY_COLUMNS]
    df.reindex(columns=cols).to_csv(out / SUMMARY_CSV_NAME, index=False)


# Fields refreshed from the current validation on a skipped_existing resume (fresh wins); everything else
# in SKIP_PRESERVE_FIELDS (+ the per-modality unavailable-reason fields) is carried over from the prior row.
SKIP_UPDATE_FIELDS = ["status", "output_fif_path", "sfreq", "n_times", "duration_sec", "n_eeg",
                      "file_size_bytes", "ecg_available", "eda_available", "rsp_available",
                      "eog_vertical_available", "eog_horizontal_available",
                      "available_non_eeg_channels", "unavailable_modalities", "warnings", "error_reason"]
SKIP_PRESERVE_FIELDS = ["source_run", "subject", "session", "task", "retained_ecg", "retained_gsr",
                        "gsr_gain", "ecg_scores", "gsr_scores", "bad_eeg", "ica_converged",
                        "ica_n_components", "ica_exclusions", "veog_ic", "heog_ic"]


def _is_present(v):
    """True unless v is None, pandas/NumPy NaN, or a blank string (blank/NaN are treated as missing)."""
    if v is None:
        return False
    if isinstance(v, float) and np.isnan(v):
        return False
    if isinstance(v, str) and not v.strip():
        return False
    return True


def _merged_skipped_row(prev, fresh):
    """Build the summary row for a skipped_existing recording that has a prior row: keep the COMPLETE prior
    provenance and overlay ONLY freshly-validated header/availability fields. Per-modality reasons become
    None when the channel is now available, else the prior real reason (if any) else the fresh placeholder.
    Scientific provenance is kept from prior when present; blank/NaN prior values fall back to fresh. Exactly
    one row per stem."""
    merged = dict(prev)                                       # complete prior row
    for k in SKIP_UPDATE_FIELDS:                              # freshly validated / may have changed -> fresh
        merged[k] = fresh.get(k)
    for nm, (akey, rkey) in _OPTIONAL_MAP.items():            # reason: None if available now; else prior|fresh
        if merged.get(akey):
            merged[rkey] = None
        else:
            pv = prev.get(rkey)
            merged[rkey] = pv if _is_present(pv) else fresh.get(rkey)
    for k in SKIP_PRESERVE_FIELDS:                            # keep prior provenance; blank/NaN -> fresh
        if not _is_present(merged.get(k)):
            merged[k] = fresh.get(k)
    merged["stem"] = fresh.get("stem")
    return merged


def update_summary_for_single(output_parent_folder, stem, status):
    """Single-mode: update batch_20072026_summary.csv (in OUTPUT_ROOT) with the SAME stem-keyed,
    one-row-per-recording logic as batch mode, for EVERY status. A fresh success stores the complete
    LAST_PREPROCESS_OUTPUTS; a skipped_existing with a prior row preserves the complete prior provenance.
    Never touches the FIF. Returns the written row."""
    records = _load_existing_summary(output_parent_folder)
    prev = records.get(stem)
    rec = dict(LAST_PREPROCESS_OUTPUTS or {"status": status, "stem": stem,
                                           "error_reason": LAST_PREPROCESS_ERROR})
    rec.setdefault("stem", stem)
    fresh = {**_summary_record(rec), "stem": rec["stem"]}
    records[stem] = _merged_skipped_row(prev, fresh) if (status == "skipped_existing" and prev) else fresh
    _save_summary(records, output_parent_folder)
    return records[stem]


def process_all_participants(base_folder, output_parent_folder):
    """Process every sub-*/ses-*/eeg/*_eeg.edf (sub-006 globally excluded: below-chance behaviour). Resumable and keyed by
    recording stem: EVERY discovered EDF is passed to preprocess_file(), which VALIDATES any existing output
    BEFORE loading the EDF / physiology cleaning / ICA (so completed recordings are cheap and re-checked, not
    trusted blindly). Each result REPLACES that stem's summary row, so the CSV holds exactly one row per
    recording. There is NO pre-validation skip: a valid existing output -> 'skipped_existing', an invalid
    one -> 'failed_existing_invalid', a missing one is processed normally."""
    sub_dirs = sorted(d.name for d in Path(base_folder).glob('sub-*') if d.is_dir())
    if not sub_dirs:
        print("No participant folders found")
        return
    records = _load_existing_summary(output_parent_folder)     # {stem: row}; each result replaces its row
    if records:
        print(f"Resuming: {len(records)} prior summary rows loaded (every EDF is re-validated below).")
    print(f"Found {len(sub_dirs)} participant(s): {', '.join(sub_dirs)}")
    ok = skip = fail_invalid = fail = excluded = 0
    for pid in sub_dirs:
        if pid == "sub-006":
            print("[sub-006] GLOBALLY EXCLUDED (below-chance behaviour across tasks; not invited for "
                  "session 2) -> not preprocessed, no output saved, no summary row.")
            excluded += 1
            continue
        for ses_dir in sorted(d for d in (Path(base_folder) / pid).glob('ses-*') if d.is_dir()):
            for f in sorted((ses_dir / 'eeg').glob('*_eeg.edf')):
                _, _, stem, _ = _expected_output_path(f, output_parent_folder)
                prev = records.get(stem)                          # prior summary row (if any) for provenance reuse
                status = preprocess_file(str(f), output_parent_folder)   # validates existing output first
                rec = dict(LAST_PREPROCESS_OUTPUTS or {"status": status, "stem": stem,
                                                       "source_run": f.name, "error_reason": LAST_PREPROCESS_ERROR})
                rec.setdefault("stem", stem)
                fresh = {**_summary_record(rec), "stem": rec["stem"]}
                # skipped_existing with a prior row -> keep the COMPLETE prior provenance, overlay fresh fields
                records[rec["stem"]] = (_merged_skipped_row(prev, fresh)
                                        if (status == "skipped_existing" and prev) else fresh)
                if status == "success":
                    ok += 1
                elif status == "skipped_existing":
                    skip += 1
                elif status == "failed_existing_invalid":
                    fail_invalid += 1
                elif status == "excluded_subject":
                    excluded += 1                                 # (not reached in batch; sub-006 skipped above)
                else:
                    fail += 1
                _save_summary(records, output_parent_folder)
    _save_summary(records, output_parent_folder)
    print(f"\nDONE — {ok} success, {skip} skipped_existing, {fail_invalid} failed_existing_invalid, "
          f"{fail} failed, {excluded} excluded. Summary: {Path(output_parent_folder) / SUMMARY_CSV_NAME}")


if __name__ == "__main__":
    output_folder = str(OUTPUT_ROOT)
    if Path(output_folder).name != "batch_preprocessed_data_20072026":
        print(f"Refusing to run: OUTPUT_ROOT must be batch_preprocessed_data_20072026, got {output_folder}")
        raise SystemExit(1)
    print("=" * 72)
    print("PREPROCESSING 20072026 — ONE continuous multimodal CLEAN FIF per recording (1200 Hz)")
    print(f"Run mode: {RUN_MODE}\nData:   {DATA_FOLDER}\nOutput: {output_folder}")
    print("=" * 72)

    if RUN_MODE == "single":
        if not SINGLE_FILE:
            print("RUN_MODE='single' but SINGLE_FILE is None.")
            raise SystemExit(1)
        status = preprocess_file(str(SINGLE_FILE), output_folder)
        _, _, single_stem, _ = _expected_output_path(SINGLE_FILE, output_folder)
        update_summary_for_single(output_folder, single_stem, status)   # persist one stem-keyed row (no FIF touch)
        print(f"   {SUMMARY_CSV_NAME}: updated one row for {single_stem} (status={status}).")
        if status == "skipped_existing":
            print("\nDONE — a VALID output already exists; left unchanged (nothing reprocessed or overwritten).")
        elif status == "success":
            print("\nDONE — 1 success, 0 failed.")
        elif status == "failed_existing_invalid":
            print("\nDONE — existing output FAILED validation; left unchanged (NOT overwritten/deleted). "
                  "See the validation failure above.")
        elif status == "excluded_subject":
            print("\nDONE — sub-006 is globally excluded; nothing was processed or saved.")
        else:
            print("\nDONE — 0 success, 1 failed.")
    elif RUN_MODE == "batch":
        if not Path(DATA_FOLDER).is_dir():
            print(f"Data folder not found: {DATA_FOLDER}")
            raise SystemExit(1)
        process_all_participants(str(DATA_FOLDER), output_folder)
    else:
        print(f"Unknown RUN_MODE={RUN_MODE!r} (use 'single' or 'batch')")
        raise SystemExit(1)
