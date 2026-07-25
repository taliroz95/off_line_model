"""extract_physio_features.py

Part 1 of 3 (split from analysis_generalization_minimal.py, no logic changes).

Extracts the physiological (ECG / GSR / RESP) features per trial for each
preprocessed FIF file and SAVES them, one CSV per recording, to
    OUTPUT_ROOT / "features_physio" / "<label>_physio.csv"

Each CSV holds the trial metadata (subject, session, task, label, condition, y)
followed by the physiological feature columns.

File selection (set at the top of the file, no runtime prompt needed):
  * RUN_BATCH = True  -> process every FIF under PREPROCESSED_ROOT.
  * RUN_BATCH = False -> process only the paths listed in FILES.
  An interactive prompt is offered only as a fallback when a real terminal is
  attached, so the script never hangs/raises KeyboardInterrupt on input().
"""

import json
import re
import sys
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from mne.preprocessing.ecg import qrs_detector   # MNE-native QRS / R-peak detector

warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

# =============================================================================
# PATHS / CONSTANTS
# =============================================================================
# Reads the REST-aware preprocessing output (preprocessing_rest_20062026.py),
# which also saves a <stem>_desc-baseline_eeg.fif resting-baseline file per run.
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_rest_ecgclean_20062026")
OUTPUT_ROOT       = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
PHYSIO_DIR        = OUTPUT_ROOT / "features_physio_rest_ecgclean"   # baseline-corrected, Kubios-cleaned ECG

FEATURE_WINDOW_SEC     = 8.0
MIN_FEATURE_WINDOW_SEC = 1.0

# Resting-baseline windowing: the baseline feature vector is computed at the SAME
# 8 s window length as the trials (not over the whole ~30 s rest in one shot),
# then averaged across windows. The first BASELINE_TRIM_SEC seconds are dropped
# (noisy onset / GSR orienting response). Windows are tiled with 50 % overlap
# (step = FEATURE_WINDOW_SEC / 2) so even short (~20 s) rests yield several
# windows; overlap does not bias any feature (incl. SCR counts) because the
# baseline is a single averaged reference, not independent samples.
BASELINE_TRIM_SEC = 3.0

# -----------------------------------------------------------------------------
# RUN SETTINGS  -- edit these instead of answering a prompt at runtime.
# This avoids the input() call hanging / being interrupted when the script is
# launched without a real interactive terminal (e.g. the PyCharm Run window).
# -----------------------------------------------------------------------------
RUN_BATCH = True       # True  -> process EVERY preprocessed FIF under PREPROCESSED_ROOT
                       # False -> process only the files listed in FILES below
FILES = [              # used only when RUN_BATCH = False
    # r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_varica\sub-001\ses-a\eeg\sub-001_ses-a_task-nback_run-01_desc-preprocessed_eeg.fif",
]

TASK_DISPLAY = {"color": "colors", "nback": "nback", "rotation": "rotation", "switch": "switch"}

EASY = "easy"
HARD = "hard"
DEFAULT_8_BLOCK_ORDER     = [EASY, HARD, HARD, EASY, EASY, HARD, HARD, EASY]
EARLY_COLOR_6_BLOCK_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD]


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
            "block": int(block_idx), "condition": condition, "y": y,
            "window_start_sample": int(start_sample),
            "window_end_sample": int(end_sample),
            "valid_window": bool(actual_len >= min_len),
        })
    return pd.DataFrame(rows)


def make_file_label(subject, session, task):
    disp = TASK_DISPLAY.get(task, task)
    num  = str(subject_number(subject)).zfill(2)
    ses  = session.replace("ses-", "")
    return f"{disp}_{num}{ses}"


def safe_segment(signal, start, end):
    x = np.asarray(signal, dtype=float).ravel()
    start = max(0, int(start))
    end   = min(int(end), x.size)
    if end <= start:
        return np.array([], dtype=float)
    return x[start:end]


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
# PHYSIOLOGICAL FEATURE EXTRACTION (computed features only)
# =============================================================================
def detect_ecg_peaks_adaptive(segment, fs):
    """R-peak detection using MNE's native QRS detector
    (mne.preprocessing.ecg.qrs_detector): a 5-35 Hz band-pass + adaptive
    thresholding QRS detector, for consistency with the MNE-based pipeline and
    more robust beat detection than the previous prominence heuristic (which
    could insert spurious beats and corrupt the RR series). Returns sample
    indices of detected R-peaks within `segment`."""
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < int(1.0 * fs) or not np.isfinite(segment).any():
        return np.array([], dtype=int)
    sig = np.nan_to_num(segment, nan=np.nanmedian(segment))
    try:
        peaks = qrs_detector(float(fs), sig)
    except Exception:
        return np.array([], dtype=int)
    return np.asarray(peaks, dtype=int)


def ecg_features_for_segment(segment, fs):
    """ecg: mean_RR, std_RR, mean_HR, std_HR.

    Frequency-domain HRV (LF_power, HF_power, LF_HF_ratio) was removed: it is
    unstable on 8 s windows, far shorter than the minutes-long segments that
    reliable spectral HRV requires.
    """
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan] * 4
    r_locs       = detect_ecg_peaks_adaptive(segment, fs)
    rr_intervals = np.diff(r_locs) / float(fs)
    mean_rr  = float(np.nanmean(rr_intervals)) if rr_intervals.size else np.nan
    std_rr   = float(np.nanstd(rr_intervals))  if rr_intervals.size else np.nan
    hr       = 60.0 / rr_intervals              if rr_intervals.size else np.array([])
    mean_hr  = float(np.nanmean(hr))            if hr.size else np.nan
    std_hr   = float(np.nanstd(hr))             if hr.size else np.nan
    return [mean_rr, std_rr, mean_hr, std_hr]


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


def ecg_features_from_peaks(peaks, fs):
    """ECG features from a set of (Kubios-corrected) R-peak sample indices that
    fall inside one window: mean_RR, std_RR, mean_HR, std_HR."""
    peaks = np.sort(np.asarray(peaks, dtype=int))
    if peaks.size < 2:
        return [np.nan] * 4
    rr = np.diff(peaks) / float(fs)
    rr = rr[np.isfinite(rr) & (rr > 0)]
    if rr.size < 1:
        return [np.nan] * 4
    hr = 60.0 / rr
    return [float(np.mean(rr)), float(np.std(rr)), float(np.mean(hr)), float(np.std(hr))]


def extract_physio_features_for_trials(raw, trial_df, ecg_rpeaks=None):
    """ECG uses the corrected whole-recording R-peaks (ecg_rpeaks, sample indices)
    when provided; otherwise it falls back to per-segment MNE detection. GSR/RESP
    are unchanged."""
    fs       = float(raw.info["sfreq"])
    ecg_chs  = get_channels_by_type(raw, "ecg")
    gsr_chs  = get_channels_by_type(raw, "gsr")
    resp_chs = get_channels_by_type(raw, "resp")
    n_trials = len(trial_df)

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

    ecg_names  = ["ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR"]
    resp_names = ["resp_rate_per_min", "resp_respiration_amplitude"]
    gsr_names  = ["gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL", "gsr_SCR_count",
                  "gsr_mean_SCR_amplitude", "gsr_mean_SCR_latency", "gsr_SCR_area"]

    # ---- ECG: from corrected R-peaks per window (or per-segment fallback) ----
    if ecg_chs and ecg_rpeaks is not None and len(ecg_rpeaks):
        peaks = np.asarray(ecg_rpeaks, dtype=int)
        vals = []
        for _, r in trial_df.iterrows():
            if not r["valid_window"]:
                vals.append([np.nan] * 4); continue
            s = int(r["window_start_sample"]); e = int(r["window_end_sample"])
            vals.append(ecg_features_from_peaks(peaks[(peaks >= s) & (peaks < e)], fs))
        ecg_block = np.asarray(vals, dtype=float)
    else:
        ecg_block, _ = physio_block(ecg_chs, ecg_features_for_segment, ecg_names, 4)

    resp_block, _ = physio_block(resp_chs, resp_features_for_segment, resp_names, 2)
    gsr_block, _  = physio_block(gsr_chs, gsr_features_for_segment, gsr_names, 7)

    blocks = [ecg_block, resp_block, gsr_block]
    names = ecg_names + resp_names + gsr_names
    return pd.DataFrame(np.hstack(blocks), columns=names)


# =============================================================================
# PER-FILE PROCESSING + SAVE
# =============================================================================
def _baseline_fif_path(fif_path):
    """Path to the matching resting-baseline FIF written by the rest preprocessing."""
    name = fif_path.name
    suf = "_desc-preprocessed_eeg.fif"
    if name.endswith(suf):
        return fif_path.with_name(name[: -len(suf)] + "_desc-baseline_eeg.fif")
    return None


def _rpeaks_json_path(fif_path, kind="task"):
    """Path to the corrected-R-peaks JSON sidecar (task or baseline)."""
    name = fif_path.name
    suf = "_desc-preprocessed_eeg.fif"
    if not name.endswith(suf):
        return None
    base = name[: -len(suf)]
    fn = f"{base}_desc-rpeaks.json" if kind == "task" else f"{base}_desc-baseline-rpeaks.json"
    return fif_path.with_name(fn)


def _load_rpeaks(path):
    """Load corrected R-peak sample indices from a JSON sidecar, or None."""
    if path is None or not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return np.asarray(d.get("rpeak_samples", []), dtype=int)
    except Exception:
        return None


def build_baseline_windows(n_times, fs):
    """Multi-row trial_df tiling the resting baseline into 8 s windows at 50 %
    overlap (4 s step), after dropping the first BASELINE_TRIM_SEC seconds.
    Fallback: if fewer than one full 8 s window fits after the trim, use the
    whole remaining segment as a single window. The per-window ECG path uses the
    corrected R-peaks falling inside each window automatically."""
    n_times = int(n_times)
    win  = int(round(FEATURE_WINDOW_SEC * fs))
    step = max(1, int(round((FEATURE_WINDOW_SEC / 2.0) * fs)))
    trim = int(round(BASELINE_TRIM_SEC * fs))
    start0 = trim if trim < n_times else 0

    spans = []
    if n_times - start0 >= win:
        s = start0
        while s + win <= n_times:
            spans.append((s, s + win))
            s += step
    if not spans:                                  # fallback: whole remaining segment
        spans.append((min(start0, max(0, n_times - 1)), n_times))

    return pd.DataFrame([{
        "subject": "", "session": "", "task": "", "run_stem": "", "block": 0,
        "condition": "", "y": 0,
        "window_start_sample": int(s), "window_end_sample": int(e), "valid_window": True,
    } for s, e in spans])


def compute_baseline_physio_features(baseline_fif, ecg_rpeaks=None):
    """One baseline physio feature vector (same columns as the per-trial features),
    computed at the SAME 8 s window length as the trials: tile the rest into
    overlapping 8 s windows (BASELINE_TRIM_SEC dropped) and AVERAGE the per-window
    feature rows (ECG from corrected peaks within each window). This removes the
    30 s-vs-8 s window-length mismatch that biased extensive features (SCR_count /
    SCR_area / std_SCL / slope, ecg_std_*); intensive features are unchanged."""
    rb = mne.io.read_raw_fif(str(baseline_fif), preload=True, verbose="ERROR")
    bdf = build_baseline_windows(int(rb.n_times), float(rb.info["sfreq"]))
    feats = extract_physio_features_for_trials(rb, bdf, ecg_rpeaks=ecg_rpeaks)
    return feats.mean(axis=0, skipna=True)   # Series: col -> baseline value (avg over windows)


def baseline_correct(feat_df, baseline_vec):
    """Express each physio trial feature relative to the resting baseline by
    subtraction (no physio feature here is a spectral power)."""
    out = feat_df.copy()
    for col in out.columns:
        out[col] = out[col].to_numpy(dtype=float) - float(baseline_vec.get(col, np.nan))
    return out


def process_and_save(fif_path):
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

    # corrected (MNE + Kubios) R-peaks from the preprocessing sidecar
    task_rpeaks = _load_rpeaks(_rpeaks_json_path(fif_path, "task"))
    if task_rpeaks is None:
        print("  note: no R-peaks sidecar found; ECG falls back to per-segment MNE detection.")
    phys_df = extract_physio_features_for_trials(raw, trial_df, ecg_rpeaks=task_rpeaks)

    # ---- resting-baseline correction (added) ----
    bfif = _baseline_fif_path(fif_path)
    if bfif is None or not bfif.exists():
        print(f"  WARNING: no baseline FIF ({bfif.name if bfif else 'n/a'}); skipping this recording.")
        return
    print("  baseline-correcting physio features against resting baseline...")
    base_rpeaks = _load_rpeaks(_rpeaks_json_path(fif_path, "baseline"))
    phys_df = baseline_correct(phys_df, compute_baseline_physio_features(bfif, ecg_rpeaks=base_rpeaks))

    out = pd.DataFrame({
        "subject":   trial_df["subject"].to_numpy(),
        "session":   trial_df["session"].to_numpy(),
        "task":      trial_df["task"].to_numpy(),
        "label":     label,
        "block":     trial_df["block"].to_numpy(),
        "condition": trial_df["condition"].to_numpy(),
        "y":         trial_df["y"].to_numpy(),
    })
    out = pd.concat([out, phys_df.reset_index(drop=True)], axis=1)

    PHYSIO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PHYSIO_DIR / f"{label}_physio.csv"
    out.to_csv(out_path, index=False)
    print(f"    {len(trial_df)} trials  |  {phys_df.shape[1]} physio features  ->  {out_path.name}")


# =============================================================================
# FILE SELECTION
# =============================================================================
def _interactive():
    """True only when a real interactive terminal is attached to stdin."""
    try:
        return bool(sys.stdin) and sys.stdin.isatty()
    except Exception:
        return False


def get_input_fifs():
    all_fifs = sorted(PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif")) \
        if PREPROCESSED_ROOT.exists() else []

    if RUN_BATCH:
        if not all_fifs:
            raise FileNotFoundError(f"No preprocessed FIF files found under: {PREPROCESSED_ROOT}")
        print(f"Batch mode: {len(all_fifs)} files found.")
        return all_fifs

    # RUN_BATCH is False: take the explicit FILES list, or ask interactively
    # ONLY if a real terminal is attached (otherwise fail with a clear message
    # instead of hanging on input()).
    raw_paths = list(FILES)
    if not raw_paths:
        if _interactive():
            if all_fifs:
                print(f"Example path of the first file:\n  {all_fifs[0]}")
            print("Enter FIF file paths (one per line; blank line to finish):")
            while True:
                line = input("  path > ").strip().strip('"')
                if not line:
                    break
                raw_paths.append(line)
        else:
            raise SystemExit(
                "RUN_BATCH is False but FILES is empty and no interactive terminal "
                "is attached.\nEdit the script: set RUN_BATCH = True, or list paths in FILES."
            )

    paths = []
    for p in raw_paths:
        p = Path(str(p).strip().strip('"'))
        if p.exists() and p.suffix.lower() == ".fif":
            paths.append(p)
        else:
            print(f"  Skipping (not found / not a FIF): {p}")
    return paths


if __name__ == "__main__":
    print(f"\n{'='*60}\nEXTRACT PHYSIOLOGICAL FEATURES\n{'='*60}")
    fifs = get_input_fifs()
    if not fifs:
        print("No files to process.")
    else:
        for fif in fifs:
            try:
                process_and_save(fif)
            except Exception as exc:
                print(f"  WARNING: {Path(fif).name}: {exc}")
        print(f"\nDone. Physio features saved to: {PHYSIO_DIR}")
