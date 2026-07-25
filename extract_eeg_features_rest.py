"""extract_eeg_features.py

Part 2 of 3 (split from analysis_generalization_minimal.py).

Extracts the EEG features per trial for each preprocessed FIF file and SAVES
them, one CSV per recording, to
    OUTPUT_ROOT / "features_eeg" / "<label>_eeg.csv"

EEG features per trial:
    per channel : theta_power, alpha_power, beta_power
    workload (5): frontal_theta_power, posterior_alpha_power, low_beta_power,
                  theta_alpha_ratio, engagement_index

Each CSV holds the trial metadata (subject, session, task, label, condition, y)
followed by the EEG feature columns.

SPEED NOTE
----------
The raw data is 1200 Hz, but every EEG feature here only needs frequencies up
to 30 Hz. To make extraction much faster the signal is DOWNSAMPLED to
DOWNSAMPLE_HZ (300 Hz) right after loading. This shrinks every FFT ~4x.
The two Welch configurations (standard band powers and workload band powers)
are kept exactly as before; only the sample rate changes, so feature VALUES
differ very slightly from a 1200 Hz run (this is expected with resampling).

File selection (set at the top of the file, no runtime prompt needed):
  * RUN_BATCH = True  -> process every FIF under PREPROCESSED_ROOT.
  * RUN_BATCH = False -> process only the paths listed in FILES.
  An interactive prompt is offered only as a fallback when a real terminal is
  attached, so the script never hangs/raises KeyboardInterrupt on input().
"""

import re
import sys
import time
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

# =============================================================================
# PATHS / CONSTANTS
# =============================================================================
# Reads the REST-aware preprocessing output (preprocessing_rest_20062026.py),
# which also saves a <stem>_desc-baseline_eeg.fif resting-baseline file per run.
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_rest_20062026")
OUTPUT_ROOT       = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR           = OUTPUT_ROOT / "features_eeg_rest"   # baseline-corrected EEG features

FEATURE_WINDOW_SEC     = 8.0
MIN_FEATURE_WINDOW_SEC = 1.0

# Resting-baseline windowing: the baseline feature vector is computed at the SAME
# 8 s window length as the trials (not over the whole ~30 s rest in one shot),
# then averaged across windows. The first BASELINE_TRIM_SEC seconds are dropped
# (noisy onset / orienting response). Windows are tiled with 50 % overlap
# (step = FEATURE_WINDOW_SEC / 2) so even short (~20 s) rests yield several
# windows; overlap does not bias any feature because the baseline is a single
# averaged reference, not a set of independent samples.
BASELINE_TRIM_SEC = 3.0

# Downsample target. EEG features only use frequencies <= 30 Hz, so 300 Hz
# (Nyquist 150 Hz) keeps a wide safety margin while making every FFT ~4x
# smaller than at the original 1200 Hz. Set to None to disable downsampling.
DOWNSAMPLE_HZ = 300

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

WORKLOAD_FRONTAL_THETA_CHANNELS   = ["Fz", "FCz", "Cz"]
WORKLOAD_POSTERIOR_ALPHA_CHANNELS = ["Pz", "P3", "P4", "POz", "Oz", "O1", "O2"]
WORKLOAD_BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "low_beta": (13.0, 20.0)}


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


def safe_welch(segment, fs, desired_nperseg, desired_noverlap, desired_nfft):
    segment = np.asarray(segment, dtype=float).ravel()
    segment = segment[np.isfinite(segment)]
    if segment.size < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    nperseg = int(min(desired_nperseg, segment.size))
    if nperseg < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    noverlap = int(min(desired_noverlap, max(0, nperseg - 1)))
    nfft     = int(max(desired_nfft, nperseg))
    try:
        f, pxx = welch(segment, fs=float(fs), window="hamming", nperseg=nperseg, noverlap=noverlap, nfft=nfft)
        return f, pxx
    except Exception:
        return np.array([], dtype=float), np.array([], dtype=float)


def bandpower_from_psd(pxx, freqs, band, strict_upper=False):
    pxx   = np.asarray(pxx,   dtype=float).ravel()
    freqs = np.asarray(freqs, dtype=float).ravel()
    if pxx.size == 0 or freqs.size == 0 or pxx.size != freqs.size:
        return np.nan
    if strict_upper:
        mask = (freqs >= float(band[0])) & (freqs < float(band[1]))
    else:
        mask = (freqs >= float(band[0])) & (freqs <= float(band[1]))
    if not np.any(mask):
        return np.nan
    try:
        return float(np.trapezoid(pxx[mask], freqs[mask]))
    except AttributeError:
        return float(np.trapz(pxx[mask], freqs[mask]))


# =============================================================================
# WORKLOAD EEG FEATURES
# =============================================================================
def _match_channels_case_insensitive(available_channels, requested_names):
    lookup = {str(name).lower(): name for name in available_channels}
    matched = []
    for req in requested_names:
        orig = lookup.get(str(req).lower())
        if orig is not None and orig not in matched:
            matched.append(orig)
    return matched


def workload_welch_psd(segment, fs):
    segment = np.asarray(segment, dtype=float).ravel()
    segment = segment[np.isfinite(segment)]
    if segment.size < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    nperseg = int(min(int(2.0 * fs), segment.size))
    if nperseg < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    noverlap = int(nperseg * 0.5)
    nfft     = int(max(int(8.0 * fs), nperseg))
    try:
        f, pxx = welch(segment, fs=float(fs), window="hamming", detrend="constant",
                       scaling="density", nperseg=nperseg, noverlap=noverlap, nfft=nfft)
        return f, pxx
    except Exception:
        return np.array([], dtype=float), np.array([], dtype=float)


def _safe_finite_mean(values):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


# =============================================================================
# EEG FEATURE EXTRACTION (computed features only)
# =============================================================================
def eeg_bands_for_segment(segment, fs):
    """theta [4,8], alpha [8,13], beta [13,30] band power for one EEG segment
    (standard Welch config: nperseg=0.5*fs)."""
    segment = np.asarray(segment, dtype=float).ravel()
    if segment.size < 4 or not np.isfinite(segment).any():
        return [np.nan, np.nan, np.nan]
    f, pxx = safe_welch(segment, fs, int(0.5 * fs), int(0.25 * fs), int(8 * fs))
    return [bandpower_from_psd(pxx, f, [4, 8]),
            bandpower_from_psd(pxx, f, [8, 13]),
            bandpower_from_psd(pxx, f, [13, 30])]


def extract_eeg_features_for_trials(raw, trial_df):
    """Single pass over EEG channels computing, per trial:
       * standard band powers theta/alpha/beta  (Welch config A)
       * workload band powers theta/alpha/low-beta per channel  (Welch config B),
         later aggregated across channels into the 5 workload features.
    Both Welch configurations are unchanged; this just avoids the previous
    double channel-loop and per-channel raw.get_data() calls.
    """
    fs       = float(raw.info["sfreq"])
    eeg_chs  = get_channels_by_type(raw, "eeg")
    if not eeg_chs:
        raise ValueError("No EEG channels found in preprocessed FIF.")
    n_ch     = len(eeg_chs)
    n_trials = len(trial_df)

    data   = raw.get_data(picks=eeg_chs) * 1e6              # (n_ch, n_times) in uV, read once
    starts = trial_df["window_start_sample"].to_numpy(dtype=int)
    ends   = trial_df["window_end_sample"].to_numpy(dtype=int)
    valid  = trial_df["valid_window"].to_numpy(dtype=bool)

    frontal_chs   = _match_channels_case_insensitive(eeg_chs, WORKLOAD_FRONTAL_THETA_CHANNELS)
    posterior_chs = _match_channels_case_insensitive(eeg_chs, WORKLOAD_POSTERIOR_ALPHA_CHANNELS)
    frontal_idx   = [eeg_chs.index(c) for c in frontal_chs]
    posterior_idx = [eeg_chs.index(c) for c in posterior_chs]
    if not frontal_chs:
        print("    note: no frontal channels found -> workload_frontal_theta_power = NaN")
    if not posterior_chs:
        print("    note: no posterior channels found -> workload_posterior_alpha_power = NaN")

    eeg_block = np.full((n_trials, n_ch * 3), np.nan)       # theta/alpha/beta per channel
    W_theta   = np.full((n_trials, n_ch), np.nan)           # workload band powers per channel
    W_alpha   = np.full((n_trials, n_ch), np.nan)
    W_lowbeta = np.full((n_trials, n_ch), np.nan)

    report_every = max(1, n_ch // 6)
    for ci, ch in enumerate(eeg_chs):
        sig = data[ci]
        for ti in range(n_trials):
            if not valid[ti]:
                continue
            seg = safe_segment(sig, starts[ti], ends[ti])
            # standard theta/alpha/beta (Welch config A)
            eeg_block[ti, ci * 3:ci * 3 + 3] = eeg_bands_for_segment(seg, fs)
            # workload theta/alpha/low-beta (Welch config B)
            fw, pxw = workload_welch_psd(seg, fs)
            W_theta[ti, ci]   = bandpower_from_psd(pxw, fw, WORKLOAD_BANDS["theta"],    strict_upper=True)
            W_alpha[ti, ci]   = bandpower_from_psd(pxw, fw, WORKLOAD_BANDS["alpha"],    strict_upper=True)
            W_lowbeta[ti, ci] = bandpower_from_psd(pxw, fw, WORKLOAD_BANDS["low_beta"], strict_upper=True)
        if (ci + 1) % report_every == 0 or (ci + 1) == n_ch:
            print(f"    EEG channels processed: {ci + 1:>2}/{n_ch}")

    eeg_names = []
    for ch in eeg_chs:
        eeg_names += [f"theta_power_{ch}", f"alpha_power_{ch}", f"beta_power_{ch}"]
    eeg_df = pd.DataFrame(eeg_block, columns=eeg_names)

    # ---- Aggregate workload band powers across channels (per trial; cheap) ----
    print("    aggregating workload features across channels...")
    wl_cols = ["workload_frontal_theta_power", "workload_posterior_alpha_power",
               "workload_low_beta_power", "workload_theta_alpha_ratio",
               "workload_engagement_index"]
    wl = {c: np.full(n_trials, np.nan) for c in wl_cols}
    for ti in range(n_trials):
        if not valid[ti]:
            continue
        frontal_theta   = _safe_finite_mean(W_theta[ti, frontal_idx]) if frontal_idx else np.nan
        posterior_alpha = _safe_finite_mean(W_alpha[ti, posterior_idx]) if posterior_idx else np.nan
        low_beta_global = _safe_finite_mean(W_lowbeta[ti, :])
        global_theta    = _safe_finite_mean(W_theta[ti, :])
        global_alpha    = _safe_finite_mean(W_alpha[ti, :])

        if np.isfinite(posterior_alpha) and posterior_alpha > 0 and np.isfinite(frontal_theta):
            theta_alpha_ratio = frontal_theta / posterior_alpha
        else:
            theta_alpha_ratio = np.nan

        if np.isfinite(global_alpha) and np.isfinite(global_theta) and np.isfinite(low_beta_global):
            denom = global_alpha + global_theta
            engagement = low_beta_global / denom if (np.isfinite(denom) and denom > 0) else np.nan
        else:
            engagement = np.nan

        wl["workload_frontal_theta_power"][ti]   = frontal_theta
        wl["workload_posterior_alpha_power"][ti] = posterior_alpha
        wl["workload_low_beta_power"][ti]        = low_beta_global
        wl["workload_theta_alpha_ratio"][ti]     = theta_alpha_ratio
        wl["workload_engagement_index"][ti]      = engagement

    workload_df = pd.DataFrame(wl)
    workload_df.index = eeg_df.index
    return pd.concat([eeg_df, workload_df], axis=1)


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


def build_baseline_windows(n_times, fs):
    """Multi-row trial_df tiling the resting baseline into 8 s windows at 50 %
    overlap (4 s step), after dropping the first BASELINE_TRIM_SEC seconds.
    Fallback: if fewer than one full 8 s window fits after the trim, use the
    whole remaining segment as a single window (so short/clipped rests still
    yield a baseline). Columns match what extract_*_features_for_trials expects."""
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


def compute_baseline_eeg_features(baseline_fif):
    """One baseline EEG feature vector (same columns as the per-trial features),
    computed at the SAME 8 s window length as the trials: tile the rest into
    overlapping 8 s windows (BASELINE_TRIM_SEC dropped) and AVERAGE the per-window
    feature rows. This removes the 30 s-vs-8 s window-length mismatch that biased
    extensive features; intensive features (band powers) are unchanged."""
    rb = mne.io.read_raw_fif(str(baseline_fif), preload=True, verbose="ERROR")
    eeg_chs = get_channels_by_type(rb, "eeg")
    if eeg_chs:
        rb.pick(eeg_chs)
    if DOWNSAMPLE_HZ and float(rb.info["sfreq"]) > DOWNSAMPLE_HZ:
        rb.resample(DOWNSAMPLE_HZ, verbose="ERROR")
    bdf = build_baseline_windows(int(rb.n_times), float(rb.info["sfreq"]))
    feats = extract_eeg_features_for_trials(rb, bdf)
    return feats.mean(axis=0, skipna=True)   # Series: col -> baseline value (avg over windows)


def baseline_correct(feat_df, baseline_vec):
    """Express each trial feature relative to the resting baseline:
       power features (band powers, workload powers) -> 10*log10(trial / baseline)  [dB]
       ratio / index features                        -> trial - baseline.
    """
    out = feat_df.copy()
    for col in out.columns:
        b = float(baseline_vec.get(col, np.nan))
        t = out[col].to_numpy(dtype=float)
        if "_power" in col:
            with np.errstate(divide="ignore", invalid="ignore"):
                out[col] = np.where((t > 0) & (b > 0) & np.isfinite(b),
                                    10.0 * np.log10(t / b), np.nan)
        else:
            out[col] = t - b
    return out


def process_and_save(fif_path):
    fif_path = Path(fif_path)
    subject, session, task, stem = parse_bids_stem(fif_path)
    design = get_task_design(subject, task)
    label  = make_file_label(subject, session, task)

    t_start = time.perf_counter()
    print(f"\n[{label}]  {fif_path.name}")

    print("  reading FIF...")
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")

    # Keep EEG channels only (annotations are preserved), then downsample.
    eeg_chs = get_channels_by_type(raw, "eeg")
    if eeg_chs:
        raw.pick(eeg_chs)
    orig_fs = float(raw.info["sfreq"])
    if DOWNSAMPLE_HZ and orig_fs > DOWNSAMPLE_HZ:
        print(f"  resampling {orig_fs:.0f} -> {DOWNSAMPLE_HZ} Hz...")
        raw.resample(DOWNSAMPLE_HZ, verbose="ERROR")

    print("  locating stimulus trials...")
    stim_all   = get_annotation_samples(raw, "stimulus")
    stim_test  = select_test_stimuli(stim_all, design, stem)
    boundaries = get_boundary_samples(raw)
    trial_df   = build_trial_table(stim_test, raw, design, boundaries, subject, session, task, stem)
    print(f"    {len(trial_df)} trials ({int(trial_df['valid_window'].sum())} valid)")

    print(f"  extracting EEG features over {len(eeg_chs)} channels at {raw.info['sfreq']:.0f} Hz...")
    t_extract = time.perf_counter()
    eeg_df = extract_eeg_features_for_trials(raw, trial_df)
    print(f"    extraction took {time.perf_counter() - t_extract:.1f}s")

    # ---- resting-baseline correction (added) ----
    bfif = _baseline_fif_path(fif_path)
    if bfif is None or not bfif.exists():
        print(f"  WARNING: no baseline FIF ({bfif.name if bfif else 'n/a'}); skipping this recording.")
        return
    print("  baseline-correcting features against resting baseline...")
    baseline_vec = compute_baseline_eeg_features(bfif)
    eeg_df = baseline_correct(eeg_df, baseline_vec)

    out = pd.DataFrame({
        "subject":   trial_df["subject"].to_numpy(),
        "session":   trial_df["session"].to_numpy(),
        "task":      trial_df["task"].to_numpy(),
        "label":     label,
        "block":     trial_df["block"].to_numpy(),
        "condition": trial_df["condition"].to_numpy(),
        "y":         trial_df["y"].to_numpy(),
    })
    out = pd.concat([out, eeg_df.reset_index(drop=True)], axis=1)

    EEG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EEG_DIR / f"{label}_eeg.csv"
    out.to_csv(out_path, index=False)
    print(f"  saved {eeg_df.shape[1]} EEG features x {len(out)} trials -> {out_path.name}  "
          f"[file took {time.perf_counter() - t_start:.1f}s]")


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
    print(f"\n{'='*60}\nEXTRACT EEG FEATURES\n{'='*60}")
    fifs = get_input_fifs()
    if not fifs:
        print("No files to process.")
    else:
        for fif in fifs:
            try:
                process_and_save(fif)
            except Exception as exc:
                print(f"  WARNING: {Path(fif).name}: {exc}")
        print(f"\nDone. EEG features saved to: {EEG_DIR}")
