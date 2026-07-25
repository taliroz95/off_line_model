"""EEG feature extraction, MNE-only (2026-06-26 rebuild of extract_eeg_features_rest.py).

EEG path is pure MNE: band-power PSDs now come from mne.time_frequency.psd_array_welch
instead of scipy.signal.welch (values differ very slightly; this is expected). Features
per trial are unchanged:
  per channel : theta_power [4,8], alpha_power [8,13], beta_power [13,30]
  workload (5): frontal_theta, posterior_alpha, low_beta, theta/alpha ratio, engagement
Trials are 8 s windows from each stimulus; features are baseline-corrected against the
resting baseline (power -> 10*log10(trial/baseline) dB; ratios -> subtraction). Reads the
CORRECTED-channel preprocessing output (batch_preprocessed_data_15072026, 2026-07-10); one CSV per
recording -> features_eeg_15072026. (Copy of extract_eeg_25062026.py; only the input/output folders
changed - EEG is unaffected by the channel-selection fix.)
"""
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.time_frequency import psd_array_welch

warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

# ============================================================================
# PATHS / CONSTANTS
# ============================================================================
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_15072026")
OUTPUT_ROOT       = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR           = OUTPUT_ROOT / "features_eeg_15072026"

FEATURE_WINDOW_SEC     = 8.0
MIN_FEATURE_WINDOW_SEC = 1.0
BASELINE_TRIM_SEC      = 3.0
DOWNSAMPLE_HZ          = 300          # EEG features only need <=30 Hz; ~4x faster FFTs

RUN_BATCH = True
FILES = []

TASK_DISPLAY = {"color": "colors", "nback": "nback", "rotation": "rotation", "switch": "switch"}
EASY, HARD = "easy", "hard"
DEFAULT_8_BLOCK_ORDER     = [EASY, HARD, HARD, EASY, EASY, HARD, HARD, EASY]
EARLY_COLOR_6_BLOCK_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD]

# Canonical cognitive-load regions: theta -> frontal-midline, alpha -> posterior,
# low-beta -> FRONTO-CENTRAL (chosen 2026-06-27 by data+literature; see section 45.6/46;
# midline SMA/engagement site, not the old non-specific global average).
WORKLOAD_FRONTAL_THETA_CHANNELS   = ["Fz", "FCz", "Cz"]
WORKLOAD_POSTERIOR_ALPHA_CHANNELS = ["Pz", "P3", "P4", "POz", "Oz", "O1", "O2"]
WORKLOAD_LOW_BETA_CHANNELS        = ["FC1", "FCz", "FC2", "C1", "Cz", "C2"]
# Engagement index uses the CANONICAL fixed Pope et al. (1995) central-parietal sites
# (same electrodes for all three bands), not a global or region-mixed average.
WORKLOAD_ENGAGEMENT_CHANNELS      = ["Cz", "Pz", "P3", "P4", "POz"]
WORKLOAD_BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "low_beta": (13.0, 20.0)}


# ============================================================================
# BIDS / TASK DESIGN
# ============================================================================
def parse_bids_stem(path: Path):
    path = Path(path); name = path.name
    if name.endswith("_desc-preprocessed_eeg.fif"):
        stem = name[: -len("_desc-preprocessed_eeg.fif")]
    elif name.endswith(".fif"):
        stem = name[:-4]
    else:
        stem = path.stem
    m = re.search(r"(?P<subject>sub-\d+)_(?P<session>ses-[A-Za-z0-9]+)_"
                  r"task-(?P<task>[^_]+)_run-(?P<run>[^_]+)", stem)
    if m is None:
        raise ValueError(f"Could not infer subject/session/task from path: {path}")
    return m.group("subject"), m.group("session"), m.group("task").lower(), stem


def subject_number(subject: str) -> int:
    m = re.search(r"sub-(\d+)", str(subject))
    if m is None:
        raise ValueError(f"Unexpected subject label: {subject}")
    return int(m.group(1))


def get_task_design(subject: str, task: str):
    n = subject_number(subject); task = task.lower()
    if task == "switch":
        return {"training_trials": 24, "n_blocks": 8, "trials_per_block": 40, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "nback":
        return {"training_trials": 22, "n_blocks": 8, "trials_per_block": 40, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "rotation":
        return {"training_trials": 12, "n_blocks": 8, "trials_per_block": 12, "block_order": DEFAULT_8_BLOCK_ORDER}
    if task == "color":
        if n <= 3:
            return {"training_trials": 8, "n_blocks": 6, "trials_per_block": 20, "block_order": EARLY_COLOR_6_BLOCK_ORDER}
        return {"training_trials": 8, "n_blocks": 8, "trials_per_block": 16, "block_order": DEFAULT_8_BLOCK_ORDER}
    raise ValueError(f"Unsupported task: {task}")


def get_channels_by_type(raw, ch_type):
    return [n for n, t in zip(raw.ch_names, raw.get_channel_types()) if t == ch_type]


def _annotation_samples(raw, predicate):
    descs = [str(d).strip().lower() for d in raw.annotations.description]
    onsets = np.asarray(raw.annotations.onset, dtype=float)
    idx = [i for i, d in enumerate(descs) if predicate(d)]
    if not idx:
        return np.array([], dtype=int)
    s = np.asarray(raw.time_as_index(onsets[idx], use_rounding=True), int) - raw.first_samp
    return np.unique(s[(s >= 0) & (s < raw.n_times)])


def get_stimulus_samples(raw):
    s = _annotation_samples(raw, lambda d: d == "stimulus")
    if s.size == 0:
        raise ValueError("No 'stimulus' annotations found.")
    return s


def get_boundary_samples(raw):
    return _annotation_samples(raw, lambda d: "boundary" in d or d.startswith("bad") or d.startswith("edge"))


def select_test_stimuli(stim_samples, design, stem):
    stim_samples = np.asarray(stim_samples, dtype=int)
    expected = int(design["n_blocks"] * design["trials_per_block"])
    training = int(design["training_trials"]); n = len(stim_samples)
    if n == expected:
        return stim_samples
    if n == expected + training:
        return stim_samples[training:]
    if n > expected:
        warnings.warn(f"{stem}: {n} stimuli, expected {expected}; using last {expected}.")
        return stim_samples[-expected:]
    raise ValueError(f"{stem}: too few stimulus annotations ({n}<{expected}).")


def build_trial_table(stim_samples, raw, design, boundary_samples, subject, session, task, stem):
    tpb = int(design["trials_per_block"]); order = list(design["block_order"])
    fs = float(raw.info["sfreq"])
    desired = int(round(FEATURE_WINDOW_SEC * fs)); min_len = int(round(MIN_FEATURE_WINDOW_SEC * fs))
    boundary_samples = np.asarray(boundary_samples, dtype=int)
    rows = []
    for trial_zero, start in enumerate(stim_samples):
        block_idx = trial_zero // tpb + 1
        condition = order[block_idx - 1]
        nb = boundary_samples[boundary_samples > start]
        end = min(int(start + desired), int(nb[0]) if nb.size else int(raw.n_times), int(raw.n_times))
        rows.append({"subject": subject, "session": session, "task": task, "run_stem": stem,
                     "block": int(block_idx), "condition": condition, "y": 0 if condition == EASY else 1,
                     "window_start_sample": int(start), "window_end_sample": int(end),
                     "valid_window": bool(max(0, end - int(start)) >= min_len)})
    return pd.DataFrame(rows)


def make_file_label(subject, session, task):
    return f"{TASK_DISPLAY.get(task, task)}_{str(subject_number(subject)).zfill(2)}{session.replace('ses-', '')}"


# ============================================================================
# PSD / BAND POWER (MNE Welch)
# ============================================================================
def safe_segment(signal, start, end):
    x = np.asarray(signal, dtype=float).ravel()
    start, end = max(0, int(start)), min(int(end), x.size)
    return x[start:end] if end > start else np.array([], dtype=float)


def _mne_psd(segment, fs, n_per_seg, n_overlap, n_fft):
    """Welch PSD via MNE (window='hamming', density scaling). Returns (freqs, pxx)."""
    seg = np.asarray(segment, dtype=float).ravel()
    seg = seg[np.isfinite(seg)]
    if seg.size < 4:
        return np.array([]), np.array([])
    n_per_seg = int(min(n_per_seg, seg.size))
    if n_per_seg < 4:
        return np.array([]), np.array([])
    n_overlap = int(min(n_overlap, max(0, n_per_seg - 1)))
    n_fft = int(max(n_fft, n_per_seg))
    try:
        psds, freqs = psd_array_welch(seg[np.newaxis, :], sfreq=float(fs), fmin=0.0, fmax=np.inf,
                                      n_fft=n_fft, n_overlap=n_overlap, n_per_seg=n_per_seg,
                                      window="hamming", average="mean", verbose=False)
        return freqs, psds[0]
    except Exception:
        return np.array([]), np.array([])


def bandpower_from_psd(pxx, freqs, band, strict_upper=False):
    pxx = np.asarray(pxx, dtype=float).ravel(); freqs = np.asarray(freqs, dtype=float).ravel()
    if pxx.size == 0 or pxx.size != freqs.size:
        return np.nan
    lo, hi = float(band[0]), float(band[1])
    mask = (freqs >= lo) & (freqs < hi) if strict_upper else (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return np.nan
    try:
        return float(np.trapezoid(pxx[mask], freqs[mask]))
    except AttributeError:
        return float(np.trapz(pxx[mask], freqs[mask]))


def _match_channels_case_insensitive(available, requested):
    lookup = {str(n).lower(): n for n in available}
    out = []
    for req in requested:
        orig = lookup.get(str(req).lower())
        if orig is not None and orig not in out:
            out.append(orig)
    return out


def _safe_finite_mean(values):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else np.nan


def eeg_bands_for_segment(segment, fs):
    """theta/alpha/beta band power for one EEG segment (standard config: n_per_seg=0.5*fs)."""
    seg = np.asarray(segment, dtype=float).ravel()
    if seg.size < 4 or not np.isfinite(seg).any():
        return [np.nan, np.nan, np.nan]
    f, pxx = _mne_psd(seg, fs, int(0.5 * fs), int(0.25 * fs), int(8 * fs))
    return [bandpower_from_psd(pxx, f, [4, 8]),
            bandpower_from_psd(pxx, f, [8, 13]),
            bandpower_from_psd(pxx, f, [13, 30])]


def workload_psd(segment, fs):
    """Workload config PSD: n_per_seg=2*fs, n_overlap=50%, n_fft=8*fs."""
    nper = int(2.0 * fs)
    return _mne_psd(segment, fs, nper, int(nper * 0.5), int(8.0 * fs))


# ============================================================================
# PER-TRIAL EEG FEATURE EXTRACTION
# ============================================================================
def extract_eeg_features_for_trials(raw, trial_df):
    """Per trial: standard theta/alpha/beta per channel + 5 aggregated workload features."""
    fs = float(raw.info["sfreq"])
    eeg_chs = get_channels_by_type(raw, "eeg")
    if not eeg_chs:
        raise ValueError("No EEG channels found in preprocessed FIF.")
    n_ch, n_trials = len(eeg_chs), len(trial_df)

    data = raw.get_data(picks=eeg_chs) * 1e6
    starts = trial_df["window_start_sample"].to_numpy(int)
    ends = trial_df["window_end_sample"].to_numpy(int)
    valid = trial_df["valid_window"].to_numpy(bool)

    frontal_idx = [eeg_chs.index(c) for c in _match_channels_case_insensitive(eeg_chs, WORKLOAD_FRONTAL_THETA_CHANNELS)]
    posterior_idx = [eeg_chs.index(c) for c in _match_channels_case_insensitive(eeg_chs, WORKLOAD_POSTERIOR_ALPHA_CHANNELS)]
    frontocentral_idx = [eeg_chs.index(c) for c in _match_channels_case_insensitive(eeg_chs, WORKLOAD_LOW_BETA_CHANNELS)]
    engagement_idx = [eeg_chs.index(c) for c in _match_channels_case_insensitive(eeg_chs, WORKLOAD_ENGAGEMENT_CHANNELS)]

    eeg_block = np.full((n_trials, n_ch * 3), np.nan)
    W_theta = np.full((n_trials, n_ch), np.nan)
    W_alpha = np.full((n_trials, n_ch), np.nan)
    W_lowbeta = np.full((n_trials, n_ch), np.nan)

    for ci in range(n_ch):
        sig = data[ci]
        for ti in range(n_trials):
            if not valid[ti]:
                continue
            seg = safe_segment(sig, starts[ti], ends[ti])
            eeg_block[ti, ci * 3:ci * 3 + 3] = eeg_bands_for_segment(seg, fs)
            fw, pxw = workload_psd(seg, fs)
            W_theta[ti, ci] = bandpower_from_psd(pxw, fw, WORKLOAD_BANDS["theta"], strict_upper=True)
            W_alpha[ti, ci] = bandpower_from_psd(pxw, fw, WORKLOAD_BANDS["alpha"], strict_upper=True)
            W_lowbeta[ti, ci] = bandpower_from_psd(pxw, fw, WORKLOAD_BANDS["low_beta"], strict_upper=True)

    eeg_names = []
    for ch in eeg_chs:
        eeg_names += [f"theta_power_{ch}", f"alpha_power_{ch}", f"beta_power_{ch}"]
    eeg_df = pd.DataFrame(eeg_block, columns=eeg_names)

    wl_cols = ["workload_frontal_theta_power", "workload_posterior_alpha_power",
               "workload_low_beta_power", "workload_theta_alpha_ratio", "workload_engagement_index"]
    wl = {c: np.full(n_trials, np.nan) for c in wl_cols}
    for ti in range(n_trials):
        if not valid[ti]:
            continue
        # Each band over its canonical region (LINEAR power here; *_power cols become dB at baseline).
        # 2026-06-27: low-beta -> fronto-central; engagement -> canonical Pope central-parietal sites.
        frontal_theta = _safe_finite_mean(W_theta[ti, frontal_idx]) if frontal_idx else np.nan
        posterior_alpha = _safe_finite_mean(W_alpha[ti, posterior_idx]) if posterior_idx else np.nan
        low_beta = _safe_finite_mean(W_lowbeta[ti, frontocentral_idx]) if frontocentral_idx else np.nan

        # theta/alpha ratio: LINEAR ratio of the LINEAR regional powers (a ratio is not a power, so
        # it is NOT log-transformed; one never divides dB values).
        ratio = (frontal_theta / posterior_alpha
                 if np.isfinite(frontal_theta) and np.isfinite(posterior_alpha) and posterior_alpha > 0
                 else np.nan)
        # Pope (1995) engagement index beta/(alpha+theta) over the canonical fixed central-parietal
        # sites (Cz/Pz/P3/P4/POz), the SAME electrodes for all three bands; LINEAR (sum in denominator).
        e_beta = _safe_finite_mean(W_lowbeta[ti, engagement_idx]) if engagement_idx else np.nan
        e_alpha = _safe_finite_mean(W_alpha[ti, engagement_idx]) if engagement_idx else np.nan
        e_theta = _safe_finite_mean(W_theta[ti, engagement_idx]) if engagement_idx else np.nan
        if np.isfinite(e_beta) and np.isfinite(e_alpha) and np.isfinite(e_theta):
            denom = e_alpha + e_theta
            engagement = e_beta / denom if denom > 0 else np.nan
        else:
            engagement = np.nan

        wl["workload_frontal_theta_power"][ti] = frontal_theta
        wl["workload_posterior_alpha_power"][ti] = posterior_alpha
        wl["workload_low_beta_power"][ti] = low_beta
        wl["workload_theta_alpha_ratio"][ti] = ratio
        wl["workload_engagement_index"][ti] = engagement

    workload_df = pd.DataFrame(wl); workload_df.index = eeg_df.index
    return pd.concat([eeg_df, workload_df], axis=1)


# ============================================================================
# BASELINE + PER-FILE SAVE
# ============================================================================
def _baseline_fif_path(fif_path):
    suf = "_desc-preprocessed_eeg.fif"
    return fif_path.with_name(fif_path.name[: -len(suf)] + "_desc-baseline_eeg.fif") \
        if fif_path.name.endswith(suf) else None


def build_baseline_windows(n_times, fs):
    """8 s windows at 4 s step (50% overlap) after a 3 s trim; one whole-segment fallback."""
    n_times = int(n_times)
    win = int(round(FEATURE_WINDOW_SEC * fs)); step = max(1, int(round((FEATURE_WINDOW_SEC / 2.0) * fs)))
    start0 = (lambda t: t if t < n_times else 0)(int(round(BASELINE_TRIM_SEC * fs)))
    spans = [(s, s + win) for s in range(start0, n_times - win + 1, step)] if n_times - start0 >= win else []
    if not spans:
        spans = [(min(start0, max(0, n_times - 1)), n_times)]
    return pd.DataFrame([{"subject": "", "session": "", "task": "", "run_stem": "", "block": 0,
                          "condition": "", "y": 0, "window_start_sample": int(s),
                          "window_end_sample": int(e), "valid_window": True} for s, e in spans])


def compute_baseline_eeg_features(baseline_fif):
    """Average per-window baseline EEG feature vector (8 s windows, same as trials)."""
    rb = mne.io.read_raw_fif(str(baseline_fif), preload=True, verbose="ERROR")
    eeg_chs = get_channels_by_type(rb, "eeg")
    if eeg_chs:
        rb.pick(eeg_chs)
    if DOWNSAMPLE_HZ and float(rb.info["sfreq"]) > DOWNSAMPLE_HZ:
        rb.resample(DOWNSAMPLE_HZ, verbose="ERROR")
    bdf = build_baseline_windows(int(rb.n_times), float(rb.info["sfreq"]))
    return extract_eeg_features_for_trials(rb, bdf).mean(axis=0, skipna=True)


def baseline_correct(feat_df, baseline_vec):
    """Power features -> 10*log10(trial/baseline) dB; ratio/index features -> subtraction."""
    out = feat_df.copy()
    for col in out.columns:
        b = float(baseline_vec.get(col, np.nan)); t = out[col].to_numpy(dtype=float)
        if "_power" in col:
            with np.errstate(divide="ignore", invalid="ignore"):
                out[col] = np.where((t > 0) & (b > 0) & np.isfinite(b), 10.0 * np.log10(t / b), np.nan)
        else:
            out[col] = t - b
    return out


def process_and_save(fif_path):
    fif_path = Path(fif_path)
    subject, session, task, stem = parse_bids_stem(fif_path)
    design = get_task_design(subject, task); label = make_file_label(subject, session, task)
    print(f"\n[{label}]  {fif_path.name}")
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")

    eeg_chs = get_channels_by_type(raw, "eeg")
    if eeg_chs:
        raw.pick(eeg_chs)
    if DOWNSAMPLE_HZ and float(raw.info["sfreq"]) > DOWNSAMPLE_HZ:
        raw.resample(DOWNSAMPLE_HZ, verbose="ERROR")

    stim_test = select_test_stimuli(get_stimulus_samples(raw), design, stem)
    trial_df = build_trial_table(stim_test, raw, design, get_boundary_samples(raw),
                                 subject, session, task, stem)
    print(f"  {len(trial_df)} trials ({int(trial_df['valid_window'].sum())} valid); "
          f"extracting over {len(eeg_chs)} EEG channels at {raw.info['sfreq']:.0f} Hz...")
    eeg_df = extract_eeg_features_for_trials(raw, trial_df)

    bfif = _baseline_fif_path(fif_path)
    if bfif is None or not bfif.exists():
        print(f"  WARNING: no baseline FIF; skipping {label}."); return
    print("  baseline-correcting against resting baseline...")
    eeg_df = baseline_correct(eeg_df, compute_baseline_eeg_features(bfif))

    meta = pd.DataFrame({"subject": trial_df["subject"].to_numpy(), "session": trial_df["session"].to_numpy(),
                         "task": trial_df["task"].to_numpy(), "label": label,
                         "block": trial_df["block"].to_numpy(), "condition": trial_df["condition"].to_numpy(),
                         "y": trial_df["y"].to_numpy()})
    out = pd.concat([meta, eeg_df.reset_index(drop=True)], axis=1)
    EEG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EEG_DIR / f"{label}_eeg.csv"
    out.to_csv(out_path, index=False)
    print(f"  saved {eeg_df.shape[1]} EEG features x {len(out)} trials -> {out_path.name}")


def get_input_fifs():
    all_fifs = sorted(PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif")) \
        if PREPROCESSED_ROOT.exists() else []
    if RUN_BATCH:
        if not all_fifs:
            raise FileNotFoundError(f"No preprocessed FIFs under: {PREPROCESSED_ROOT}")
        print(f"Batch mode: {len(all_fifs)} files found.")
        return all_fifs
    return [Path(p) for p in FILES if Path(p).exists()]


if __name__ == "__main__":
    print(f"\n{'='*60}\nEXTRACT EEG FEATURES (MNE Welch, 25062026)\n{'='*60}")
    for fif in get_input_fifs():
        try:
            process_and_save(fif)
        except Exception as exc:
            print(f"  WARNING: {Path(fif).name}: {exc}")
    print(f"\nDone. EEG features -> {EEG_DIR}")
