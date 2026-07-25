"""Physiological feature extraction, 100% neurokit2 (2026-06-25 rebuild).

Each physiological channel is cleaned + featurised with neurokit2 only, processed ONCE
over the whole recording, then sliced per 8 s window and baseline-corrected by subtraction:
  ECG  -> nk.ecg_clean + nk.ecg_peaks(correct_artifacts=True) + HRV
  GSR  -> nk.eda_clean + nk.eda_phasic + nk.eda_peaks (canonical SCRs)
  RSP  -> nk.rsp_process (rate + amplitude, RRV)
  EOG  -> nk.eog_clean + nk.eog_findpeaks (blinks from EOG_vertical, the kept eye ICs)

Feature set = the original 13 names (computed the neurokit2 way, for comparability with
sections 32-41) + canonical extras (HRV/RRV/SCR) + new ocular features. Reads the
CORRECTED-channel preprocessing output (batch_preprocessed_data_15072026, 2026-07-10) whose FIFs now
carry the RIGHT physio channel (GSR1 + the cleaner ECG lead) + the EOG channels; writes ->
features_physio_15072026. (Copy of extract_physio_25062026.py; input/output folders changed PLUS the
GSR channel-integrity corrections: the sub-004b/sub-012a rescale GAINS are applied at the SIGNAL level
before feature extraction, and the sub-003b corrupt-GSR feature columns are BLANKED (NaN), both read
from _channel_gsr_rescale_v2.json / _channel_corrupt_mask_v2.json.)
"""
import re
import json
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import neurokit2 as nk

warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

# ============================================================================
# PATHS / CONSTANTS
# ============================================================================
PREPROCESSED_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_15072026")
OUTPUT_ROOT       = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
PHYSIO_DIR        = OUTPUT_ROOT / "features_physio_15072026"

# GSR channel-integrity corrections from the per-recording audit (channel_audit_v2). Reading these JSON
# files is not a script import, so the extractor stays standalone.
_HERE = Path(__file__).resolve().parent


def _load_json(name):
    p = _HERE / name
    try:
        return json.load(open(p)) if p.exists() else {}
    except Exception:
        return {}


GSR_RESCALE = _load_json("_channel_gsr_rescale_v2.json")        # {label: {channel, gain, raw_range}}
GSR_CORRUPT_MASK = _load_json("_channel_corrupt_mask_v2.json")  # {label: {cols: [gsr_...]}}

FEATURE_WINDOW_SEC     = 8.0
MIN_FEATURE_WINDOW_SEC = 1.0
BASELINE_TRIM_SEC      = 3.0

RUN_BATCH = True
FILES = []

TASK_DISPLAY = {"color": "colors", "nback": "nback", "rotation": "rotation", "switch": "switch"}
EASY, HARD = "easy", "hard"
DEFAULT_8_BLOCK_ORDER     = [EASY, HARD, HARD, EASY, EASY, HARD, HARD, EASY]
EARLY_COLOR_6_BLOCK_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD]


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
    """0-based sample indices (within data) of annotations whose lowered desc matches predicate."""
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
# NEUROKIT2 WHOLE-RECORDING PROCESSING
# ============================================================================
def _chan(raw, ch_type=None, name=None):
    """First channel of a type (or a named channel) as a float array, else None."""
    if name is not None:
        return np.asarray(raw.get_data(picks=[name]).squeeze(), float) if name in raw.ch_names else None
    chs = get_channels_by_type(raw, ch_type)
    return np.asarray(raw.get_data(picks=[chs[0]]).squeeze(), float) if chs else None


def nk_process_recording(raw):
    """2026-07-15: READ the neurokit2-cleaned physio channels that preprocessing_15072026 added to the FIF
    (ECG_clean, EDA_clean/tonic/phasic, RSP_rate/amplitude, EOG_*_clean) and run ONLY event detection
    (R-peaks, SCR, blinks) on them. No re-cleaning (done in preprocessing) and no rescale (GSR already
    scaled in preprocessing). If the clean channels are ABSENT (old FIF) it falls back to cleaning from the
    raw channels, so the extractor still works on pre-15072026 data."""
    fs = float(raw.info["sfreq"]); out = {"fs": fs, "n": int(raw.n_times)}

    # ---- ECG: use ECG_clean if present, else clean the raw ECG; then detect R-peaks ----
    ecg_clean = _chan(raw, name="ECG_clean")
    if ecg_clean is None:
        raw_ecg = _chan(raw, "ecg")
        ecg_clean = (nk.ecg_clean(np.nan_to_num(raw_ecg, nan=np.nanmedian(raw_ecg)), sampling_rate=fs)
                     if raw_ecg is not None else None)
    if ecg_clean is not None:
        try:
            _, info = nk.ecg_peaks(np.asarray(ecg_clean, float), sampling_rate=fs, correct_artifacts=True)
            out["ecg_rpeaks"] = np.asarray(info.get("ECG_R_Peaks", []), int)
        except Exception as e:
            print(f"    ECG peaks failed: {e}"); out["ecg_rpeaks"] = np.array([], int)

    # ---- GSR: use EDA_clean/tonic/phasic if present, else clean the raw GSR; then detect SCR ----
    eda_clean = _chan(raw, name="EDA_clean")
    if eda_clean is not None:
        out["eda_clean"] = np.asarray(eda_clean, float)
        out["eda_tonic"] = _chan(raw, name="EDA_tonic")
        out["eda_phasic"] = _chan(raw, name="EDA_phasic")
    else:
        eda = _chan(raw, "gsr")
        if eda is not None:
            clean = np.asarray(nk.eda_clean(np.nan_to_num(eda, nan=np.nanmedian(eda)), sampling_rate=fs), float)
            ph = nk.eda_phasic(clean, sampling_rate=fs)
            out["eda_clean"], out["eda_tonic"], out["eda_phasic"] = (
                clean, ph["EDA_Tonic"].to_numpy(), ph["EDA_Phasic"].to_numpy())
    if out.get("eda_phasic") is not None:
        try:
            _, pinfo = nk.eda_peaks(out["eda_phasic"], sampling_rate=fs)
            out["scr_peaks"] = np.asarray(pinfo.get("SCR_Peaks", []), int)
            out["scr_amp"]   = np.asarray(pinfo.get("SCR_Amplitude", []), float)
        except Exception:
            out["scr_peaks"], out["scr_amp"] = np.array([], int), np.array([], float)

    # ---- RSP: use stored RSP_rate/RSP_amplitude if present, else process the raw respiration ----
    rsp_rate = _chan(raw, name="RSP_rate")
    if rsp_rate is not None:
        out["rsp_rate"] = np.asarray(rsp_rate, float)
        out["rsp_amp"] = _chan(raw, name="RSP_amplitude")
    else:
        rsp = _chan(raw, "resp")
        if rsp is not None:
            try:
                signals, _ = nk.rsp_process(np.nan_to_num(rsp, nan=np.nanmedian(rsp)), sampling_rate=fs)
                out["rsp_rate"] = signals["RSP_Rate"].to_numpy()
                out["rsp_amp"] = signals["RSP_Amplitude"].to_numpy() if "RSP_Amplitude" in signals else None
            except Exception as e:
                print(f"    RSP nk failed: {e}")

    # ---- EOG: use EOG_*_clean if present, else clean the raw EOG; then detect blinks on vertical ----
    veog = _chan(raw, name="EOG_vertical_clean")
    if veog is None:
        rv = _chan(raw, name="EOG_vertical")
        veog = np.asarray(nk.eog_clean(rv, sampling_rate=fs), float) if rv is not None else None
    if veog is not None:
        try:
            out["veog_clean"] = np.asarray(veog, float)
            out["blinks"] = np.asarray(nk.eog_findpeaks(out["veog_clean"], sampling_rate=fs), int)
        except Exception as e:
            print(f"    EOG(V) blinks failed: {e}")
    heog = _chan(raw, name="EOG_horizontal_clean")
    if heog is None:
        rh = _chan(raw, name="EOG_horizontal")
        try:
            heog = np.asarray(nk.eog_clean(rh, sampling_rate=fs), float) if rh is not None else None
        except Exception:
            heog = rh
    if heog is not None:
        out["heog_clean"] = np.asarray(heog, float)
    return out


# 13 original names first, then canonical extras, then ocular (new).
# NOTE: ecg_HRV_SDNN and gsr_SCR_amplitude_canonical were REMOVED 2026-06-27 as exact
# duplicates (SDNN == 1000 x ecg_std_RR; canonical amplitude == gsr_mean_SCR_amplitude).
# A pooled all-feature check confirmed these were the only duplicates -> 22 physio features.
FEATURE_COLUMNS = [
    "ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR",
    "resp_rate_per_min", "resp_respiration_amplitude",
    "gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL", "gsr_SCR_count",
    "gsr_mean_SCR_amplitude", "gsr_mean_SCR_latency", "gsr_SCR_area",
    "ecg_HRV_RMSSD", "ecg_HRV_pNN50",
    "resp_rate_std", "gsr_SCR_area_AUC",
    "eog_blink_count", "eog_blink_rate", "eog_blink_mean_amplitude",
    "eog_heog_std", "eog_heog_range",
]


def features_for_window(out, s, e):
    """Slice the whole-recording neurokit2 outputs to [s, e) and compute the feature row."""
    fs = out["fs"]; dur = max(1e-9, (e - s) / fs); dur_min = dur / 60.0
    f = {c: np.nan for c in FEATURE_COLUMNS}

    rp = out.get("ecg_rpeaks")
    if rp is not None:
        w = rp[(rp >= s) & (rp < e)]
        rr = np.diff(w) / fs; rr = rr[(rr > 0) & np.isfinite(rr)]
        if rr.size:
            hr = 60.0 / rr
            f["ecg_mean_RR"] = float(np.mean(rr)); f["ecg_std_RR"] = float(np.std(rr))
            f["ecg_mean_HR"] = float(np.mean(hr)); f["ecg_std_HR"] = float(np.std(hr))
            rr_ms = rr * 1000.0   # SDNN (= 1000*ecg_std_RR) dropped as a duplicate; rr_ms kept for RMSSD/pNN50
            if rr_ms.size > 1:
                dd = np.diff(rr_ms)
                f["ecg_HRV_RMSSD"] = float(np.sqrt(np.mean(dd ** 2)))
                f["ecg_HRV_pNN50"] = float(100.0 * np.mean(np.abs(dd) > 50.0))

    clean = out.get("eda_clean"); tonic = out.get("eda_tonic"); phasic = out.get("eda_phasic")
    if clean is not None:
        sc = clean[s:e]; tn = tonic[s:e]; ph = phasic[s:e]
        f["gsr_mean_SCL"] = float(np.nanmean(sc)); f["gsr_std_SCL"] = float(np.nanstd(sc))
        if tn.size >= 2:
            t = np.arange(tn.size) / fs
            try:
                f["gsr_slope_SCL"] = float(np.polyfit(t, tn, 1)[0])
            except Exception:
                pass
        sp = out.get("scr_peaks", np.array([], int)); sa = out.get("scr_amp", np.array([], float))
        m = (sp >= s) & (sp < e); peaks_in = sp[m]
        f["gsr_SCR_count"] = int(m.sum())
        amp_in = sa[m] if sa.size == sp.size else np.array([])
        if amp_in.size:
            f["gsr_mean_SCR_amplitude"] = float(np.nanmean(amp_in))           # canonical trough-to-peak
            f["gsr_SCR_area"] = float(np.nansum(amp_in))                      # summed canonical amplitudes
        if peaks_in.size >= 2:
            f["gsr_mean_SCR_latency"] = float(np.mean(np.diff(peaks_in) / fs))
        f["gsr_SCR_area_AUC"] = float(np.trapezoid(np.clip(ph, 0, None), dx=1.0 / fs)) if ph.size else np.nan

    rate = out.get("rsp_rate")
    if rate is not None:
        seg = rate[s:e]
        f["resp_rate_per_min"] = float(np.nanmean(seg)); f["resp_rate_std"] = float(np.nanstd(seg))
        amp = out.get("rsp_amp")
        if amp is not None:
            f["resp_respiration_amplitude"] = float(np.nanmean(amp[s:e]))

    bl = out.get("blinks")
    if bl is not None:
        wb = bl[(bl >= s) & (bl < e)]
        f["eog_blink_count"] = int(wb.size); f["eog_blink_rate"] = float(wb.size / dur_min)
        vc = out.get("veog_clean")
        if vc is not None and wb.size:
            f["eog_blink_mean_amplitude"] = float(np.nanmean(np.abs(vc[wb])))
    hc = out.get("heog_clean")
    if hc is not None:
        seg = hc[s:e]
        if seg.size:
            f["eog_heog_std"] = float(np.nanstd(seg))
            f["eog_heog_range"] = float(np.nanmax(seg) - np.nanmin(seg))
    return f


def extract_physio_features_for_trials(raw, trial_df, processed=None):
    if processed is None:
        processed = nk_process_recording(raw)
    rows = [features_for_window(processed, int(r["window_start_sample"]), int(r["window_end_sample"]))
            if r["valid_window"] else {c: np.nan for c in FEATURE_COLUMNS}
            for _, r in trial_df.iterrows()]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


# ============================================================================
# BASELINE WINDOWING / CORRECTION + PER-FILE SAVE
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
    return pd.DataFrame([{"valid_window": True, "window_start_sample": int(s), "window_end_sample": int(e)}
                         for s, e in spans])


def compute_baseline_physio_features(baseline_fif):
    # 2026-07-15: no GSR rescale here - the baseline FIF's physio was already rescaled + cleaned in
    # preprocessing_15072026 (its EDA_clean/tonic/phasic channels are read directly).
    rb = mne.io.read_raw_fif(str(baseline_fif), preload=True, verbose="ERROR")
    bdf = build_baseline_windows(int(rb.n_times), float(rb.info["sfreq"]))
    return extract_physio_features_for_trials(rb, bdf).mean(axis=0, skipna=True)


def baseline_correct(feat_df, baseline_vec):
    out = feat_df.copy()
    for col in out.columns:
        out[col] = out[col].to_numpy(dtype=float) - float(baseline_vec.get(col, np.nan))
    return out


def process_and_save(fif_path):
    fif_path = Path(fif_path)
    subject, session, task, stem = parse_bids_stem(fif_path)
    design = get_task_design(subject, task); label = make_file_label(subject, session, task)
    print(f"  Loading {fif_path.name}  [{label}]")
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")
    # 2026-07-15: NO rescale here - preprocessing_15072026 already applied the per-session GSR gain and
    # cleaned the physio; the extractor reads the stored clean channels (see nk_process_recording).

    stim_test = select_test_stimuli(get_stimulus_samples(raw), design, stem)
    trial_df = build_trial_table(stim_test, raw, design, get_boundary_samples(raw),
                                 subject, session, task, stem)

    print("  neurokit2 processing (whole recording) + windowing...")
    phys_df = extract_physio_features_for_trials(raw, trial_df)

    bfif = _baseline_fif_path(fif_path)
    if bfif is None or not bfif.exists():
        print(f"  WARNING: no baseline FIF; skipping {label}."); return
    print("  baseline-correcting against resting baseline...")
    phys_df = baseline_correct(phys_df, compute_baseline_physio_features(bfif))

    meta = pd.DataFrame({"subject": trial_df["subject"].to_numpy(), "session": trial_df["session"].to_numpy(),
                         "task": trial_df["task"].to_numpy(), "label": label,
                         "block": trial_df["block"].to_numpy(), "condition": trial_df["condition"].to_numpy(),
                         "y": trial_df["y"].to_numpy()})
    out = pd.concat([meta, phys_df.reset_index(drop=True)], axis=1)
    if label in GSR_CORRUPT_MASK:                   # both GSR channels unusable (sub-003b) -> blank gsr cols
        cols = [c for c in GSR_CORRUPT_MASK[label]["cols"] if c in out.columns]
        out[cols] = np.nan
        print(f"  GSR corrupt -> blanked {len(cols)} gsr feature columns")
    PHYSIO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PHYSIO_DIR / f"{label}_physio.csv"
    out.to_csv(out_path, index=False)
    print(f"    {len(trial_df)} trials | {phys_df.shape[1]} neurokit2 features -> {out_path.name}")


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
    print(f"\n{'='*60}\nEXTRACT PHYSIO FEATURES (neurokit2, 25062026)\n{'='*60}")
    for fif in get_input_fifs():
        try:
            process_and_save(fif)
        except Exception as exc:
            print(f"  WARNING: {Path(fif).name}: {exc}")
    print(f"\nDone. Physio features -> {PHYSIO_DIR}")
