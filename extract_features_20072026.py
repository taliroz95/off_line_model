"""extract_features_20072026.py  — standalone feature extractor for the 20072026 continuous multimodal
clean-data pipeline. Reads ONE continuous 1200 Hz FIF per recording (sub-*/ses-*/eeg/*_desc-clean_multimodal.fif),
builds one canonical window table, extracts only the requested modalities, and writes exactly ONE feature CSV
per recording into a configuration-hashed folder. Does NOT: re-clean saved channels, reapply the GSR gain,
read events.tsv/old sidecars, run any decoder (no StandardScaler/SVM/CV/imputation). Config-driven; no input().

Design source of truth: preprocessing_20072026.py output contract + the approved extract_features design.
Grounded feature math: extract_eeg_15072026.py (Welch/regions), extract_physio_15072026.py (ECG/EDA), with the
approved corrections (window-local respiration from cycle indices; LF/HF removed; only ICA-EOG exploratory).
"""
import os
import sys
import json
import platform
import hashlib
import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from mne.time_frequency import psd_array_welch
import neurokit2 as nk

# NOTE: no global warnings.filterwarnings("ignore") — warnings are captured LOCALLY per recording and
# preserved in the extraction audit. mne.set_log_level controls MNE's own logger (not Python warnings).
mne.set_log_level("ERROR")

# ============================================================================
# VERSIONS
# ============================================================================
EXTRACTION_VERSION = "extract_features_20072026.v1"
FEATURE_SCHEMA_VERSION = "schema_20072026.v2"   # v2: constant expected-count columns + snapshot key fix
PREPROCESSING_VERSION = "preprocessing_20072026"
BLOCK_RECONSTRUCTION_VERSION = "blockrecon_20072026.v1"
ECG_FEATUREDEF_VERSION = "ecg_20072026.v1"      # time-domain HRV only; LF/HF removed
EDA_FEATUREDEF_VERSION = "eda_20072026.v1"
RSP_FEATUREDEF_VERSION = "rsp_20072026.v1"      # window-local cycle-based
OCULAR_FEATUREDEF_VERSION = "ocular_20072026.v1"

# ============================================================================
# EXECUTION CONFIG (NOT part of the scientific hash)
# ============================================================================
INPUT_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_20072026")
PREPROC_SUMMARY_PATH = INPUT_ROOT / "batch_20072026_summary.csv"
FEATURES_PARENT = INPUT_ROOT / "features_20072026"

RUN_MODE = "single"          # "single" (one SINGLE_FILE) or "batch"
SINGLE_FILE = None           # absolute path to one *_desc-clean_multimodal.fif
OVERWRITE = False

# ============================================================================
# SCIENTIFIC CONFIG (all of this feeds the configuration hash)
# ============================================================================
SELECTED_MODALITIES = {"eeg"}
MODALITY_TOKENS = {"eeg", "ecg", "eda", "rsp", "eog_vertical", "eog_horizontal"}
MODALITY_GROUPS = {
    "physio": {"ecg", "eda", "rsp"},
    "eog": {"eog_vertical", "eog_horizontal"},
    "all": {"eeg", "ecg", "eda", "rsp", "eog_vertical", "eog_horizontal"},
}

WINDOW_MODE = "block_tiling"          # or "stimulus_locked"
WINDOW_SIZE_SEC = 8.0
WINDOW_STEP_SEC = 8.0
# matched-duration baseline: derived, not fixed.
BASELINE_WINDOW_SIZE_SEC = WINDOW_SIZE_SEC
BASELINE_WINDOW_STEP_SEC = WINDOW_SIZE_SEC / 2.0     # deterministic: half the window; overridable
BASELINE_TRIM_START_SEC = 3.0
BASELINE_TRIM_END_SEC = 0.0

EEG_DOWNSAMPLE_HZ = 300
EEG_BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "low_beta": (13.0, 20.0)}
WELCH = {"n_per_seg_sec": 2.0, "overlap_frac": 0.5, "n_fft_sec": 8.0, "window": "hamming", "average": "mean"}
# 62 EEG channels (CHANNEL_LABELS_64 minus A1/A2, FP->Fp), canonical fixed schema order.
EEG_CHANNELS_62 = [
    "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AF4", "AF8", "F7", "F5", "F3",
    "F1", "Fz", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1",
    "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "Cz",
    "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2",
    "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4",
    "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
    "F9", "F10",
]
REGION_FRONTAL_THETA = ["Fz", "FCz", "Cz"]
REGION_POSTERIOR_ALPHA = ["Pz", "P3", "P4", "POz", "Oz", "O1", "O2"]
REGION_LOW_BETA = ["FC1", "FCz", "FC2", "C1", "Cz", "C2"]
REGION_ENGAGEMENT = ["Cz", "Pz", "P3", "P4", "POz"]

# minimum supporting events (insufficient -> NaN, never fabricated)
MIN_RPEAKS_HR = 2
MIN_RR_HRV = 3            # >=3 RR intervals -> >=2 successive differences for RMSSD/pNN50
MIN_RR_SD = 2
MIN_CYCLES_RATE = 1
MIN_CYCLES_SD = 2

RSP_CLEAN_METHOD = "khodadad2018"
EDA_AMPLITUDE_MIN = 0.1   # nk.eda_peaks default (relative); whole-segment scope

OPTIONAL_CHANNELS = ["ECG_clean", "EDA_clean", "RSP_clean", "EOG_vertical", "EOG_horizontal"]
FORBIDDEN_CHANNELS = ["ECG1", "ECG2", "GSR1", "GSR2", "Respiration",
                      "EDA_tonic", "EDA_phasic", "RSP_rate", "RSP_amplitude",
                      "EOG_vertical_clean", "EOG_horizontal_clean"]

EASY, HARD = "easy", "hard"
DEFAULT_8_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD, HARD, EASY]
EARLY_COLOR_6_ORDER = [EASY, HARD, HARD, EASY, EASY, HARD]

# sub-001 ses-a fixation-based reconstruction rules (from preprocessing_20072026.build_keep_intervals)
SUB001A_RULES = {
    "nback":    {"training_fix": 22, "n_blocks": 8, "fix_per_block": 40, "total_fix": 342},
    "switch":   {"training_fix": 24, "n_blocks": 8, "fix_per_block": 40, "total_fix": 344},
    "rotation": {"training_fix": 1,  "n_blocks": 8, "fix_per_block": 12, "total_fix": 97},
    "color":    {"training_fix": 8,  "n_blocks": 6, "fix_per_block": 20, "total_fix": 128},
}
TASK_ALIASES = {"colors": "color", "colour": "color"}


# ============================================================================
# 1. CONFIGURATION VALIDATION + MODALITY EXPANSION + HASH + FOLDER
# ============================================================================
def expand_selected_modalities(selected):
    """Expand aliases (physio/eog/all) -> individual tokens; dedup; reject unknown. EEG is NOT auto-added."""
    expanded = set()
    for tok in selected:
        t = str(tok).strip().lower()
        if t in MODALITY_GROUPS:
            expanded |= set(MODALITY_GROUPS[t])
        elif t in MODALITY_TOKENS:
            expanded.add(t)
        else:
            raise ValueError(f"Unknown modality token: {tok!r} (allowed: {sorted(MODALITY_TOKENS)} "
                             f"or groups {sorted(MODALITY_GROUPS)})")
    return expanded


def validate_configuration():
    if WINDOW_MODE not in ("block_tiling", "stimulus_locked"):
        raise ValueError(f"WINDOW_MODE must be block_tiling|stimulus_locked, got {WINDOW_MODE!r}")
    if OVERWRITE:
        raise RuntimeError("OVERWRITE must be False for this extractor version.")
    expanded = expand_selected_modalities(SELECTED_MODALITIES)
    print(f"[cfg] requested={sorted(SELECTED_MODALITIES)} -> expanded={sorted(expanded)}  "
          f"window_mode={WINDOW_MODE} w={WINDOW_SIZE_SEC}s step={WINDOW_STEP_SEC}s "
          f"baseline w={BASELINE_WINDOW_SIZE_SEC}s step={BASELINE_WINDOW_STEP_SEC}s")
    return expanded


def canonical_configuration(expanded_modalities):
    """The scientific configuration dict (execution values excluded)."""
    return {
        "extraction_version": EXTRACTION_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_root": INPUT_ROOT.name,
        "expanded_modalities": sorted(expanded_modalities),
        "window_mode": WINDOW_MODE,
        "window_size_sec": WINDOW_SIZE_SEC,
        "window_step_sec": WINDOW_STEP_SEC,
        "baseline_window_size_sec": BASELINE_WINDOW_SIZE_SEC,
        "baseline_window_step_sec": BASELINE_WINDOW_STEP_SEC,
        "baseline_trim_start_sec": BASELINE_TRIM_START_SEC,
        "baseline_trim_end_sec": BASELINE_TRIM_END_SEC,
        "block_reconstruction_version": BLOCK_RECONSTRUCTION_VERSION,
        "acq_skip_policy": "benign_trailing_ignore__internal_or_uncertain_fail_loud",
        "eeg_downsample_hz": EEG_DOWNSAMPLE_HZ,
        "eeg_channels": EEG_CHANNELS_62,
        "eeg_regions": {"frontal_theta": REGION_FRONTAL_THETA, "posterior_alpha": REGION_POSTERIOR_ALPHA,
                        "low_beta": REGION_LOW_BETA, "engagement": REGION_ENGAGEMENT},
        "eeg_bands": EEG_BANDS,
        "welch": WELCH,
        "ecg_featuredef_version": ECG_FEATUREDEF_VERSION,
        "eda_featuredef_version": EDA_FEATUREDEF_VERSION,
        "rsp_featuredef_version": RSP_FEATUREDEF_VERSION,
        "ocular_featuredef_version": OCULAR_FEATUREDEF_VERSION,
        "min_events": {"rpeaks_hr": MIN_RPEAKS_HR, "rr_hrv": MIN_RR_HRV, "rr_sd": MIN_RR_SD,
                       "cycles_rate": MIN_CYCLES_RATE, "cycles_sd": MIN_CYCLES_SD},
        "baseline_correction_rules": {"eeg_power": "dB(task/mean_baseline_linear)",
                                      "eeg_ratio_index": "task_minus_mean_baseline",
                                      "physio": "task_minus_mean_baseline"},
        "feature_role_defs": "only ICA-EOG exploratory; EEG/ECG/EDA/RSP scientific = primary_model_candidate",
        # ---- scientific constants that change extracted values (must be in the hash) ----
        "band_edges": "theta[4,8) alpha[8,13) low_beta[13,20) beta[13,30]",
        "beta_upper_bound": "inclusive_30Hz",
        "sd_ddof": 0,                                              # np.std default population SD
        "eda_amplitude_min": EDA_AMPLITUDE_MIN,
        "eda_phasic_method": "neurokit_default",
        "eda_peaks_method": "neurokit_default",
        "ecg_peaks_method": "neurokit_default",
        "ecg_correct_artifacts": True,
        "rsp_peaks_method": RSP_CLEAN_METHOD,
        "ocular_blink_method": "nk.eog_findpeaks_default",
        "rsp_cycle_pairing_rule": "consecutive_troughs_with_exactly_one_peak_between.v1",
        "valid_zero_rules": "scr/blink no-event=0; insufficient beats/cycles=NaN; detection/decomp failure=NaN",
        "modality_failure_rules": "all-valid-segment detection failure -> modality failed (features NaN)",
        "task_specifications": task_specifications_snapshot(),
        "feature_definitions_manifest_version": FEATURE_SCHEMA_VERSION,
    }


def task_specifications_snapshot():
    """Immutable snapshot of task block/condition specs feeding block validation (goes into the hash).

    FIX 3: every task variant gets a UNIQUE key so the two color protocols never collide. Previously the
    dict keyed on task name, so (subj<=3 color 6x20) and (subj>=4 color 8x16) both used key "color" and the
    later protocol silently overwrote the earlier one — a config-hash collision that hid changes to the
    early-color protocol. Each entry now independently preserves subject applicability, block count,
    trials/fixations per block, expected block-marker count, and condition order."""
    entries = [("nback_8x40", 2, "nback"), ("switch_8x40", 2, "switch"),
               ("rotation_8x12", 2, "rotation"), ("color_early_6x20", 2, "color"),
               ("color_later_8x16", 4, "color")]
    applicability = {"color_early_6x20": "subjects<=3", "color_later_8x16": "subjects>=4"}
    specs = {}
    for key, sn, t in entries:
        s = get_task_spec(sn, t)
        specs[key] = {
            "task": t,
            "subject_applicability": applicability.get(key, "all_subjects"),
            "n_blocks": s["n_blocks"],
            "trials_per_block": s["trials_per_block"],
            "fix_per_block": s["fix_per_block"],
            "total_fix": s["total_fix"],
            "expected_block_markers": s["expected_block_markers"],
            "color_version": s["color_version"],
            "condition_order": s["order"],
        }
    return {
        "block_orders": {"default_8": DEFAULT_8_ORDER, "early_color_6": EARLY_COLOR_6_ORDER},
        "specs": specs,
        "sub001a_rules": SUB001A_RULES,
    }


def calculate_configuration_hash(cfg):
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    full = hashlib.sha256(blob).hexdigest()
    return full, full[:10]


def _modality_tag(expanded):
    """Deterministic tag from the EXPANDED set (so {'all'} and the explicit six, or {'physio'} and
    {ecg,eda,rsp}, collide to the same folder)."""
    es = set(expanded)
    if es == set(MODALITY_GROUPS["all"]):
        return "all"
    if es == set(MODALITY_GROUPS["physio"]):
        return "physio"
    if es == set(MODALITY_GROUPS["eog"]):
        return "eog"
    return "-".join(sorted(es))


def resolve_output_directory(expanded_modalities, short_hash):
    tag = _modality_tag(expanded_modalities)
    name = (f"{WINDOW_MODE.replace('_', '-')}_w{int(WINDOW_SIZE_SEC)}_step{int(WINDOW_STEP_SEC)}_"
            f"{tag}__cfg-{short_hash}")
    return FEATURES_PARENT / name


def script_hash():
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    except Exception:
        return "unknown"


# ============================================================================
# 2. ANNOTATION / SAMPLE HELPERS  (work on the FIF's preserved annotations)
# ============================================================================
def _ann_samples(raw, predicate):
    fs = float(raw.info["sfreq"])
    out = []
    for onset, desc in zip(raw.annotations.onset, raw.annotations.description):
        if predicate(str(desc).strip().lower()):
            out.append(int(round(onset * fs)))
    return np.asarray(sorted(out), dtype=int)


def fixation_samples(raw):  return _ann_samples(raw, lambda d: d == "fixation")
def stimulus_samples(raw):  return _ann_samples(raw, lambda d: d == "stimulus")
def block_samples(raw):     return _ann_samples(raw, lambda d: d == "block")
def keypress_samples(raw):  return _ann_samples(raw, lambda d: d == "keypress")
def task_event_samples(raw):
    return _ann_samples(raw, lambda d: d in ("fixation", "stimulus", "keypress"))


def parse_stem(fif_path):
    name = Path(fif_path).name
    suf = "_desc-clean_multimodal.fif"
    stem = name[:-len(suf)] if name.endswith(suf) else Path(fif_path).stem
    subj = next((p for p in Path(fif_path).parts if p.startswith("sub-")), None)
    sess = next((p for p in Path(fif_path).parts if p.startswith("ses-")), None)
    task = None
    if "_task-" in stem:
        task = stem.split("_task-")[1].split("_")[0]
    task = TASK_ALIASES.get(task, task)
    return subj, sess, task, stem


def subject_number(subj):
    return int(str(subj).replace("sub-", ""))


# ============================================================================
# 3. TASK SPEC  (from preprocessing _get_task_spec + extractor get_task_design)
# ============================================================================
def get_task_spec(subject_num, task):
    if task == "nback":
        return dict(n_blocks=8, fix_per_block=40, total_fix=342, expected_block_markers=16,
                    trials_per_block=40, order=DEFAULT_8_ORDER, color_version=None)
    if task == "switch":
        return dict(n_blocks=8, fix_per_block=40, total_fix=344, expected_block_markers=16,
                    trials_per_block=40, order=DEFAULT_8_ORDER, color_version=None)
    if task == "rotation":
        return dict(n_blocks=8, fix_per_block=12, total_fix=97, expected_block_markers=16,
                    trials_per_block=12, order=DEFAULT_8_ORDER, color_version=None)
    if task == "color":
        if subject_num <= 3:
            return dict(n_blocks=6, fix_per_block=20, total_fix=128, expected_block_markers=12,
                        trials_per_block=20, order=EARLY_COLOR_6_ORDER, color_version="color_6x20")
        return dict(n_blocks=8, fix_per_block=16, total_fix=136, expected_block_markers=16,
                    trials_per_block=16, order=DEFAULT_8_ORDER, color_version="color_8x16")
    raise ValueError(f"Unknown task: {task}")


def _count_between(samples, lo, hi):
    s = np.asarray(samples, int)
    return int(np.sum((s >= lo) & (s <= hi)))


# ============================================================================
# 4. TASK-BLOCK IDENTIFICATION  (ordinary + sub-001 ses-a fixation reconstruction)
# ============================================================================
def identify_task_blocks(raw, subj, sess, task):
    """Return (blocks, method) where blocks = [(start,end,block_index,condition,y), ...], or raise
    BlockValidationError with an exact reason."""
    spec = get_task_spec(subject_number(subj), task)
    order = list(spec["order"])
    fix = fixation_samples(raw); stim = stimulus_samples(raw); blk = block_samples(raw)
    task_ev = task_event_samples(raw)

    if subj == "sub-001" and sess == "ses-a":
        rule = SUB001A_RULES[task]
        if len(fix) != rule["total_fix"]:
            raise BlockValidationError(f"sub-001a {task}: total fixations {len(fix)} != {rule['total_fix']}")
        real = fix[rule["training_fix"]:]
        if len(real) != rule["n_blocks"] * rule["fix_per_block"]:
            raise BlockValidationError(f"sub-001a {task}: real fixations {len(real)} != "
                                       f"{rule['n_blocks']*rule['fix_per_block']}")
        blocks = []
        idx = 0; prev_end = -1
        for b in range(rule["n_blocks"]):
            grp = real[idx: idx + rule["fix_per_block"]]
            start, last_fix = int(grp[0]), int(grp[-1])
            after = blk[blk > last_fix]
            if b < rule["n_blocks"] - 1:
                if after.size == 0:
                    raise BlockValidationError(f"sub-001a {task}: missing break marker after block {b+1}")
                cand = task_ev[task_ev < int(after[0])]
                end = int(cand[-1]) if cand.size else None
            else:
                end = int(task_ev[-1]) if task_ev.size else None
            if end is None or end <= start:
                raise BlockValidationError(f"sub-001a {task}: invalid interval (end<=start) for block {b+1}")
            if start <= prev_end:
                raise BlockValidationError(f"sub-001a {task}: block {b+1} overlaps previous")
            if _count_between(fix, start, end) != rule["fix_per_block"]:
                raise BlockValidationError(f"sub-001a {task}: per-block fixation mismatch block {b+1} "
                                           f"({_count_between(fix, start, end)} != {rule['fix_per_block']})")
            if _count_between(stim, start, end) != spec["trials_per_block"]:
                raise BlockValidationError(f"sub-001a {task}: per-block stimulus mismatch block {b+1} "
                                           f"({_count_between(stim, start, end)} != {spec['trials_per_block']})")
            cond = order[b]
            blocks.append((start, end, b + 1, cond, 0 if cond == EASY else 1))
            idx += rule["fix_per_block"]; prev_end = end
        if len(blocks) != rule["n_blocks"]:
            raise BlockValidationError(f"sub-001a {task}: reconstructed {len(blocks)} != {rule['n_blocks']} blocks")
        return blocks, "special_fixation"

    # ---- ordinary paired block markers ----
    if blk.size != spec["expected_block_markers"]:
        raise BlockValidationError(f"{task}: block markers {blk.size} != {spec['expected_block_markers']}")
    if blk.size % 2 != 0:
        raise BlockValidationError(f"{task}: odd block-marker count {blk.size}")
    blocks = []
    prev_end = -1
    for i in range(0, blk.size, 2):
        start, end = int(blk[i]), int(blk[i + 1])
        b = i // 2 + 1
        if end <= start:
            raise BlockValidationError(f"{task}: block {b} end<=start")
        if start <= prev_end:
            raise BlockValidationError(f"{task}: block {b} overlaps previous")
        if _count_between(fix, start, end) != spec["fix_per_block"]:
            raise BlockValidationError(f"{task}: block {b} fixation count "
                                       f"{_count_between(fix, start, end)} != {spec['fix_per_block']}")
        if _count_between(stim, start, end) != spec["trials_per_block"]:
            raise BlockValidationError(f"{task}: block {b} stimulus count "
                                       f"{_count_between(stim, start, end)} != {spec['trials_per_block']}")
        cond = order[b - 1]
        blocks.append((start, end, b, cond, 0 if cond == EASY else 1))
        prev_end = end
    return blocks, "block_to_block"


class BlockValidationError(Exception):
    pass


# ============================================================================
# 5. RESTING BASELINE INTERVAL  (reproduces get_baseline_window_samples on the FIF)
# ============================================================================
def identify_resting_baseline(raw):
    """Return (start_sample, end_sample, meta) or (None, None, meta) if no relaxation pair."""
    fs = float(raw.info["sfreq"])
    rel = _ann_samples(raw, lambda d: "relax" in d)
    meta = {"n_relax_triggers": int(rel.size), "relax_onsets_s": [round(s / fs, 2) for s in rel],
            "method": "none", "truncated_by_stimulus": False}
    if rel.size == 0:
        meta["reason"] = "no relaxation triggers"
        return None, None, meta
    win, tol = int(round(30 * fs)), int(round(5 * fs))
    start = end = None
    for i in range(rel.size - 1):
        if abs((rel[i + 1] - rel[i]) - win) <= tol:
            start, end, meta["method"] = int(rel[i]), int(rel[i + 1]), f"pair_25_35(idx{i},{i+1})"
            break
    if start is None:
        start, end, meta["method"] = int(rel[0]), int(rel[0] + win), "fallback_30s"
    stim = stimulus_samples(raw)
    inside = stim[(stim > start) & (stim < end)]
    if inside.size:
        end = int(inside[0]); meta["truncated_by_stimulus"] = True
    meta["relax_start_s"] = round(start / fs, 2); meta["relax_end_s"] = round(end / fs, 2)
    return start, end, meta


# ============================================================================
# 6. ACQUISITION SKIPS  (classify; benign trailing -> ignore, internal/uncertain -> fail loud)
# ============================================================================
def identify_acquisition_skips(raw):
    fs = float(raw.info["sfreq"]); nsec = raw.n_times / fs
    task_ev = task_event_samples(raw)
    last_task = float(task_ev[-1] / fs) if task_ev.size else 0.0
    gaps = []
    for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        d = str(desc)
        if "ACQ_SKIP" in d.upper() or ("acq" in d.lower() and "skip" in d.lower()):
            gs, ge = float(onset), float(onset + dur)
            ev_after = bool(task_ev.size and np.any(task_ev / fs > ge + 0.01))
            ann_after = any((float(o) > ge + 0.01) and ("ACQ_SKIP" not in str(x).upper())
                            for o, x in zip(raw.annotations.onset, raw.annotations.description))
            trailing = (ge >= nsec - 1.0) and (not ev_after) and (not ann_after)
            gaps.append({"desc": d, "start_s": round(gs, 3), "end_s": round(ge, 3), "dur_s": round(dur, 3),
                         "start_sample": int(round(gs * fs)), "end_sample": int(round(ge * fs)),
                         "events_after": ev_after, "annotations_after": ann_after,
                         "starts_after_last_task_s": round(gs - last_task, 2),
                         "classify": "benign_trailing" if trailing else ("internal" if ev_after else "uncertain")})
    return gaps


def split_valid_continuous_segments(n_times, gaps):
    """Continuous valid [start,end) signal segments. EVERY acquisition gap (including a benign trailing
    pad) is EXCLUDED from the signal segments so detection/decomposition never touch zero-filled padding.
    Internal/uncertain gaps are already fatal upstream, so in practice only a trailing pad is cut here."""
    cuts = sorted((g["start_sample"], g["end_sample"]) for g in gaps)
    segs, pos = [], 0
    for cs, ce in cuts:
        if cs > pos:
            segs.append((pos, cs))
        pos = max(pos, ce)
    if pos < n_times:
        segs.append((pos, n_times))
    return segs or [(0, n_times)]


# ============================================================================
# 7. WINDOW CONSTRUCTION
# ============================================================================
def _n_win(span, size, step):
    return int(np.floor((span - size) / step)) + 1 if span >= size else 0


def build_task_windows(raw, blocks):
    fs = float(raw.info["sfreq"])
    size = int(round(WINDOW_SIZE_SEC * fs)); step = int(round(WINDOW_STEP_SEC * fs))
    rows = []
    if WINDOW_MODE == "block_tiling":
        for (bs, be, b, cond, y) in blocks:
            span = be - bs
            n = _n_win(span, size, step)
            last_covered = (bs + (n - 1) * step + size) if n else bs
            rem_sec = round((be - last_covered) / fs, 3)          # per-block omitted remainder (< window)
            for w in range(n):
                s = bs + w * step; e = s + size
                rows.append(dict(row_type="task_window", window_origin="task_block_tiling",
                                 block=b, condition=cond, y=y, window_index_in_block=w + 1,
                                 baseline_window_index=np.nan, stimulus_index_in_block=np.nan,
                                 stimulus_sample_original=np.nan, trial_id="",
                                 block_start_sample_original=bs, block_end_sample_original=be,
                                 window_start_sample_original=s, window_end_sample_original=e,
                                 omitted_remainder_sec=rem_sec))
    else:  # stimulus_locked
        stim = stimulus_samples(raw)
        for (bs, be, b, cond, y) in blocks:
            in_blk = stim[(stim >= bs) & (stim <= be)]
            for t, s0 in enumerate(in_blk, start=1):
                s = int(s0); e = s + size
                if e > be:
                    continue  # never truncate; drop windows that would leave the block
                rows.append(dict(row_type="task_window", window_origin="task_stimulus_locked",
                                 block=b, condition=cond, y=y, window_index_in_block=np.nan,
                                 baseline_window_index=np.nan, stimulus_index_in_block=t,
                                 stimulus_sample_original=s, trial_id=f"{b:02d}-{t:03d}",
                                 block_start_sample_original=bs, block_end_sample_original=be,
                                 window_start_sample_original=s, window_end_sample_original=e,
                                 omitted_remainder_sec=np.nan))
    return rows


def build_baseline_windows(raw, bstart, bend):
    fs = float(raw.info["sfreq"])
    size = int(round(BASELINE_WINDOW_SIZE_SEC * fs)); step = int(round(BASELINE_WINDOW_STEP_SEC * fs))
    trim0 = int(round(BASELINE_TRIM_START_SEC * fs)); trim1 = int(round(BASELINE_TRIM_END_SEC * fs))
    s0 = bstart + trim0; s1 = bend - trim1
    span = s1 - s0
    n = _n_win(span, size, step)
    rows = []
    for w in range(n):
        s = s0 + w * step; e = s + size
        rows.append(dict(row_type="baseline_window", window_origin="resting_baseline_tiling",
                         block=np.nan, condition="", y=np.nan, window_index_in_block=np.nan,
                         baseline_window_index=w + 1, stimulus_index_in_block=np.nan,
                         stimulus_sample_original=np.nan, trial_id="",
                         block_start_sample_original=np.nan, block_end_sample_original=np.nan,
                         window_start_sample_original=s, window_end_sample_original=e,
                         omitted_remainder_sec=np.nan))
    return rows, n, round(span / fs, 2)


def find_window_skip_overlaps(rows, gaps):
    """FIX 5: return [(row, gap), ...] for every window that overlaps ANY acquisition skip, INCLUDING a
    benign trailing pad. Overlap of window [s,e) with gap [gs,ge) means NOT (e <= gs or s >= ge). Used to
    HARD-FAIL a recording whose task/baseline windows touch any gap. The signal segments already exclude the
    pad, so an overlapping window would otherwise be silently clipped/shortened (e.g. EEG e=min(e,n)); this
    catches that instead of dropping it. For the real recordings the expected overlap count is zero."""
    hits = []
    for r in rows:
        s = r["window_start_sample_original"]; e = r["window_end_sample_original"]
        for g in gaps:
            gs, ge = g["start_sample"], g["end_sample"]
            if not (e <= gs or s >= ge):
                hits.append((r, g))
    return hits


# ============================================================================
# 8. FEATURE MATH (per-window, per valid continuous segment)
# ============================================================================
def _welch_bandpowers(seg, fs300):
    """Return dict band->power (integrated, V^2) for one channel segment via MNE Welch (unified estimator)."""
    x = np.asarray(seg, float)
    n_per_seg = int(round(WELCH["n_per_seg_sec"] * fs300))
    n_per_seg = int(min(n_per_seg, x.size))
    if n_per_seg < 4:
        return None
    n_overlap = int(min(int(WELCH["overlap_frac"] * n_per_seg), max(0, n_per_seg - 1)))
    n_fft = int(max(int(round(WELCH["n_fft_sec"] * fs300)), n_per_seg))
    psds, freqs = psd_array_welch(x[np.newaxis, :], sfreq=float(fs300), fmin=0.0, fmax=np.inf,
                                  n_fft=n_fft, n_overlap=n_overlap, n_per_seg=n_per_seg,
                                  window=WELCH["window"], average=WELCH["average"], verbose="ERROR")
    pxx = psds[0]
    out = {}
    for name, (lo, hi) in EEG_BANDS.items():
        if name == "beta":                        # FULL beta 13 <= f <= 30 (inclusive upper edge)
            m = (freqs >= lo) & (freqs <= hi)
        else:                                     # theta/alpha/low_beta half-open [lo, hi) (no double count)
            m = (freqs >= lo) & (freqs < hi)
        out[name] = float(np.trapezoid(pxx[m], freqs[m])) if m.any() else np.nan
    return out


def _safe_mean(vals):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else np.nan


def extract_eeg_features(raw, win_rows):
    """Per-window per-channel + regional EEG powers (raw, linear V^2). EEG copy resampled to 300 Hz; window
    coords stay in 1200 Hz and are mapped exactly. Returns {window_id_index: {feature: value}} raw only."""
    fs = float(raw.info["sfreq"])
    eeg = raw.copy().pick("eeg")
    present = [c for c in EEG_CHANNELS_62 if c in eeg.ch_names]
    eeg = eeg.pick(present)
    if abs(fs - EEG_DOWNSAMPLE_HZ) > 1e-6:
        eeg = eeg.resample(EEG_DOWNSAMPLE_HZ, npad="auto", verbose="ERROR")
    fs300 = float(eeg.info["sfreq"])
    data = eeg.get_data()                                     # (n_ch, n_times300)
    name2row = {c: i for i, c in enumerate(eeg.ch_names)}
    out = {}
    for wi, r in enumerate(win_rows):
        s1200, e1200 = r["window_start_sample_original"], r["window_end_sample_original"]
        s = int(round(s1200 / fs * fs300)); e = int(round(e1200 / fs * fs300))
        e = min(e, data.shape[1]); s = max(0, s)
        feats = {}
        band_by_ch = {}
        for ch in present:
            bp = _welch_bandpowers(data[name2row[ch], s:e], fs300)
            band_by_ch[ch] = bp
            if bp is not None:
                feats[f"eeg_theta_{ch}_raw_power"] = bp["theta"]
                feats[f"eeg_alpha_{ch}_raw_power"] = bp["alpha"]
                feats[f"eeg_beta_{ch}_raw_power"] = bp["beta"]
            else:
                feats[f"eeg_theta_{ch}_raw_power"] = np.nan
                feats[f"eeg_alpha_{ch}_raw_power"] = np.nan
                feats[f"eeg_beta_{ch}_raw_power"] = np.nan

        def reg(band, chans):
            return _safe_mean([band_by_ch[c][band] for c in chans
                               if c in band_by_ch and band_by_ch[c] is not None])
        ft = reg("theta", REGION_FRONTAL_THETA); pa = reg("alpha", REGION_POSTERIOR_ALPHA)
        lb = reg("low_beta", REGION_LOW_BETA)
        eb = reg("low_beta", REGION_ENGAGEMENT); ea = reg("alpha", REGION_ENGAGEMENT); et = reg("theta", REGION_ENGAGEMENT)
        feats["eeg_frontal_theta_raw_power"] = ft
        feats["eeg_posterior_alpha_raw_power"] = pa
        feats["eeg_low_beta_raw_power"] = lb
        feats["eeg_theta_alpha_ratio_raw"] = (ft / pa if np.isfinite(ft) and np.isfinite(pa) and pa > 0 else np.nan)
        denom = ea + et
        feats["eeg_engagement_index_raw"] = (eb / denom if np.isfinite(eb) and np.isfinite(ea)
                                             and np.isfinite(et) and denom > 0 else np.nan)
        out[wi] = feats
    return out


class DetectionError(Exception):
    """A scientific detection/decomposition failure -> the modality is marked failed (features NaN),
    never converted into fabricated zeros/empty events."""


def _detect_ecg(raw, segments):
    """R-peaks (original coords) per valid segment on ECG_clean (no re-clean). Raises DetectionError if the
    detection function fails on every valid segment (never swallows the exception into empty peaks)."""
    fs = float(raw.info["sfreq"])
    sig = np.asarray(raw.get_data(picks=["ECG_clean"]).squeeze(), float)
    peaks, attempted, ok, errors = [], 0, 0, []
    for (a, b) in segments:
        x = sig[a:b]
        if x.size < int(2 * fs):
            continue
        attempted += 1
        try:
            _, info = nk.ecg_peaks(x, sampling_rate=fs, correct_artifacts=True)
            p = np.asarray(info.get("ECG_R_Peaks", []), int)
            peaks.extend((p[(p >= 0) & (p < (b - a))] + a).tolist())
            ok += 1
        except Exception as e:
            errors.append(f"seg[{a}:{b}]: {e}")
    if attempted == 0:
        raise DetectionError("ECG: no processable valid segment")
    if ok == 0:
        raise DetectionError(f"ECG R-peak detection failed on all {attempted} segment(s): {errors}")
    return np.asarray(sorted(set(peaks)), int)


def extract_ecg_features(raw, win_rows, segments):
    fs = float(raw.info["sfreq"])
    peaks = _detect_ecg(raw, segments)
    out = {}
    for wi, r in enumerate(win_rows):
        s, e = r["window_start_sample_original"], r["window_end_sample_original"]
        w = peaks[(peaks >= s) & (peaks < e)]
        f = {k: np.nan for k in ("ecg_mean_hr_raw_bpm", "ecg_mean_rr_raw_sec", "ecg_rr_sd_raw_sec",
                                 "ecg_hr_sd_raw_bpm", "ecg_rmssd_raw_ms", "ecg_pnn50_raw_percent")}
        f["ecg_rpeak_count"] = int(w.size)
        rr = np.diff(w) / fs; rr = rr[(rr > 0) & np.isfinite(rr)]
        f["ecg_rr_interval_count"] = int(rr.size)
        if w.size >= MIN_RPEAKS_HR and rr.size >= 1:
            hr = 60.0 / rr
            f["ecg_mean_hr_raw_bpm"] = float(np.mean(hr)); f["ecg_mean_rr_raw_sec"] = float(np.mean(rr))
            if rr.size >= MIN_RR_SD:
                f["ecg_rr_sd_raw_sec"] = float(np.std(rr)); f["ecg_hr_sd_raw_bpm"] = float(np.std(hr))
            if rr.size >= MIN_RR_HRV:                       # >=3 RR -> >=2 successive differences
                dd = np.diff(rr * 1000.0)
                f["ecg_rmssd_raw_ms"] = float(np.sqrt(np.mean(dd ** 2)))
                f["ecg_pnn50_raw_percent"] = float(100.0 * np.mean(np.abs(dd) > 50.0))
        out[wi] = f
    return out


def _decompose_eda(raw, segments):
    """Tonic/phasic + SCR events (original coords) per valid segment on EDA_clean (no re-clean). Raises
    DetectionError if decomposition/SCR-detection fails on every valid segment (so a failure NEVER becomes
    a fabricated 'no response' zero)."""
    fs = float(raw.info["sfreq"])
    clean = np.asarray(raw.get_data(picks=["EDA_clean"]).squeeze(), float)
    tonic = np.full(clean.size, np.nan); phasic = np.full(clean.size, np.nan)
    scr_peaks, scr_amp, attempted, ok, errors = [], [], 0, 0, []
    for (a, b) in segments:
        x = clean[a:b]
        if x.size < int(2 * fs):
            continue
        attempted += 1
        try:
            ph = nk.eda_phasic(x, sampling_rate=fs)
            tonic[a:b] = ph["EDA_Tonic"].to_numpy()
            phasic[a:b] = ph["EDA_Phasic"].to_numpy()
            _, info = nk.eda_peaks(ph["EDA_Phasic"].to_numpy(), sampling_rate=fs, amplitude_min=EDA_AMPLITUDE_MIN)
            p = np.asarray(info.get("SCR_Peaks", []), int); amp = np.asarray(info.get("SCR_Amplitude", []), float)
            for pp, aa in zip(p, amp):
                if 0 <= pp < (b - a):
                    scr_peaks.append(pp + a); scr_amp.append(aa)
            ok += 1
        except Exception as e:
            errors.append(f"seg[{a}:{b}]: {e}")
    if attempted == 0:
        raise DetectionError("EDA: no processable valid segment")
    if ok == 0:
        raise DetectionError(f"EDA decomposition/SCR detection failed on all {attempted} segment(s): {errors}")
    order = np.argsort(scr_peaks) if scr_peaks else []
    return tonic, phasic, (np.asarray(scr_peaks, int)[order] if len(order) else np.array([], int)), \
        (np.asarray(scr_amp, float)[order] if len(order) else np.array([], float))


def extract_eda_features(raw, win_rows, segments):
    fs = float(raw.info["sfreq"])
    tonic, phasic, scr_p, scr_a = _decompose_eda(raw, segments)
    out = {}
    for wi, r in enumerate(win_rows):
        s, e = r["window_start_sample_original"], r["window_end_sample_original"]
        tn = tonic[s:e]; ph = phasic[s:e]
        f = {}
        f["eda_tonic_mean_raw_S"] = float(np.nanmean(tn)) if np.isfinite(tn).any() else np.nan
        f["eda_tonic_sd_raw_S"] = float(np.nanstd(tn)) if np.isfinite(tn).any() else np.nan
        finite_tn = np.isfinite(tn)
        if finite_tn.sum() >= 2:
            t = np.arange(tn.size)[finite_tn] / fs
            f["eda_tonic_slope_raw_S_per_sec"] = float(np.polyfit(t, tn[finite_tn], 1)[0])
        else:
            f["eda_tonic_slope_raw_S_per_sec"] = np.nan
        m = (scr_p >= s) & (scr_p < e); amps = scr_a[m] if scr_a.size == scr_p.size else np.array([])
        cnt = int(m.sum())
        # decomposition succeeded (else _decompose_eda would have raised) -> 0 SCR is a valid physiological zero
        f["eda_scr_count_raw"] = cnt
        f["eda_scr_mean_amplitude_raw_S"] = float(np.mean(amps)) if cnt > 0 and amps.size else 0.0
        f["eda_scr_summed_amplitude_raw_S"] = float(np.sum(amps)) if cnt > 0 and amps.size else 0.0
        if ph.size and np.isfinite(ph).all():        # AUC from a finite phasic signal; NaN if not finite
            f["eda_positive_phasic_auc_raw_S_sec"] = float(np.trapezoid(np.clip(ph, 0, None), dx=1.0 / fs))
        else:
            f["eda_positive_phasic_auc_raw_S_sec"] = np.nan
        out[wi] = f
    return out


def _detect_rsp(raw, segments):
    """peaks/troughs (original coords) per valid segment on RSP_clean (no re-clean). Raises DetectionError
    if detection fails on every valid segment (never swallowed into empty arrays)."""
    fs = float(raw.info["sfreq"])
    sig = np.asarray(raw.get_data(picks=["RSP_clean"]).squeeze(), float)
    peaks, troughs, attempted, ok, errors = [], [], 0, 0, []
    for (a, b) in segments:
        x = sig[a:b]
        if x.size < int(3 * fs):
            continue
        attempted += 1
        try:
            _, info = nk.rsp_peaks(x, sampling_rate=fs, method=RSP_CLEAN_METHOD)
            p = np.asarray(info.get("RSP_Peaks", []), int); t = np.asarray(info.get("RSP_Troughs", []), int)
            peaks.extend((p[(p >= 0) & (p < (b - a))] + a).tolist())
            troughs.extend((t[(t >= 0) & (t < (b - a))] + a).tolist())
            ok += 1
        except Exception as e:
            errors.append(f"seg[{a}:{b}]: {e}")
    if attempted == 0:
        raise DetectionError("RSP: no processable valid segment")
    if ok == 0:
        raise DetectionError(f"RSP peak/trough detection failed on all {attempted} segment(s): {errors}")
    return sig, np.asarray(sorted(peaks), int), np.asarray(sorted(troughs), int)


def extract_rsp_features(raw, win_rows, segments):
    """Window-local respiration from COMPLETE cycles only: a cycle is a consecutive trough pair
    (t_i, t_i+1) both inside the window with EXACTLY ONE peak between them. Rate and amplitude use the SAME
    eligible cycles; rsp_cycle_count = #eligible cycles; no eligible cycle -> features NaN."""
    fs = float(raw.info["sfreq"])
    sig, peaks, troughs = _detect_rsp(raw, segments)
    out = {}
    for wi, r in enumerate(win_rows):
        s, e = r["window_start_sample_original"], r["window_end_sample_original"]
        tw = troughs[(troughs >= s) & (troughs < e)]
        rates, amps = [], []
        for i in range(tw.size - 1):
            t0, t1 = int(tw[i]), int(tw[i + 1])
            between = peaks[(peaks > t0) & (peaks < t1)]
            if between.size != 1:                       # 0 or >1 peaks -> not a complete cycle; excluded
                continue
            pk = int(between[0])
            interval = (t1 - t0) / fs
            if interval <= 0:
                continue
            rates.append(60.0 / interval)
            amps.append(float(sig[pk] - sig[t0]))       # standard amplitude: peak - preceding trough
        rates = np.asarray(rates, float); amps = np.asarray(amps, float)
        f = {k: np.nan for k in ("rsp_mean_rate_raw_bpm", "rsp_rate_sd_raw_bpm",
                                 "rsp_mean_amplitude_raw", "rsp_amplitude_sd_raw")}
        f["rsp_cycle_count"] = int(rates.size)          # eligible complete cycles (rate & amplitude share them)
        if rates.size >= MIN_CYCLES_RATE:
            f["rsp_mean_rate_raw_bpm"] = float(np.mean(rates))
            f["rsp_mean_amplitude_raw"] = float(np.mean(amps))
        if rates.size >= MIN_CYCLES_SD:
            f["rsp_rate_sd_raw_bpm"] = float(np.std(rates))
            f["rsp_amplitude_sd_raw"] = float(np.std(amps))
        out[wi] = f
    return out


def extract_ocular_features(raw, win_rows, segments, which):
    """which in {'eog_vertical','eog_horizontal'}. Vertical -> blink count; horizontal -> sd/range."""
    fs = float(raw.info["sfreq"])
    out = {wi: {} for wi in range(len(win_rows))}
    if which == "eog_vertical":
        sig = np.asarray(raw.get_data(picks=["EOG_vertical"]).squeeze(), float)
        blinks, attempted, ok, errors = [], 0, 0, []
        for (a, b) in segments:
            x = sig[a:b]
            if x.size < int(2 * fs):
                continue
            attempted += 1
            try:
                bp = np.asarray(nk.eog_findpeaks(x, sampling_rate=fs), int)
                blinks.extend((bp[(bp >= 0) & (bp < (b - a))] + a).tolist())
                ok += 1
            except Exception as e:
                errors.append(f"seg[{a}:{b}]: {e}")
        if attempted == 0:
            raise DetectionError("EOG_vertical: no processable valid segment")
        if ok == 0:
            raise DetectionError(f"blink detection failed on all {attempted} segment(s): {errors}")
        blinks = np.asarray(sorted(blinks), int)
        for wi, r in enumerate(win_rows):
            s, e = r["window_start_sample_original"], r["window_end_sample_original"]
            out[wi]["ica_ocular_blink_count_raw"] = int(((blinks >= s) & (blinks < e)).sum())
    else:  # eog_horizontal
        sig = np.asarray(raw.get_data(picks=["EOG_horizontal"]).squeeze(), float)
        for wi, r in enumerate(win_rows):
            s, e = r["window_start_sample_original"], r["window_end_sample_original"]
            seg = sig[s:e]
            out[wi]["ica_horizontal_component_sd_raw"] = float(np.nanstd(seg)) if seg.size else np.nan
            out[wi]["ica_horizontal_component_range_raw"] = (float(np.nanmax(seg) - np.nanmin(seg))
                                                             if seg.size else np.nan)
    return out


# ============================================================================
# 9. FEATURE SCHEMA (deterministic ordered column lists) + baseline correction
# ============================================================================
def _eeg_feature_columns():
    raw_cols, bc_cols, corr = [], [], {}
    for ch in EEG_CHANNELS_62:
        for band in ("theta", "alpha", "beta"):
            r = f"eeg_{band}_{ch}_raw_power"; b = f"eeg_{band}_{ch}_bc_db"
            raw_cols.append(r); bc_cols.append(b); corr[r] = (b, "db")
    for r, b in [("eeg_frontal_theta_raw_power", "eeg_frontal_theta_bc_db"),
                 ("eeg_posterior_alpha_raw_power", "eeg_posterior_alpha_bc_db"),
                 ("eeg_low_beta_raw_power", "eeg_low_beta_bc_db")]:
        raw_cols.append(r); bc_cols.append(b); corr[r] = (b, "db")
    for r, b in [("eeg_theta_alpha_ratio_raw", "eeg_theta_alpha_ratio_bc_diff"),
                 ("eeg_engagement_index_raw", "eeg_engagement_index_bc_diff")]:
        raw_cols.append(r); bc_cols.append(b); corr[r] = (b, "diff")
    return raw_cols, bc_cols, corr


ECG_RAW_BC = [("ecg_mean_hr_raw_bpm", "ecg_mean_hr_bc_bpm"), ("ecg_mean_rr_raw_sec", "ecg_mean_rr_bc_sec"),
              ("ecg_rr_sd_raw_sec", "ecg_rr_sd_bc_sec"), ("ecg_hr_sd_raw_bpm", "ecg_hr_sd_bc_bpm"),
              ("ecg_rmssd_raw_ms", "ecg_rmssd_bc_ms"), ("ecg_pnn50_raw_percent", "ecg_pnn50_bc_percentage_points")]
ECG_QC = ["ecg_rpeak_count", "ecg_rr_interval_count"]
EDA_RAW_BC = [("eda_tonic_mean_raw_S", "eda_tonic_mean_bc_S"), ("eda_tonic_sd_raw_S", "eda_tonic_sd_bc_S"),
              ("eda_tonic_slope_raw_S_per_sec", "eda_tonic_slope_bc_S_per_sec"),
              ("eda_scr_count_raw", "eda_scr_count_bc"),
              ("eda_scr_mean_amplitude_raw_S", "eda_scr_mean_amplitude_bc_S"),
              ("eda_scr_summed_amplitude_raw_S", "eda_scr_summed_amplitude_bc_S"),
              ("eda_positive_phasic_auc_raw_S_sec", "eda_positive_phasic_auc_bc_S_sec")]
RSP_RAW_BC = [("rsp_mean_rate_raw_bpm", "rsp_mean_rate_bc_bpm"), ("rsp_mean_amplitude_raw", "rsp_mean_amplitude_bc"),
              ("rsp_rate_sd_raw_bpm", "rsp_rate_sd_bc_bpm"), ("rsp_amplitude_sd_raw", "rsp_amplitude_sd_bc")]
RSP_QC = ["rsp_cycle_count"]
OCV_RAW_BC = [("ica_ocular_blink_count_raw", "ica_ocular_blink_count_bc")]
OCH_RAW_BC = [("ica_horizontal_component_sd_raw", "ica_horizontal_component_sd_bc"),
              ("ica_horizontal_component_range_raw", "ica_horizontal_component_range_bc")]

MODALITY_OF_COLUMN = {}   # feature col -> modality token


def build_schema():
    eeg_raw, eeg_bc, eeg_corr = _eeg_feature_columns()
    feat_cols, corr_map = [], dict(eeg_corr)
    for c in eeg_raw:
        MODALITY_OF_COLUMN[c] = "eeg"
    for c in eeg_bc:
        MODALITY_OF_COLUMN[c] = "eeg"
    feat_cols += eeg_raw + eeg_bc
    for group, mod in [(ECG_RAW_BC, "ecg"), (EDA_RAW_BC, "eda"), (RSP_RAW_BC, "rsp"),
                       (OCV_RAW_BC, "eog_vertical"), (OCH_RAW_BC, "eog_horizontal")]:
        for r, b in group:
            feat_cols += [r, b]; corr_map[r] = (b, "diff"); MODALITY_OF_COLUMN[r] = mod; MODALITY_OF_COLUMN[b] = mod
    for c in ECG_QC:
        feat_cols.append(c); MODALITY_OF_COLUMN[c] = "ecg"
    for c in RSP_QC:
        feat_cols.append(c); MODALITY_OF_COLUMN[c] = "rsp"
    return feat_cols, corr_map


FEATURE_COLUMNS, CORRECTION_MAP = build_schema()   # ordered feature columns + raw->(bc,kind)

WINDOW_META_COLS = ["row_type", "is_task_window", "window_id", "window_origin", "block", "condition", "y",
                    "window_index_in_block", "baseline_window_index", "stimulus_index_in_block",
                    "stimulus_sample_original", "trial_id", "block_start_sample_original",
                    "block_end_sample_original", "window_start_sample_original", "window_end_sample_original",
                    "window_start_sec", "window_end_sec", "window_duration_sec", "omitted_remainder_sec"]
MODALITY_STATUS_COLS = []
for _m in ("eeg", "ecg", "eda", "rsp", "eog_vertical", "eog_horizontal"):
    MODALITY_STATUS_COLS += [f"{_m}_requested", f"{_m}_input_available", f"{_m}_extraction_status",
                             f"{_m}_extraction_reason"]
RECORDING_META_COLS = [
    "extraction_version", "feature_schema_version", "configuration_hash", "configuration_short_hash",
    "preprocessing_version", "preprocessing_root", "preprocessing_summary_path", "input_fif_path",
    "source_run", "subject", "session", "task", "run_stem", "original_sfreq", "original_n_times",
    "original_first_samp", "window_mode", "configured_window_size_sec", "configured_window_step_sec",
    "baseline_window_size_sec", "baseline_window_step_sec", "baseline_trim_start_sec", "baseline_trim_end_sec",
    "selected_modalities_requested", "selected_modalities_expanded", "baseline_available", "baseline_status",
    "baseline_failure_reason", "baseline_corrected_analysis_eligible",
    "expected_task_window_count", "expected_baseline_window_count", "expected_block_count",
    "script_hash", "python_version",
    "mne_version", "neurokit_version", "numpy_version", "pandas_version"]
FULL_SCHEMA = RECORDING_META_COLS + MODALITY_STATUS_COLS + WINDOW_META_COLS + FEATURE_COLUMNS


# ============================================================================
# 10. INPUT + PREPROCESSING-SUMMARY VALIDATION
# ============================================================================
class RecordingFailure(Exception):
    def __init__(self, status, reason):
        super().__init__(reason); self.status = status; self.reason = reason


def validate_input_fif(raw):
    if abs(float(raw.info["sfreq"]) - 1200.0) > 1e-6:
        raise RecordingFailure("failed_input", f"sfreq {raw.info['sfreq']} != 1200 Hz")
    if int(raw.first_samp) != 0:
        raise RecordingFailure("failed_input", f"first_samp {raw.first_samp} != 0 (annotation math assumes 0)")
    present_forbidden = [c for c in FORBIDDEN_CHANNELS if c in raw.ch_names]
    if present_forbidden:
        raise RecordingFailure("failed_input", f"forbidden channels present: {present_forbidden}")
    # EEG input contract: EXACTLY the canonical 62 EEG channels, each of type 'eeg', none duplicated.
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    missing = [c for c in EEG_CHANNELS_62 if c not in raw.ch_names]
    if missing:
        raise RecordingFailure("failed_input", f"missing required EEG channel(s): {missing}")
    dups = [c for c in EEG_CHANNELS_62 if raw.ch_names.count(c) > 1]
    if dups:
        raise RecordingFailure("failed_input", f"duplicated EEG channel(s): {dups}")
    wrong = [c for c in EEG_CHANNELS_62 if types.get(c) != "eeg"]
    if wrong:
        raise RecordingFailure("failed_input", f"non-EEG type on required EEG channel(s): {wrong}")
    # FIX 4: EXACTLY the canonical 62 eeg-typed channels — no extra eeg-typed channel is allowed (both the
    # set AND the count must match). The optional cleaned ECG/EDA/RSP/EOG channels are permitted because
    # they are NOT typed 'eeg'. Computed from the parallel name/type lists so a duplicate is also caught.
    eeg_names = [name for name, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eeg"]
    if set(eeg_names) != set(EEG_CHANNELS_62) or len(eeg_names) != 62:
        extra = sorted(set(eeg_names) - set(EEG_CHANNELS_62))
        raise RecordingFailure("failed_input",
                               f"EEG channels must be EXACTLY the canonical 62 "
                               f"(eeg-typed count={len(eeg_names)}, unexpected eeg-typed={extra})")


def load_preprocessing_summary(stem):
    if not PREPROC_SUMMARY_PATH.is_file():
        return None, "preprocessing summary CSV not found; provenance could not be recovered"
    try:
        df = pd.read_csv(PREPROC_SUMMARY_PATH)
    except Exception as exc:
        return None, f"could not read summary: {exc}"
    rows = df[df.get("stem", pd.Series(dtype=str)).astype(str) == stem]
    if len(rows) == 0:
        return None, "no summary row for this stem; provenance could not be recovered"
    if len(rows) > 1:
        raise RecordingFailure("failed_preprocessing_summary_mismatch",
                               f"{len(rows)} summary rows for stem {stem} (expected <=1)")
    return rows.iloc[0].to_dict(), ""


def modality_input_available(raw, mod):
    if mod == "eeg":
        return len(mne.pick_types(raw.info, eeg=True, exclude=[])) > 0
    return {"ecg": "ECG_clean", "eda": "EDA_clean", "rsp": "RSP_clean",
            "eog_vertical": "EOG_vertical", "eog_horizontal": "EOG_horizontal"}[mod] in raw.ch_names


def _parse_avail(v):
    """Robust availability parse. Returns True/False, or None if missing (skip check). Raises on an
    unrecognized value. NEVER uses bool() on a string (bool('False') would be True)."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, (int, np.integer, float, np.floating)):
        return bool(int(v))
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
        if s in ("", "nan", "none"):
            return None
    raise RecordingFailure("failed_preprocessing_summary_mismatch", f"unrecognized availability value: {v!r}")


def check_summary_channel_agreement(raw, summary):
    """A FIF/summary contradiction is fatal. The availability boolean must match channel presence."""
    if summary is None:
        return
    pairs = [("ecg_available", "ECG_clean"), ("eda_available", "EDA_clean"), ("rsp_available", "RSP_clean"),
             ("eog_vertical_available", "EOG_vertical"), ("eog_horizontal_available", "EOG_horizontal")]
    for boolcol, ch in pairs:
        if boolcol not in summary:
            continue
        avail = _parse_avail(summary[boolcol])
        if avail is None:
            continue                                    # missing/unknown -> skip this field's agreement check
        present = ch in raw.ch_names
        if avail != present:
            raise RecordingFailure("failed_preprocessing_summary_mismatch",
                                   f"summary {boolcol}={avail} but FIF channel {ch} present={present}")


def summary_provenance(summary, prov_note):
    """Preserved preprocessing provenance for the audit (empty dict + note when the row is absent)."""
    if summary is None:
        return {"provenance_note": prov_note or "preprocessing provenance could not be recovered"}
    keep = ["status", "source_run", "output_fif_path", "retained_ecg", "retained_gsr", "gsr_gain",
            "bad_eeg", "ica_converged", "ica_n_components", "ica_exclusions", "veog_ic", "heog_ic",
            "ecg_available", "ecg_unavailable_reason", "eda_available", "eda_unavailable_reason",
            "rsp_available", "rsp_unavailable_reason", "eog_vertical_available", "eog_vertical_unavailable_reason",
            "eog_horizontal_available", "eog_horizontal_unavailable_reason", "warnings"]
    prov = {f"preproc_{k}": summary.get(k) for k in keep if k in summary}
    prov["provenance_note"] = prov_note or "ok"
    return prov


def modality_unavailable_reason(summary, mod):
    key = {"ecg": "ecg_unavailable_reason", "eda": "eda_unavailable_reason", "rsp": "rsp_unavailable_reason",
           "eog_vertical": "eog_vertical_unavailable_reason",
           "eog_horizontal": "eog_horizontal_unavailable_reason"}.get(mod)
    if summary is None or key is None or key not in summary:
        return "preprocessing provenance could not be recovered"
    v = summary[key]
    return "" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v)


# ============================================================================
# 11. BASELINE REFERENCES + CORRECTION
# ============================================================================
def calculate_baseline_references(rows, baseline_available):
    refs = {}
    base_rows = [r for r in rows if r["row_type"] == "baseline_window"] if baseline_available else []
    for raw_col, (_bc, _kind) in CORRECTION_MAP.items():
        vals = [r[raw_col] for r in base_rows if np.isfinite(r.get(raw_col, np.nan))]
        refs[raw_col] = float(np.mean(vals)) if vals else np.nan
    return refs


def baseline_correct_features(rows, refs):
    for r in rows:
        is_task = (r["row_type"] == "task_window")
        for raw_col, (bc_col, kind) in CORRECTION_MAP.items():
            if not is_task:
                r[bc_col] = np.nan
                continue
            raw_v = r.get(raw_col, np.nan); ref = refs.get(raw_col, np.nan)
            if not (np.isfinite(raw_v) and np.isfinite(ref)):
                r[bc_col] = np.nan
            elif kind == "db":
                r[bc_col] = float(10.0 * np.log10(raw_v / ref)) if (raw_v > 0 and ref > 0) else np.nan
            else:
                r[bc_col] = float(raw_v - ref)


# ============================================================================
# 12. ASSEMBLY + VALIDATION
# ============================================================================
def _window_id(stem, r):
    s, e = r["window_start_sample_original"], r["window_end_sample_original"]
    if r["row_type"] == "baseline_summary":
        return f"{stem}__baseline__summary"
    if r["row_type"] == "baseline_window":
        return f"{stem}__baseline__window-{int(r['baseline_window_index']):03d}__s-{s}__e-{e}"
    if r["window_origin"] == "task_stimulus_locked":
        return f"{stem}__stim__block-{int(r['block']):02d}__trial-{int(r['stimulus_index_in_block']):03d}__s-{s}__e-{e}"
    return f"{stem}__task__block-{int(r['block']):02d}__window-{int(r['window_index_in_block']):03d}__s-{s}__e-{e}"


def assemble_recording_table(rows, meta, modstatus, refs):
    fs = meta["original_sfreq"]
    out = []
    for r in rows:
        row = dict(r)
        row["is_task_window"] = (r["row_type"] == "task_window")
        row["window_id"] = _window_id(meta["run_stem"], r)
        s, e = r["window_start_sample_original"], r["window_end_sample_original"]
        if r["row_type"] == "baseline_summary":
            row["window_start_sec"] = np.nan; row["window_end_sec"] = np.nan; row["window_duration_sec"] = np.nan
        else:
            row["window_start_sec"] = round(s / fs, 4); row["window_end_sec"] = round(e / fs, 4)
            row["window_duration_sec"] = round((e - s) / fs, 4)
        for c in RECORDING_META_COLS:
            row[c] = meta[c]
        for c in MODALITY_STATUS_COLS:
            row[c] = modstatus[c]
        for c in FEATURE_COLUMNS:
            row.setdefault(c, np.nan)
        out.append({c: row.get(c, np.nan) for c in FULL_SCHEMA})
    return pd.DataFrame(out, columns=FULL_SCHEMA)


def validate_recording_table(df, blocks, n_task_expected, n_base_expected, baseline_available, cfg_hash, folder):
    fs = df["original_sfreq"].iloc[0]
    wid = df["window_id"].tolist()
    if len(wid) != len(set(wid)):
        raise RecordingFailure("failed_output_validation", "duplicate window_id")
    if int((df["row_type"] == "baseline_summary").sum()) != 1:
        raise RecordingFailure("failed_output_validation", "not exactly one baseline_summary row")
    tw = df[df["row_type"] == "task_window"]
    if len(tw) != n_task_expected:
        raise RecordingFailure("failed_output_validation", f"task rows {len(tw)} != canonical {n_task_expected}")
    bw = df[df["row_type"] == "baseline_window"]
    if len(bw) != n_base_expected:
        raise RecordingFailure("failed_output_validation", f"baseline rows {len(bw)} != canonical {n_base_expected}")
    if not (df["is_task_window"] == (df["row_type"] == "task_window")).all():
        raise RecordingFailure("failed_output_validation", "is_task_window mismatch")
    # exact task-window duration (block_tiling) within 1-sample tolerance
    if WINDOW_MODE == "block_tiling" and len(tw):
        durs = (tw["window_end_sample_original"] - tw["window_start_sample_original"]).to_numpy()
        if np.any(np.abs(durs - round(WINDOW_SIZE_SEC * fs)) > 1):
            raise RecordingFailure("failed_output_validation", "a task window is not the configured duration")
    # no task window crosses a block
    blk_span = {b: (bs, be) for (bs, be, b, _c, _y) in blocks}
    for _, r in tw.iterrows():
        bs, be = blk_span[int(r["block"])]
        if r["window_start_sample_original"] < bs or r["window_end_sample_original"] > be:
            raise RecordingFailure("failed_output_validation", f"task window crosses block {int(r['block'])}")
    if list(df.columns) != FULL_SCHEMA:
        raise RecordingFailure("failed_output_validation", "column order/set != fixed schema")
    if df["configuration_hash"].iloc[0] != cfg_hash or f"cfg-{df['configuration_short_hash'].iloc[0]}" not in folder.name:
        raise RecordingFailure("failed_output_validation", "configuration_hash does not match folder")
    if not baseline_available:
        bc_cols = [b for (_r, (b, _k)) in CORRECTION_MAP.items()]
        if not df.loc[df["row_type"] == "task_window", bc_cols].isna().all().all():
            raise RecordingFailure("failed_output_validation", "baseline unavailable but corrected values present")


# ============================================================================
# 13. EXISTING-OUTPUT VALIDATION + AUDIT + MANIFESTS
# ============================================================================
def validate_existing_output(path, cfg_hash):
    """Structurally validate the COMPLETE existing CSV (never just the first rows). A truncated or
    schema/hash-mismatched file is rejected."""
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return False, f"unreadable: {exc}"
    if list(df.columns) != FULL_SCHEMA:
        return False, "column set/order != current schema"
    if len(df) == 0:
        return False, "empty file"
    if (df["configuration_hash"].astype(str) != cfg_hash).any():
        return False, "configuration_hash mismatch on some row"
    if (df["feature_schema_version"].astype(str) != FEATURE_SCHEMA_VERSION).any():
        return False, "feature_schema_version mismatch"
    if df["run_stem"].astype(str).nunique() != 1:
        return False, "multiple run_stem values"
    if not set(df["row_type"].astype(str).unique()) <= {"baseline_window", "baseline_summary", "task_window"}:
        return False, "invalid row_type present"
    if int((df["row_type"] == "baseline_summary").sum()) != 1:
        return False, "not exactly one baseline_summary row"
    if df["window_id"].duplicated().any():
        return False, "duplicate window_id"
    if not (df["is_task_window"].astype(str).str.lower().isin(["true", "false"])).all():
        return False, "non-boolean is_task_window"
    is_tw = df["is_task_window"].astype(str).str.lower() == "true"
    if not (is_tw == (df["row_type"] == "task_window")).all():
        return False, "is_task_window inconsistent with row_type"
    # FIX 1: same-schema truncation guard. The constant expected-count columns must be present, constant,
    # valid non-negative integers, and MATCH the actual number of task rows, baseline rows, and represented
    # task blocks. This rejects a full-schema CSV that lost even one task or baseline row.
    for col in ("expected_task_window_count", "expected_baseline_window_count", "expected_block_count"):
        if df[col].nunique(dropna=False) != 1:
            return False, f"{col} not constant across rows"
        try:
            iv = int(df[col].iloc[0])
        except (ValueError, TypeError):
            return False, f"{col} not a valid integer ({df[col].iloc[0]!r})"
        if iv < 0:
            return False, f"{col} negative ({iv})"
    exp_task = int(df["expected_task_window_count"].iloc[0])
    exp_base = int(df["expected_baseline_window_count"].iloc[0])
    exp_block = int(df["expected_block_count"].iloc[0])
    n_task_actual = int((df["row_type"] == "task_window").sum())
    n_base_actual = int((df["row_type"] == "baseline_window").sum())
    if n_task_actual != exp_task:
        return False, f"task rows {n_task_actual} != expected_task_window_count {exp_task}"
    if n_base_actual != exp_base:
        return False, f"baseline rows {n_base_actual} != expected_baseline_window_count {exp_base}"
    represented_blocks = int(df.loc[df["row_type"] == "task_window", "block"].nunique(dropna=True))
    if represented_blocks != exp_block:
        return False, f"represented task blocks {represented_blocks} != expected_block_count {exp_block}"
    tw = df[df["row_type"] == "task_window"]
    if len(tw):
        fs = float(df["original_sfreq"].iloc[0])
        durs = (tw["window_end_sample_original"] - tw["window_start_sample_original"]).to_numpy(float)
        if WINDOW_MODE == "block_tiling" and np.any(np.abs(durs - round(WINDOW_SIZE_SEC * fs)) > 1):
            return False, "a task window is not the configured duration"
        cross = ((tw["window_start_sample_original"] < tw["block_start_sample_original"]) |
                 (tw["window_end_sample_original"] > tw["block_end_sample_original"]))
        if cross.any():
            return False, "a task window crosses its block"
        bc_cols = [b for (_r, (b, _k)) in CORRECTION_MAP.items()]
        base_unavail = str(df["baseline_available"].iloc[0]).lower() in ("false", "0", "nan")
        if base_unavail and not df.loc[df["row_type"] == "task_window", bc_cols].isna().all().all():
            return False, "baseline unavailable but corrected task values present"
    return True, ""


def write_manifests(folder, cfg, cfg_hash):
    folder.mkdir(parents=True, exist_ok=True)
    man = folder / "extraction_configuration.json"
    if not man.exists():
        man.write_text(json.dumps({"configuration_hash": cfg_hash, "canonical_configuration": cfg}, indent=2),
                       encoding="utf-8")
    fd = folder / "feature_definitions.csv"
    if not fd.exists():
        feature_definitions().to_csv(fd, index=False)


def _role(col):
    if MODALITY_OF_COLUMN.get(col) in ("eog_vertical", "eog_horizontal"):
        return "exploratory_feature"
    if col in ECG_QC or col in RSP_QC:
        return "qc_support_feature"
    return "primary_model_candidate"


FDEF_COLUMNS = ["feature", "modality", "raw_corrected_qc", "model_role", "definition", "formula",
                "signal_source", "channels_regions", "band", "edge_convention", "library_function",
                "function_args", "unit", "baseline_correction_formula", "minimum_supporting_events",
                "insufficient_data_rule", "valid_zero_rule", "window_length_sensitivity",
                "interpretation_note", "conventional_validity_note"]


def _fdef(col, **kw):
    row = {c: "" for c in FDEF_COLUMNS}
    row["feature"] = col; row["modality"] = MODALITY_OF_COLUMN.get(col, "?"); row["model_role"] = _role(col)
    row["raw_corrected_qc"] = ("qc" if col in ECG_QC + RSP_QC
                               else "corrected" if (col.endswith("_bc") or "_bc_" in col) else "raw")
    row.update(kw)
    return row


def feature_definitions():
    rows = []
    WELCH_ARGS = "mne.psd_array_welch(window=hamming,n_per_seg=2.0s,n_overlap=50%,n_fft=8.0s,average=mean,density)"
    EDGE = {"theta": "4<=f<8", "alpha": "8<=f<13", "beta": "13<=f<=30 (inclusive)", "low_beta": "13<=f<20"}
    src300 = "cleaned EEG @300Hz (ICA-applied, average-referenced)"
    for ch in EEG_CHANNELS_62:
        for band in ("theta", "alpha", "beta"):
            wl = "medium" if band == "theta" else "low"
            rows.append(_fdef(f"eeg_{band}_{ch}_raw_power", definition=f"integrated Welch PSD power in {band} at {ch}",
                              formula="trapz(PSD(f) over band)", signal_source=src300, channels_regions=ch,
                              band=band, edge_convention=EDGE[band], library_function=WELCH_ARGS,
                              unit="V^2 (integrated power)", baseline_correction_formula="see *_bc_db",
                              insufficient_data_rule="NaN if PSD undefined", valid_zero_rule="n/a",
                              window_length_sensitivity=wl))
            rows.append(_fdef(f"eeg_{band}_{ch}_bc_db", definition=f"dB baseline-corrected {band} power at {ch}",
                              formula="10*log10(task_linear/mean_baseline_linear)", signal_source=src300,
                              channels_regions=ch, band=band, edge_convention=EDGE[band], library_function=WELCH_ARGS,
                              unit="dB", baseline_correction_formula="10*log10(task/mean_baseline_linear)",
                              insufficient_data_rule="NaN if raw or reference undefined/<=0",
                              valid_zero_rule="n/a", window_length_sensitivity=wl))
    reg = {"eeg_frontal_theta": (REGION_FRONTAL_THETA, "theta"), "eeg_posterior_alpha": (REGION_POSTERIOR_ALPHA, "alpha"),
           "eeg_low_beta": (REGION_LOW_BETA, "low_beta")}
    for base, (chans, band) in reg.items():
        rows.append(_fdef(f"{base}_raw_power", definition=f"mean {band} power over region",
                          formula="mean_channels(integrated PSD)", signal_source=src300,
                          channels_regions=",".join(chans), band=band, edge_convention=EDGE[band],
                          library_function=WELCH_ARGS, unit="V^2", baseline_correction_formula="see *_bc_db",
                          insufficient_data_rule="NaN", valid_zero_rule="n/a"))
        rows.append(_fdef(f"{base}_bc_db", definition=f"dB corrected regional {band} power",
                          formula="10*log10(task/mean_baseline_linear)", signal_source=src300,
                          channels_regions=",".join(chans), band=band, library_function=WELCH_ARGS, unit="dB",
                          baseline_correction_formula="10*log10(task/mean_baseline_linear)"))
    rows.append(_fdef("eeg_theta_alpha_ratio_raw", definition="frontal theta / posterior alpha (linear)",
                      formula="frontal_theta / posterior_alpha", signal_source=src300,
                      channels_regions="frontal_theta / posterior_alpha", unit="ratio",
                      baseline_correction_formula="task - mean_baseline"))
    rows.append(_fdef("eeg_theta_alpha_ratio_bc_diff", definition="baseline-corrected theta/alpha ratio",
                      formula="task_ratio - mean_baseline_ratio", unit="ratio",
                      baseline_correction_formula="task - mean_baseline"))
    rows.append(_fdef("eeg_engagement_index_raw", definition="Pope engagement low_beta/(alpha+theta) over sites",
                      formula="mean_lowbeta/(mean_alpha+mean_theta)", signal_source=src300,
                      channels_regions=",".join(REGION_ENGAGEMENT), unit="ratio",
                      baseline_correction_formula="task - mean_baseline"))
    rows.append(_fdef("eeg_engagement_index_bc_diff", definition="baseline-corrected engagement index",
                      formula="task - mean_baseline", unit="ratio", baseline_correction_formula="task - mean_baseline"))
    # ---- ECG ----
    ecg_src = "ECG_clean (per valid segment; nk.ecg_peaks correct_artifacts=True; no re-clean)"
    def ecg(col, d, form, unit, wl, mn, note=""):
        rows.append(_fdef(col, definition=d, formula=form, signal_source=ecg_src, library_function="nk.ecg_peaks",
                          function_args="correct_artifacts=True", unit=unit, minimum_supporting_events=mn,
                          insufficient_data_rule="NaN", valid_zero_rule="n/a",
                          baseline_correction_formula="task - mean_baseline", window_length_sensitivity=wl,
                          conventional_validity_note=note))
    ecg("ecg_mean_hr_raw_bpm", "mean heart rate", "mean(60/RR)", "bpm", "low", ">=2 R-peaks")
    ecg("ecg_mean_hr_bc_bpm", "baseline-corrected mean HR", "task - mean_baseline", "bpm", "low", ">=2 R-peaks")
    ecg("ecg_mean_rr_raw_sec", "mean RR interval", "mean(RR)", "s", "low", ">=2 R-peaks")
    ecg("ecg_mean_rr_bc_sec", "baseline-corrected mean RR", "task - mean_baseline", "s", "low", ">=2 R-peaks")
    NOTE = "short-window HRV is unstable; NOT a robust conventional HRV estimate at 8 s"
    ecg("ecg_rr_sd_raw_sec", "SD of RR", "std(RR, ddof=0)", "s", "high", ">=2 RR", NOTE)
    ecg("ecg_rr_sd_bc_sec", "corrected RR SD", "task - mean_baseline", "s", "high", ">=2 RR", NOTE)
    ecg("ecg_hr_sd_raw_bpm", "SD of instantaneous HR", "std(60/RR, ddof=0)", "bpm", "high", ">=2 RR", NOTE)
    ecg("ecg_hr_sd_bc_bpm", "corrected HR SD", "task - mean_baseline", "bpm", "high", ">=2 RR", NOTE)
    ecg("ecg_rmssd_raw_ms", "RMSSD", "sqrt(mean(diff(RR_ms)^2))", "ms", "high", ">=3 RR", NOTE)
    ecg("ecg_rmssd_bc_ms", "corrected RMSSD", "task - mean_baseline", "ms", "high", ">=3 RR", NOTE)
    ecg("ecg_pnn50_raw_percent", "pNN50", "100*mean(|diff(RR_ms)|>50)", "percent", "high", ">=3 RR", NOTE)
    ecg("ecg_pnn50_bc_percentage_points", "corrected pNN50", "task - mean_baseline", "percentage_points", "high", ">=3 RR", NOTE)
    rows.append(_fdef("ecg_rpeak_count", definition="R-peaks in window", formula="count", signal_source=ecg_src,
                      library_function="nk.ecg_peaks", unit="count", valid_zero_rule="0 allowed",
                      insufficient_data_rule="n/a (QC)"))
    rows.append(_fdef("ecg_rr_interval_count", definition="RR intervals in window", formula="count",
                      signal_source=ecg_src, unit="count", valid_zero_rule="0 allowed", insufficient_data_rule="n/a (QC)"))
    # ---- EDA ----
    eda_src = "EDA_clean (per valid segment; nk.eda_phasic + nk.eda_peaks; no re-clean)"
    def eda(col, d, form, unit, wl, vz, mn=""):
        rows.append(_fdef(col, definition=d, formula=form, signal_source=eda_src,
                          library_function="nk.eda_phasic / nk.eda_peaks",
                          function_args=f"amplitude_min={EDA_AMPLITUDE_MIN}", unit=unit, minimum_supporting_events=mn,
                          insufficient_data_rule="NaN if decomposition failed", valid_zero_rule=vz,
                          baseline_correction_formula="task - mean_baseline", window_length_sensitivity=wl))
    eda("eda_tonic_mean_raw_S", "mean EDA_Tonic", "mean(EDA_Tonic)", "S", "low", "n/a")
    eda("eda_tonic_mean_bc_S", "corrected tonic mean", "task - mean_baseline", "S", "low", "n/a")
    eda("eda_tonic_sd_raw_S", "SD EDA_Tonic", "std(EDA_Tonic, ddof=0)", "S", "low", "n/a")
    eda("eda_tonic_sd_bc_S", "corrected tonic SD", "task - mean_baseline", "S", "low", "n/a")
    eda("eda_tonic_slope_raw_S_per_sec", "tonic slope", "polyfit(t, EDA_Tonic, 1)[0]", "S/s", "medium", "n/a", ">=2 finite")
    eda("eda_tonic_slope_bc_S_per_sec", "corrected tonic slope", "task - mean_baseline", "S/s", "medium", "n/a")
    eda("eda_scr_count_raw", "SCR count", "count(SCR peaks)", "count", "high", "0 = no SCR (valid)")
    eda("eda_scr_count_bc", "corrected SCR count", "task - mean_baseline", "count", "high", "n/a")
    eda("eda_scr_mean_amplitude_raw_S", "mean SCR amplitude", "mean(SCR amps)", "S", "high", "0.0 if no SCR")
    eda("eda_scr_mean_amplitude_bc_S", "corrected mean SCR amplitude", "task - mean_baseline", "S", "high", "n/a")
    eda("eda_scr_summed_amplitude_raw_S", "summed SCR amplitude", "sum(SCR amps)", "S", "high", "0.0 if no SCR")
    eda("eda_scr_summed_amplitude_bc_S", "corrected summed SCR amplitude", "task - mean_baseline", "S", "high", "n/a")
    eda("eda_positive_phasic_auc_raw_S_sec", "positive phasic AUC", "trapz(max(EDA_Phasic,0) dt)", "S*s", "high",
        "0.0 only if finite phasic integrates to 0; NaN if decomposition failed")
    eda("eda_positive_phasic_auc_bc_S_sec", "corrected positive phasic AUC", "task - mean_baseline", "S*s", "high", "n/a")
    # ---- RSP ----
    rsp_src = "RSP_clean (per valid segment; nk.rsp_peaks for detection; window-local complete cycles; no re-clean)"
    def rsp(col, d, form, unit, wl, mn):
        rows.append(_fdef(col, definition=d, formula=form, signal_source=rsp_src, library_function="nk.rsp_peaks",
                          function_args=f"method={RSP_CLEAN_METHOD}", unit=unit, minimum_supporting_events=mn,
                          insufficient_data_rule="NaN", valid_zero_rule="n/a",
                          baseline_correction_formula="task - mean_baseline", window_length_sensitivity=wl))
    rsp("rsp_mean_rate_raw_bpm", "mean rate over complete in-window cycles", "mean(60/trough_interval)", "bpm", "medium", ">=1 cycle")
    rsp("rsp_mean_rate_bc_bpm", "corrected mean rate", "task - mean_baseline", "bpm", "medium", ">=1 cycle")
    rsp("rsp_mean_amplitude_raw", "mean cycle amplitude", "mean(peak - preceding_trough)", "RSP_clean units", "medium", ">=1 cycle")
    rsp("rsp_mean_amplitude_bc", "corrected mean amplitude", "task - mean_baseline", "RSP_clean units", "medium", ">=1 cycle")
    rsp("rsp_rate_sd_raw_bpm", "SD of cycle rates", "std(cycle rates, ddof=0)", "bpm", "high", ">=2 cycles")
    rsp("rsp_rate_sd_bc_bpm", "corrected rate SD", "task - mean_baseline", "bpm", "high", ">=2 cycles")
    rsp("rsp_amplitude_sd_raw", "SD of cycle amplitudes", "std(cycle amplitudes, ddof=0)", "RSP_clean units", "high", ">=2 cycles")
    rsp("rsp_amplitude_sd_bc", "corrected amplitude SD", "task - mean_baseline", "RSP_clean units", "high", ">=2 cycles")
    rows.append(_fdef("rsp_cycle_count", definition="complete eligible in-window cycles", formula="count",
                      signal_source=rsp_src, unit="count", valid_zero_rule="0 allowed", insufficient_data_rule="n/a (QC)"))
    # ---- exploratory ICA-ocular ----
    rows.append(_fdef("ica_ocular_blink_count_raw", definition="blink count from EOG_vertical ICA source",
                      formula="count(nk.eog_findpeaks)", signal_source="EOG_vertical ICA source (per segment)",
                      library_function="nk.eog_findpeaks", unit="count", valid_zero_rule="0 = no blink (valid)",
                      baseline_correction_formula="task - mean_baseline", window_length_sensitivity="high",
                      interpretation_note="exploratory ICA-derived; not a physical EOG voltage"))
    rows.append(_fdef("ica_ocular_blink_count_bc", definition="corrected blink count", formula="task - mean_baseline",
                      unit="count", baseline_correction_formula="task - mean_baseline",
                      interpretation_note="exploratory"))
    for c, d in [("ica_horizontal_component_sd_raw", "SD of EOG_horizontal ICA source"),
                 ("ica_horizontal_component_range_raw", "max-min of EOG_horizontal ICA source")]:
        rows.append(_fdef(c, definition=d, formula="std / (max-min)", signal_source="EOG_horizontal ICA source",
                          unit="arbitrary ICA-source units", interpretation_note="exploratory; within-recording only, "
                          "not cross-subject comparable", window_length_sensitivity="medium"))
    for c in ["ica_horizontal_component_sd_bc", "ica_horizontal_component_range_bc"]:
        rows.append(_fdef(c, definition="corrected horizontal ICA-source stat", formula="task - mean_baseline",
                          unit="arbitrary ICA-source units", baseline_correction_formula="task - mean_baseline",
                          interpretation_note="exploratory"))
    return pd.DataFrame(rows, columns=FDEF_COLUMNS)


def update_extraction_audit(folder, audit_row):
    path = folder / "feature_extraction_audit.csv"
    prev = pd.read_csv(path).to_dict("records") if path.is_file() else []
    prev = [r for r in prev if str(r.get("run_stem")) != audit_row["run_stem"]]
    prev.append(audit_row)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prev).to_csv(path, index=False)


# ============================================================================
# 14. PER-RECORDING ORCHESTRATION
# ============================================================================
def _summarize_warnings(caught):
    seen = []
    for w in (caught or []):
        cat = getattr(w.category, "__name__", "Warning")
        msg = str(w.message).strip().splitlines()[0][:140] if str(w.message).strip() else ""
        key = f"{cat}: {msg}".strip()
        if key not in seen:
            seen.append(key)
    return " | ".join(seen[:12])


def process_recording(fif_path, expanded, cfg, cfg_hash, short_hash, folder):
    fif_path = Path(fif_path)
    subj, sess, task, stem = parse_stem(fif_path)
    audit = {"run_stem": stem, "subject": subj, "session": sess, "task": task,
             "input_fif_path": str(fif_path), "configuration_hash": cfg_hash, "script_hash": script_hash()}
    if subj == "sub-006":
        audit["status"] = "excluded_subject"; audit["reason"] = "sub-006 globally excluded"
        return "excluded_subject", audit
    out_path = folder / f"{stem}_features.csv"
    if out_path.exists() and not OVERWRITE:
        ok, why = validate_existing_output(out_path, cfg_hash)
        audit["status"] = "skipped_existing_valid" if ok else "failed_existing_invalid"
        audit["reason"] = why
        return audit["status"], audit
    try:
        raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR")
        validate_input_fif(raw)
        summary, prov_note = load_preprocessing_summary(stem)
        check_summary_channel_agreement(raw, summary)
        fs = float(raw.info["sfreq"])

        gaps = identify_acquisition_skips(raw)
        bad_gaps = [g for g in gaps if g["classify"] != "benign_trailing"]
        audit["acq_skips"] = gaps
        if bad_gaps:
            raise RecordingFailure("failed_internal_acquisition_gap_policy_unresolved",
                                   f"internal/uncertain acquisition gap(s): {bad_gaps}")
        segments = split_valid_continuous_segments(int(raw.n_times), gaps)

        blocks, method = identify_task_blocks(raw, subj, sess, task)   # raises BlockValidationError
        audit["block_method"] = method; audit["n_blocks"] = len(blocks)

        task_rows = build_task_windows(raw, blocks)
        if not task_rows:
            raise RecordingFailure("failed_window_creation", "no task windows produced")

        bstart, bend, bmeta = identify_resting_baseline(raw)
        if bstart is None:
            base_rows, n_base, base_usable = [], 0, np.nan
            baseline_available = False; baseline_status = "failed"
            baseline_reason = bmeta.get("reason", "no relaxation pair")
        else:
            base_rows, n_base, base_usable = build_baseline_windows(raw, bstart, bend)
            n_base = len(base_rows)
            baseline_available = n_base > 0
            baseline_status = "available" if baseline_available else "failed"
            baseline_reason = "" if baseline_available else "no complete matched-duration baseline window"

        # FIX 5: NO window (task or baseline) may overlap ANY acquisition skip — INCLUDING a benign trailing
        # pad. Signal segments already exclude the pad, so an overlapping window would otherwise be silently
        # clipped/shortened; any overlap is a hard failure and no CSV is written (expected count: zero).
        overlaps = find_window_skip_overlaps(task_rows + base_rows, gaps)
        if overlaps:
            r0, g0 = overlaps[0]
            raise RecordingFailure(
                "failed_window_overlaps_acquisition_skip",
                f"{len(overlaps)} window(s) overlap an acquisition skip; first "
                f"window[{r0['window_start_sample_original']}:{r0['window_end_sample_original']}] "
                f"gap[{g0['start_sample']}:{g0['end_sample']}] classify={g0['classify']}")
        n_task_expected = len(task_rows); n_base_expected = len(base_rows)
        n_block_expected = len({r["block"] for r in task_rows})

        all_rows = task_rows + base_rows
        # ---- run requested + available modalities ----
        modstatus = {}
        for m in ("eeg", "ecg", "eda", "rsp", "eog_vertical", "eog_horizontal"):
            req = m in expanded; avail = modality_input_available(raw, m)
            modstatus[f"{m}_requested"] = req; modstatus[f"{m}_input_available"] = avail
            modstatus[f"{m}_extraction_status"] = "not_requested" if not req else (
                "unavailable_in_preprocessing" if not avail else "pending")
            modstatus[f"{m}_extraction_reason"] = "" if (not req or avail) else modality_unavailable_reason(summary, m)

        any_success = False; partial_failure = False
        runners = {"eeg": lambda: extract_eeg_features(raw, all_rows),
                   "ecg": lambda: extract_ecg_features(raw, all_rows, segments),
                   "eda": lambda: extract_eda_features(raw, all_rows, segments),
                   "rsp": lambda: extract_rsp_features(raw, all_rows, segments),
                   "eog_vertical": lambda: extract_ocular_features(raw, all_rows, segments, "eog_vertical"),
                   "eog_horizontal": lambda: extract_ocular_features(raw, all_rows, segments, "eog_horizontal")}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for m, run in runners.items():
                if modstatus[f"{m}_extraction_status"] != "pending":
                    continue
                try:
                    feats = run()
                    for wi, r in enumerate(all_rows):
                        r.update(feats.get(wi, {}))
                    modstatus[f"{m}_extraction_status"] = "success"; any_success = True
                except Exception as exc:
                    modstatus[f"{m}_extraction_status"] = "failed"
                    modstatus[f"{m}_extraction_reason"] = str(exc)[:200]; partial_failure = True
        warn_msgs = _summarize_warnings(caught)

        # FIX 2: EEG is the REQUIRED core modality. If EEG was requested and its extraction failed, the whole
        # recording fails (no CSV) even if an optional modality (e.g. ECG) succeeded. When EEG was not
        # requested (e.g. a physio-only configuration) it is neither computed nor treated as a failure.
        if modstatus["eeg_requested"] and modstatus["eeg_extraction_status"] == "failed":
            raise RecordingFailure("failed_eeg_feature_extraction",
                                   f"EEG feature extraction failed: {modstatus['eeg_extraction_reason']}")

        if any(modstatus[f"{m}_requested"] for m in ("eeg", "ecg", "eda", "rsp", "eog_vertical", "eog_horizontal")) \
                and not any_success and not any(modstatus[f"{m}_extraction_status"] == "success" for m in
                                                ("eeg", "ecg", "eda", "rsp", "eog_vertical", "eog_horizontal")):
            raise RecordingFailure("failed_requested_modalities", "none of the requested available modalities extracted")

        # ---- baseline references + correction (+ feature-specific baseline audit) ----
        refs = calculate_baseline_references(all_rows, baseline_available)
        baseline_correct_features(all_rows, refs)
        base_finite = {rc: int(sum(1 for r in base_rows if np.isfinite(r.get(rc, np.nan)))) for rc in CORRECTION_MAP}
        missing_ref = [rc for rc in CORRECTION_MAP if baseline_available and not np.isfinite(refs.get(rc, np.nan))]

        # ---- baseline_summary row (raw = per-feature references, corrected = NaN) ----
        summ = {c: np.nan for c in FEATURE_COLUMNS}
        for raw_col, (bc_col, _k) in CORRECTION_MAP.items():
            summ[raw_col] = refs.get(raw_col, np.nan)
        summ_row = dict(row_type="baseline_summary", window_origin="resting_baseline_summary",
                        block=np.nan, condition="", y=np.nan, window_index_in_block=np.nan,
                        baseline_window_index=np.nan, stimulus_index_in_block=np.nan,
                        stimulus_sample_original=np.nan, trial_id="", block_start_sample_original=np.nan,
                        block_end_sample_original=np.nan, window_start_sample_original=-1,
                        window_end_sample_original=-1, omitted_remainder_sec=np.nan)
        summ_row.update(summ)
        all_rows_full = all_rows + [summ_row]

        baseline_eligible = baseline_available
        meta = _recording_meta(fif_path, subj, sess, task, stem, raw, expanded, cfg_hash, short_hash,
                               baseline_available, baseline_status, baseline_reason, baseline_eligible,
                               n_task_expected, n_base_expected, n_block_expected)
        df = assemble_recording_table(all_rows_full, meta, modstatus, refs)
        validate_recording_table(df, blocks, n_task_expected, n_base_expected, baseline_available, cfg_hash, folder)

        # ---- ATOMIC write: temp -> full structural re-validation -> rename ----
        folder.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            raise RecordingFailure("failed_output_validation", "output appeared during processing")
        write_manifests(folder, cfg, cfg_hash)
        tmp = out_path.with_name(out_path.name + ".tmp")
        df.to_csv(tmp, index=False)
        ok_w, why_w = validate_existing_output(tmp, cfg_hash)
        if not ok_w:
            try:
                tmp.unlink()
            except Exception:
                pass
            raise RecordingFailure("failed_output_validation", f"written-file self-check failed: {why_w}")
        os.replace(str(tmp), str(out_path))

        # ---- rich extraction audit ----
        tw_feat = df.loc[df["row_type"] == "task_window", FEATURE_COLUMNS]
        finite_pct = ({c: round(100.0 * float(np.isfinite(pd.to_numeric(tw_feat[c], errors="coerce")).mean()), 1)
                       for c in FEATURE_COLUMNS} if len(tw_feat) else {})
        status = _overall_status(modstatus, expanded, baseline_available, partial_failure)
        spec = get_task_spec(subject_number(subj), task)
        mstat = {m: modstatus[f"{m}_extraction_status"] for m in
                 ("eeg", "ecg", "eda", "rsp", "eog_vertical", "eog_horizontal")}
        mreason = {m: modstatus[f"{m}_extraction_reason"] for m in
                   ("eeg", "ecg", "eda", "rsp", "eog_vertical", "eog_horizontal")}
        audit.update(status=status, reason="", block_method=method, n_blocks=len(blocks),
                     expected_block_markers=spec["expected_block_markers"], n_task_windows=n_task_expected,
                     n_baseline_windows=n_base_expected, task_windows_excluded_by_skip=0,
                     baseline_usable_s=base_usable, baseline_available=baseline_available,
                     baseline_status=baseline_status, baseline_failure_reason=baseline_reason,
                     baseline_corrected_eligible=baseline_eligible,
                     baseline_feature_finite_counts=json.dumps(base_finite),
                     features_missing_baseline_reference=",".join(missing_ref),
                     protocol_version=spec.get("color_version"), output_csv=str(out_path),
                     output_size_bytes=int(out_path.stat().st_size), n_feature_columns=len(FEATURE_COLUMNS),
                     feature_finite_pct=json.dumps(finite_pct),
                     acq_skip_classes=",".join(g["classify"] for g in gaps) or "none",
                     modality_status=json.dumps(mstat), modality_reason=json.dumps(mreason),
                     relaxation=json.dumps(bmeta), warnings=warn_msgs,
                     **summary_provenance(summary, prov_note))
        return status, audit
    except (RecordingFailure, BlockValidationError) as exc:
        st = getattr(exc, "status", "failed_block_validation")
        audit["status"] = st; audit["reason"] = str(exc)
        return st, audit
    except Exception as exc:
        import traceback; traceback.print_exc()
        audit["status"] = "failed_input"; audit["reason"] = f"unexpected: {exc}"
        return "failed_input", audit


def _overall_status(modstatus, expanded, baseline_available, partial_failure):
    if not baseline_available:
        return "success_raw_only_baseline_unavailable"
    if partial_failure:
        return "success_with_partial_modality_failure"
    missing = any(modstatus[f"{m}_extraction_status"] == "unavailable_in_preprocessing" for m in expanded)
    return "success_with_missing_optional_modalities" if missing else "success"


def _recording_meta(fif_path, subj, sess, task, stem, raw, expanded, cfg_hash, short_hash,
                    baseline_available, baseline_status, baseline_reason, baseline_eligible,
                    n_task_expected, n_base_expected, n_block_expected):
    return {
        "extraction_version": EXTRACTION_VERSION, "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "configuration_hash": cfg_hash, "configuration_short_hash": short_hash,
        "preprocessing_version": PREPROCESSING_VERSION, "preprocessing_root": INPUT_ROOT.name,
        "preprocessing_summary_path": str(PREPROC_SUMMARY_PATH), "input_fif_path": str(fif_path),
        "source_run": fif_path.name, "subject": subj, "session": sess, "task": task, "run_stem": stem,
        "original_sfreq": float(raw.info["sfreq"]), "original_n_times": int(raw.n_times),
        "original_first_samp": int(raw.first_samp), "window_mode": WINDOW_MODE,
        "configured_window_size_sec": WINDOW_SIZE_SEC, "configured_window_step_sec": WINDOW_STEP_SEC,
        "baseline_window_size_sec": BASELINE_WINDOW_SIZE_SEC, "baseline_window_step_sec": BASELINE_WINDOW_STEP_SEC,
        "baseline_trim_start_sec": BASELINE_TRIM_START_SEC, "baseline_trim_end_sec": BASELINE_TRIM_END_SEC,
        # normalized to the expanded set so an alias vs an explicit set never changes per-row values
        "selected_modalities_requested": ",".join(sorted(expanded)),
        "selected_modalities_expanded": ",".join(sorted(expanded)),
        "baseline_available": baseline_available, "baseline_status": baseline_status,
        "baseline_failure_reason": baseline_reason, "baseline_corrected_analysis_eligible": baseline_eligible,
        "expected_task_window_count": n_task_expected, "expected_baseline_window_count": n_base_expected,
        "expected_block_count": n_block_expected,
        "script_hash": script_hash(), "python_version": platform.python_version(),
        "mne_version": mne.__version__, "neurokit_version": nk.__version__,
        "numpy_version": np.__version__, "pandas_version": pd.__version__}


# ============================================================================
# 15. DRIVER
# ============================================================================
def discover_inputs():
    fifs = []
    for pid in sorted(d.name for d in INPUT_ROOT.glob("sub-*") if d.is_dir()):
        if pid == "sub-006":
            continue
        for ses in sorted(d for d in (INPUT_ROOT / pid).glob("ses-*") if d.is_dir()):
            fifs += sorted((ses / "eeg").glob("*_desc-clean_multimodal.fif"))
    return fifs


def main():
    expanded = validate_configuration()
    cfg = canonical_configuration(expanded)
    cfg_hash, short_hash = calculate_configuration_hash(cfg)
    folder = resolve_output_directory(expanded, short_hash)
    print(f"[cfg] hash={cfg_hash}\n[out] {folder}")
    if RUN_MODE == "single":
        if not SINGLE_FILE:
            print("RUN_MODE='single' but SINGLE_FILE is None."); raise SystemExit(1)
        status, audit = process_recording(SINGLE_FILE, expanded, cfg, cfg_hash, short_hash, folder)
        update_extraction_audit(folder, audit)
        print(f"DONE single -> status={status}  ({audit.get('reason','')})")
    elif RUN_MODE == "batch":
        fifs = discover_inputs()
        print(f"batch: {len(fifs)} recordings")
        counts = {}
        for f in fifs:
            status, audit = process_recording(f, expanded, cfg, cfg_hash, short_hash, folder)
            update_extraction_audit(folder, audit)
            counts[status] = counts.get(status, 0) + 1
            print(f"  {audit['run_stem']:42} -> {status}  {str(audit.get('reason', ''))[:60]}")
        print(f"DONE batch -> {counts}")
        nonfailure = {"success", "success_with_missing_optional_modalities",
                      "success_with_partial_modality_failure", "success_raw_only_baseline_unavailable",
                      "skipped_existing_valid", "excluded_subject"}
        n_failed = sum(v for k, v in counts.items() if k not in nonfailure)
        if n_failed:
            print(f"batch had {n_failed} unexpected failed recording(s) -> nonzero exit")
            raise SystemExit(2)
    else:
        print(f"Unknown RUN_MODE={RUN_MODE!r}"); raise SystemExit(1)


if __name__ == "__main__":
    main()
