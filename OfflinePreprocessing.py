"""Comprehensive preprocessing pipeline for multimodal EEG data.

Pipeline order (per file):
  1)  Load all 69 channels from HDF5 into one multimodal MNE Raw
  2)  Assign correct channel types (eeg / ecg / gsr / resp)
  3)  Rename frontopolar channels to MNE convention (FP -> Fp)
  4)  Set standard 10-20 montage
  5)  Drop A1/A2 ear-reference channels (no scalp positions)
    6)  Detect bad EEG channels (pyprep) and store original bad list
    7)  Interpolate bad EEG channels (before ICA)
    8)  Apply average EEG re-reference (before ICA)
    9)  Create a separate 1 Hz high-pass EEG copy for ICA fitting
    10) Fit ICA (variance-based dimensionality) on interpolated+rereferenced EEG
    11) Detect ECG / EOG / muscle artefact candidate components
    12) Open interactive ICA plots for mandatory manual review
    13) Prompt for final manual ICA exclusions
    14) Apply ICA to the main raw (EEG channels only)
    15) Apply final analysis filters per modality
    16) Save multimodal .fif + ICA solution

Preserves: stable channel layout, real channel names/types, bad-channel
metadata, ICA solution.  Works on a COPY of raw data — source HDF5 files
are never modified.
"""

import os
import h5py
import numpy as np
from pathlib import Path
import mne
from mne.preprocessing import ICA
from pyprep.find_noisy_channels import NoisyChannels
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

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
FS = 1200  # Sampling frequency in Hz

# A1/A2 are auricular (ear-lobe) reference electrodes.  They have no scalp
# position in the standard 10-20 montage, cannot be interpolated, and would
# corrupt an average EEG reference.  They are loaded with the raw data for
# full transparency, then dropped explicitly before the main pipeline.
EAR_CHANNELS = ['A1', 'A2']

# g.tec labels use uppercase "FP"; MNE standard_1020 uses lowercase "Fp".
RENAME_TO_1020 = {'FP1': 'Fp1', 'FP2': 'Fp2', 'FPz': 'Fpz'}

# FIR filter keyword arguments used throughout the pipeline (MNE defaults).
FIR_KW = dict(method='fir', phase='zero', fir_window='hamming',
              fir_design='firwin')


# ============================================================================
# 1. LOADING
# ============================================================================
def load_multimodal_raw(hdf5_path):
    """Load all 69 channels from HDF5 and return one multimodal MNE Raw.

    Channel types:
        EEG  — 64 electrode channels (including A1/A2)
        ECG  — ECG1, ECG2
        GSR  — GSR1, GSR2
        RESP — Respiration

    Data are read as float64 copies; the source file is never modified.
    Hardcoded channel labels are used as the primary naming strategy.
    If channel count does not match the hardcoded list, this function aborts.
    """
    with h5py.File(hdf5_path, 'r') as f:
        data = np.array(f['/RawData/Samples']).astype(np.float64)

    if data.ndim != 2:
        raise ValueError(
            f"Unexpected /RawData/Samples shape {data.shape}; expected 2D array"
        )

    expected_n = len(ALL_CHANNELS)
    actual_n = data.shape[1]
    if actual_n != expected_n:
        msg = (
            "Channel-count mismatch for hardcoded channel labeling: "
            f"expected {expected_n} channels, found {actual_n} channels in "
            f"/RawData/Samples for file {hdf5_path}. "
            "Hardcoded channel labeling may be invalid for this file. "
            "Aborting this file."
        )
        warnings.warn(msg)
        print(f"  WARNING: {msg}")
        raise ValueError(msg)

    ch_types = []
    for name in ALL_CHANNELS:
        if 'ECG' in name:
            ch_types.append('ecg')
        elif 'GSR' in name:
            ch_types.append('gsr')
        elif name == 'Respiration':
            ch_types.append('resp')
        else:
            ch_types.append('eeg')

    info = mne.create_info(ch_names=list(ALL_CHANNELS), sfreq=FS,
                           ch_types=ch_types)
    raw = mne.io.RawArray(data.T, info)
    print(f"  Loaded {len(ALL_CHANNELS)} channels, {data.shape[0]} samples")
    return raw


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
def detect_bad_eeg_channels(raw):
    """Detect bad EEG channels with pyprep and MARK them in raw.info['bads'].

    A temporary 0.5-40 Hz filtered EEG-only copy is used for reliable
    detection.  The main raw data is NOT modified and bad channels are NOT
    removed — they remain in the data matrix at their original positions.

    Returns the sorted list of bad EEG channel names.
    """
    print("  Running pyprep bad-channel detection...")
    raw_det = raw.copy().pick('eeg')
    raw_det.filter(l_freq=0.5, h_freq=40.0, **FIR_KW)

    nc = NoisyChannels(raw_det)
    nc.find_bad_by_nan_flat()
    nc.find_bad_by_deviation()
    nc.find_bad_by_correlation()

    bad_chs = sorted(set(
        list(nc.bad_by_nan_flat)
        + list(nc.bad_by_deviation)
        + list(nc.bad_by_correlation)
    ))

    raw.info['bads'] = bad_chs
    if bad_chs:
        print(f"  Marked {len(bad_chs)} bad EEG channel(s): {bad_chs}")
    else:
        print("  No bad EEG channels detected")
    return bad_chs


# ============================================================================
# 6-9. ICA PIPELINE
# ============================================================================
def prompt_manual_ica_exclude(candidate_inds, n_components):
    """Prompt user for final ICA exclusions and validate robustly.

    Parameters
    ----------
    candidate_inds : list[int]
        Auto-detected candidate component indices.
    n_components : int
        Number of fitted ICA components.

    Returns
    -------
    list[int]
        Sorted unique component indices selected by the user.
    """
    print("\n  ICA candidate summary:")
    if candidate_inds:
        print(f"  Auto-detected candidate ICs: {candidate_inds}")
    else:
        print("  No auto-detected candidates")
    print(f"  Valid IC index range: 0 to {n_components - 1}")

    while True:
        user_text = input(
            "Enter ICA components to exclude for this file "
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


def run_ica_pipeline(raw):
    """Fit ICA, auto-detect artefacts, manually review, then apply ICA.

    This function assumes bad-channel interpolation and average EEG
    re-referencing were already applied to `raw` before it is called.

    a) Copy raw, high-pass EEG at 1 Hz for ICA fitting.
    b) Fit ICA on interpolated+rereferenced EEG channels.
    c) Detect ECG artefact components (if ECG channels exist).
    d) Detect EOG artefact components via virtual EOG from frontal EEG.
    e) Detect muscle artefact components.
    f) Open interactive ICA inspection plots locally.
    g) Prompt for final manual exclusions and set ica.exclude.
    h) Apply ICA to the main raw (EEG channels only; non-EEG untouched).

    Returns the fitted ICA object with ica.exclude set, or None if there
    are too few good EEG channels.
    """
    # ---- a) ICA-fitting copy: 1 Hz high-pass on EEG only ----
    print("  Creating ICA-fitting copy (1 Hz high-pass on EEG)...")
    raw_ica = raw.copy()
    raw_ica.filter(l_freq=1.0, h_freq=None, picks='eeg', **FIR_KW)

    # ICA is intentionally after interpolation; do not exclude previously bad
    # channels from fitting once they have been interpolated.
    raw_ica.info['bads'] = []

    n_good = len(mne.pick_types(raw_ica.info, eeg=True, exclude=[]))
    if n_good < 3:
        raise RuntimeError(
            f"Only {n_good} EEG channel(s) available for ICA after interpolation"
        )

    # Use variance-based dimensionality to avoid an overly restrictive hard cap.
    n_components = 0.99
    print(
        "  Fitting ICA with n_components=0.99 "
        f"on {n_good} EEG channels (interpolated + average-referenced)"
    )
    ica = ICA(n_components=n_components, random_state=42, method='fastica')
    ica.fit(raw_ica, picks='eeg')

    def _print_top_scores(label, inds, scores, top_n=5):
        if scores is None:
            print(f"    {label}: no scores returned")
            return
        score_arr = np.asarray(scores, dtype=float).ravel()
        if score_arr.size == 0:
            print(f"    {label}: empty scores")
            return

        top_idx = np.argsort(np.abs(score_arr))[::-1][:top_n]
        top_pairs = [
            (int(i), float(score_arr[i])) for i in top_idx
            if np.isfinite(score_arr[i])
        ]
        print(f"    {label} candidates: {inds if inds else []}")
        if top_pairs:
            top_txt = ", ".join([f"IC {i}: {s:.4f}" for i, s in top_pairs])
            print(f"    {label} top |score| components: {top_txt}")
        else:
            print(f"    {label} top |score| components: none")

    # ---- c) Detect ECG artefact components ----
    ecg_inds = []
    ecg_scores = None
    ecg_chs = [ch for ch in raw_ica.ch_names if 'ECG' in ch]
    if ecg_chs:
        try:
            ecg_inds, ecg_scores = ica.find_bads_ecg(raw_ica, ch_name=ecg_chs[0])
            ecg_inds = sorted(set(int(i) for i in ecg_inds))
        except Exception as exc:
            print(f"  Warning: ECG artefact detection failed — {exc}")
    else:
        print("  No ECG channel found for ECG IC auto-detection")

    # ---- d) Detect EOG artefact components ----
    eog_inds = []
    eog_scores = None
    # Frontal channel names after FP -> Fp rename
    frontal = ['Fp1', 'Fpz', 'Fp2']
    avail = [ch for ch in frontal
             if ch in raw_ica.ch_names and ch not in raw_ica.info['bads']]

    if len(avail) >= 2:
        # Build virtual EOG as the mean of available frontal channels
        frontal_data = raw_ica.copy().pick(avail).get_data()
        veog = frontal_data.mean(axis=0, keepdims=True)
        eog_info = mne.create_info(['Virtual_EOG'], sfreq=FS,
                                   ch_types=['eog'])
        eog_raw = mne.io.RawArray(veog, eog_info)
        raw_eog = raw_ica.copy()
        raw_eog.add_channels([eog_raw], force_update_info=True)
        try:
            eog_inds, eog_scores = ica.find_bads_eog(raw_eog, ch_name='Virtual_EOG')
            eog_inds = sorted(set(int(i) for i in eog_inds))
            print(f"  EOG detection used virtual EOG from frontal channels: {avail}")
        except Exception as exc:
            print(f"  Warning: EOG artefact detection failed — {exc}")
    elif len(avail) == 1:
        try:
            eog_inds, eog_scores = ica.find_bads_eog(raw_ica, ch_name=avail[0])
            eog_inds = sorted(set(int(i) for i in eog_inds))
            print(f"  EOG detection used single frontal channel: {avail[0]}")
        except Exception as exc:
            print(f"  Warning: EOG artefact detection failed — {exc}")
    else:
        print("  Warning: no usable frontal channels for EOG detection")

    # ---- e) Detect muscle artefact components ----
    muscle_inds = []
    muscle_scores = None
    try:
        muscle_inds, muscle_scores = ica.find_bads_muscle(raw_ica)
        muscle_inds = sorted(set(int(i) for i in muscle_inds))
    except Exception as exc:
        print(f"  Warning: muscle artefact detection failed — {exc}")

    # ---- f) Combine candidates and print clearly ----
    candidate_inds = sorted(set(ecg_inds + eog_inds + muscle_inds))
    print("\n  Auto-detected ICA candidate components:")
    print(f"    ECG candidate ICs:     {ecg_inds if ecg_inds else []}")
    print(f"    EOG candidate ICs:     {eog_inds if eog_inds else []}")
    print(f"    Muscle candidate ICs:  {muscle_inds if muscle_inds else []}")
    print(f"    Combined candidate ICs:{candidate_inds if candidate_inds else []}")
    _print_top_scores("ECG", ecg_inds, ecg_scores)
    _print_top_scores("EOG", eog_inds, eog_scores)
    _print_top_scores("Muscle", muscle_inds, muscle_scores)

    # ---- g) Interactive manual review ----
    try:
        if candidate_inds:
            print("  Opening interactive topomaps for candidate ICs...")
            ica.plot_components(picks=candidate_inds, show=True)

            print("  Opening interactive IC properties for candidate ICs (one-by-one)...")
            for ic in candidate_inds:
                ica.plot_properties(raw_ica, picks=[ic], show=True)

            print("  Opening interactive source traces for candidate ICs...")
            ica.plot_sources(raw_ica, picks=candidate_inds, show=True)
        else:
            print("  No auto-detected candidates")
            print("  Opening interactive topomaps for all ICs...")
            ica.plot_components(show=True)

        # Ensure figures remain open for local inspection before prompt.
        plt.show(block=True)
    except Exception as exc:
        plt.close('all')
        raise RuntimeError(
            f"Mandatory ICA interactive plotting failed; aborting file. Details: {exc}"
        ) from exc

    # ---- h) Manual exclusion prompt and apply ----
    n_components_fitted = int(ica.n_components_)
    manual_exclude = prompt_manual_ica_exclude(candidate_inds, n_components_fitted)
    ica.exclude = manual_exclude
    print(f"  Final manual ICA exclusions ({len(ica.exclude)}): {ica.exclude}")

    # Close all open figures before moving to the next file.
    plt.close('all')

    # ica.apply modifies only the EEG channels that ICA was fit on;
    # ECG / GSR / Respiration channels are left untouched.
    ica.apply(raw)
    print("  ICA applied to main raw (EEG channels only), after manual confirmation")
    return ica


# ============================================================================
# 10. INTERPOLATE BAD CHANNELS (after ICA)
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
# 11. AVERAGE REFERENCE (after ICA + interpolation)
# ============================================================================
def apply_average_reference(raw):
    """Apply average EEG re-reference directly (not as a projection).

    In this pipeline, average reference is applied BEFORE ICA.
    """
    raw.set_eeg_reference("average", projection=False)
    print("  Average EEG reference applied")


# ============================================================================
# 12. FINAL ANALYSIS FILTERS
# ============================================================================
def apply_final_filters(raw):
    """Apply modality-specific analysis filters to the multimodal raw.

    EEG:         0.5 - 40 Hz  band-pass
    ECG:         0.5 - 40 Hz  band-pass
    GSR:         DC  -  1 Hz  low-pass  (h_trans_bandwidth = 0.5 Hz)
    Respiration: DC  - 30 Hz  low-pass

    FIR settings: method='fir', phase='zero',
                  fir_window='hamming', fir_design='firwin'.
    """
    print("  EEG: 0.5-40 Hz band-pass")
    raw.filter(l_freq=0.5, h_freq=40.0, picks='eeg', **FIR_KW)

    ecg_picks = [ch for ch in raw.ch_names if 'ECG' in ch]
    if ecg_picks:
        print(f"  ECG ({ecg_picks}): 0.5-40 Hz band-pass")
        raw.filter(l_freq=0.5, h_freq=40.0, picks=ecg_picks, **FIR_KW)

    gsr_picks = [ch for ch in raw.ch_names if 'GSR' in ch]
    if gsr_picks:
        print(f"  GSR ({gsr_picks}): DC-1 Hz low-pass")
        raw.filter(l_freq=None, h_freq=1.0, picks=gsr_picks,
                   h_trans_bandwidth=0.5, **FIR_KW)

    resp_picks = [ch for ch in raw.ch_names if ch == 'Respiration']
    if resp_picks:
        print(f"  Respiration ({resp_picks}): DC-30 Hz low-pass")
        raw.filter(l_freq=None, h_freq=30.0, picks=resp_picks, **FIR_KW)


# ============================================================================
# FILE-LEVEL PIPELINE
# ============================================================================
def preprocess_file(hdf5_path, output_folder):
    """Run the full preprocessing pipeline on one HDF5 file.

    Saves:
      - <name>_preprocessed.fif      (multimodal cleaned Raw)
      - <name>_preprocessed-ica.fif  (ICA solution)
    """
    filename = os.path.basename(hdf5_path)
    print(f"\n{'='*70}")
    print(f"Processing: {filename}")
    print(f"{'='*70}")

    try:
        # 1-2. Load all 69 channels with real names and types
        print("1. Loading raw data (all 69 channels)...")
        raw = load_multimodal_raw(hdf5_path)

        # 3-4. Rename FP -> Fp and set standard 10-20 montage
        print("2. Setting EEG montage (standard 10-20)...")
        set_eeg_montage(raw)

        # 5. Drop A1/A2 — ear references without scalp positions
        print("3. Dropping A1/A2 ear-reference channels...")
        drop_ear_channels(raw)

        # 6. Detect bad EEG channels and store original bad list
        print("4. Detecting bad EEG channels...")
        original_bad_channels = detect_bad_eeg_channels(raw)

        # 7. Interpolate bad EEG channels BEFORE ICA
        print("5. Interpolating bad EEG channels (pre-ICA)...")
        interpolate_bad_channels(raw, original_bad_channels)

        # 8. Average EEG re-reference BEFORE ICA
        print("6. Applying average EEG re-reference (pre-ICA)...")
        apply_average_reference(raw)

        # 9-14. ICA pipeline (fit on 1 Hz copy, manual review, apply)
        print("7. Running ICA pipeline (post-interpolation + post-rereference)...")
        ica = run_ica_pipeline(raw)

        # 15. Final analysis filters (modality-specific, using picks)
        print("8. Applying final analysis filters...")
        apply_final_filters(raw)

        # 16. Save
        print("9. Saving...")
        n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
        n_ecg = len([ch for ch in raw.ch_names if 'ECG' in ch])
        n_gsr = len([ch for ch in raw.ch_names if 'GSR' in ch])
        n_resp = len([ch for ch in raw.ch_names if ch == 'Respiration'])
        ica_excl = ica.exclude if ica is not None else []

        raw.info['description'] = (
            f"Preprocessed multimodal data. "
            f"Dropped: A1, A2 (ear references, no scalp positions). "
            f"FP1/FP2/FPz renamed to Fp1/Fp2/Fpz (MNE convention). "
            f"Original bad EEG channels detected ({len(original_bad_channels)}): "
            f"{original_bad_channels if original_bad_channels else 'none'}. "
            f"Bad EEG channels were interpolated before ICA. "
            f"Re-reference: average EEG (applied before ICA). "
            f"ICA manually reviewed; components excluded ({len(ica_excl)}): {ica_excl}. "
            f"Filters — EEG: 0.5-40 Hz; ECG: 0.5-40 Hz; "
            f"GSR: DC-1 Hz; Resp: DC-30 Hz "
            f"(FIR, hamming, firwin, zero-phase). "
            f"Layout: {n_eeg} EEG, {n_ecg} ECG, {n_gsr} GSR, {n_resp} Resp."
        )

        out_name = filename.replace('.hdf5', '_preprocessed.fif')
        out_path = os.path.join(output_folder, out_name)
        raw.save(out_path, fmt='single', overwrite=True)
        print(f"   ✓ Raw saved:  {out_path}")

        if ica is not None:
            ica_path = out_path.replace('.fif', '-ica.fif')
            ica.save(ica_path, overwrite=True)
            print(f"   ✓ ICA saved:  {ica_path}")

        print(f"   Channels ({len(raw.ch_names)}): {raw.ch_names}")
        print(f"   Samples: {raw.n_times}")
        print(f"{'='*70}\n")
        return True

    except Exception as e:
        print(f"✗ ERROR processing {filename}: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================================
# BATCH PROCESSING
# ============================================================================
def process_all_participants(base_folder, output_parent_folder):
    """Process every HDF5 file in every numeric participant sub-folder."""
    print(f"\n{'='*80}")
    print("PREPROCESSING PIPELINE")
    print(f"{'='*80}")
    print(f"Data folder:   {base_folder}")
    print(f"Output folder: {output_parent_folder}\n")

    try:
        participant_dirs = sorted(
            d for d in os.listdir(base_folder)
            if os.path.isdir(os.path.join(base_folder, d)) and d.isdigit()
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
        if pid == "006":
            print("[006] skipped (only one session for now)")
            continue

        included_count += 1
        p_path = os.path.join(base_folder, pid)
        out_dir = os.path.join(output_parent_folder, f"participant_{pid}")
        os.makedirs(out_dir, exist_ok=True)

        files = sorted(Path(p_path).glob("*.hdf5"))
        if not files:
            print(f"[{pid}] ⊘ No HDF5 files\n")
            continue

        print(f"[{pid}] {len(files)} file(s)")
        for f in files:
            if preprocess_file(str(f), out_dir):
                total_ok += 1
            else:
                total_fail += 1

    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Participants found:    {len(participant_dirs)}")
    print(f"Participants included: {included_count}")
    print(f"Processed:    {total_ok}")
    print(f"Failed:       {total_fail}")
    print(f"{'='*80}\n")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    data_folder = r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\gtec"
    output_folder = r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\preprocessed_data"

    if not os.path.isdir(data_folder):
        print(f"✗ Data folder not found: {data_folder}")
        exit(1)

    os.makedirs(output_folder, exist_ok=True)
    process_all_participants(data_folder, output_folder)
