from pathlib import Path
import json
import mne


def qc_one_run(preprocessed_fif_path: str) -> None:
    """
    Post-run QC for one saved preprocessed run.

    Expected companion files next to the raw FIF:
      - <stem>_desc-preprocessed_ica.fif
      - <stem>_desc-keptintervals_samples.json
    """
    fif_path = Path(preprocessed_fif_path)
    if not fif_path.exists():
        raise FileNotFoundError(f"Raw FIF not found: {fif_path}")

    if not fif_path.name.endswith("_desc-preprocessed_eeg.fif"):
        raise ValueError(
            "Expected a file ending with '_desc-preprocessed_eeg.fif', "
            f"got: {fif_path.name}"
        )

    stem = fif_path.name[:-len("_desc-preprocessed_eeg.fif")]
    ica_path = fif_path.with_name(f"{stem}_desc-preprocessed_ica.fif")
    intervals_path = fif_path.with_name(f"{stem}_desc-keptintervals_samples.json")

    print("=" * 80)
    print("POST-RUN QC")
    print("=" * 80)
    print(f"Raw FIF:      {fif_path}")
    print(f"ICA FIF:      {ica_path}")
    print(f"Intervals:    {intervals_path}")
    print()

    # ------------------------------------------------------------------
    # 1) Load raw
    # ------------------------------------------------------------------
    print("1) Loading raw FIF...")
    raw = mne.io.read_raw_fif(str(fif_path), preload=False, verbose="ERROR")
    print(raw)
    print()

    # ------------------------------------------------------------------
    # 2) Basic structure checks
    # ------------------------------------------------------------------
    print("2) Basic structure checks...")
    ch_names = raw.ch_names
    ch_types = raw.get_channel_types()

    eeg_chs = [ch for ch, t in zip(ch_names, ch_types) if t == "eeg"]
    ecg_chs = [ch for ch, t in zip(ch_names, ch_types) if t == "ecg"]
    gsr_chs = [ch for ch, t in zip(ch_names, ch_types) if t == "gsr"]
    resp_chs = [ch for ch, t in zip(ch_names, ch_types) if t == "resp"]

    print(f"Total channels: {len(ch_names)}")
    print(f"EEG channels:   {len(eeg_chs)}")
    print(f"ECG channels:   {ecg_chs}")
    print(f"GSR channels:   {gsr_chs}")
    print(f"Resp channels:  {resp_chs}")
    print(f"Sampling rate:  {raw.info['sfreq']}")
    print(f"Samples:        {raw.n_times}")
    print()

    # A1/A2 should be gone
    if "A1" in ch_names or "A2" in ch_names:
        print("WARNING: A1/A2 still present in saved data.")
    else:
        print("OK: A1/A2 are absent.")

    # There should be only one ECG and one GSR after selection
    if len(ecg_chs) != 1:
        print(f"WARNING: Expected exactly 1 ECG channel, found {len(ecg_chs)}.")
    else:
        print("OK: Exactly 1 ECG channel present.")

    if len(gsr_chs) != 1:
        print(f"WARNING: Expected exactly 1 GSR channel, found {len(gsr_chs)}.")
    else:
        print("OK: Exactly 1 GSR channel present.")

    if len(resp_chs) != 1:
        print(f"WARNING: Expected exactly 1 respiration channel, found {len(resp_chs)}.")
    else:
        print("OK: Exactly 1 respiration channel present.")

    print()

    # ------------------------------------------------------------------
    # 3) Metadata checks
    # ------------------------------------------------------------------
    print("3) Metadata checks...")
    desc = raw.info.get("description", "")
    if not desc:
        print("WARNING: raw.info['description'] is empty.")
    else:
        print("Description found.")
        print("-" * 80)
        print(desc)
        print("-" * 80)

    print(f"Final raw.info['bads']: {raw.info.get('bads', [])}")
    print("Note: empty bad list is expected here because interpolation used reset_bads=True.")
    print()

    # ------------------------------------------------------------------
    # 4) Intervals JSON checks
    # ------------------------------------------------------------------
    print("4) Interval sidecar checks...")
    if not intervals_path.exists():
        print("WARNING: Interval JSON sidecar not found.")
    else:
        with open(intervals_path, "r", encoding="utf-8") as f:
            interval_data = json.load(f)

        print("Interval JSON loaded.")
        for key in ["source_run", "block_method", "merged_intervals_samples", "pad_seconds", "sfreq"]:
            if key not in interval_data:
                print(f"WARNING: Missing key in interval JSON: {key}")

        merged = interval_data.get("merged_intervals_samples", [])
        print(f"Intervals count: {len(merged)}")
        print(f"Pad seconds:     {interval_data.get('pad_seconds')}")
        print(f"JSON sfreq:      {interval_data.get('sfreq')}")

        if merged:
            print("Intervals preview:")
            for i, iv in enumerate(merged[:5], start=1):
                print(f"  {i}: {iv}")

            # Basic interval validity checks
            bad_interval = False
            prev_end = None
            for iv in merged:
                if not isinstance(iv, (list, tuple)) or len(iv) != 2:
                    print(f"WARNING: Invalid interval shape: {iv}")
                    bad_interval = True
                    continue
                start, end = iv
                if end < start:
                    print(f"WARNING: Interval has end < start: {iv}")
                    bad_interval = True
                if prev_end is not None and start <= prev_end:
                    print(f"WARNING: Intervals are not strictly separated after merging: {iv}")
                    bad_interval = True
                prev_end = end

            if not bad_interval:
                print("OK: Interval list looks structurally valid.")

    print()

    # ------------------------------------------------------------------
    # 5) ICA file checks
    # ------------------------------------------------------------------
    print("5) ICA checks...")
    if not ica_path.exists():
        print("WARNING: ICA FIF not found.")
    else:
        ica = mne.preprocessing.read_ica(str(ica_path), verbose="ERROR")
        print(ica)
        print(f"Excluded ICs: {ica.exclude}")
        print(f"Number of ICA components: {ica.n_components_}")

    print()

    # ------------------------------------------------------------------
    # 6) Quick interactive QC suggestions
    # ------------------------------------------------------------------
    print("6) Manual visual QC suggestions...")
    print("You can now run:")
    print("  raw.plot()")
    print("  raw.compute_psd().plot()")
    print()
    print("Examples:")
    print("  raw.plot(duration=20)")
    print("  raw.compute_psd().plot()")
    print()

    print("=" * 80)
    print("QC FINISHED")
    print("=" * 80)


if __name__ == "__main__":
    # Change this to one saved preprocessed raw FIF
    qc_one_run(
        r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\preprocessed_data\sub-001\ses-a\eeg\sub-001_ses-a_task-color_run-01_desc-preprocessed_eeg.fif"
    )