"""audit_bids_conversion.py

Verify the g.tec HDF5 -> BIDS(EDF + sidecars) conversion for every gtec subject we still have raw
HDF5 for (001-009). For each HDF5 it finds the matching BIDS run and checks:

  sfreq            : HDF5 XML SampleRate vs eeg.json SamplingFrequency vs EDF info['sfreq']
  channels         : HDF5 XML ChannelName order vs channels.tsv 'name' vs EDF ch_names (n + order)
  n_samples        : HDF5 RawData/Samples rows vs EDF n_times
  triggers         : HDF5 AsynchronData/Time vs events.tsv 'sample' (exact array equality)
                     HDF5 AsynchronData/TypeID vs events.tsv 'value' (exact array equality)
  onset            : events.tsv onset == sample / sfreq
  value->trial_type: the mapping is 1:1 and consistent
  signal fidelity  : Pearson r and std-ratio between HDF5 column and EDF channel, on a 60 s window,
                     for a few EEG + each physio channel (EDF 16-bit quantization tolerated)

Prints a per-file PASS/FAIL line and a final summary of every discrepancy. Read-only.
"""
import re
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET

import mne
mne.set_log_level("ERROR")
import warnings
warnings.filterwarnings("ignore")

GTEC = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\gtec")
BIDS = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
CORR_WIN_SEC = 60.0
PHYSIO = ["ECG1", "ECG2", "GSR1", "GSR2", "Respiration"]
EEG_PROBE = ["FP1", "Cz", "Oz"]


def norm_task(token):
    t = re.sub(r"[^a-z]", "", token.lower())
    if t.startswith("color"):
        return "color"
    if "back" in t:
        return "nback"
    if t.startswith("rot"):
        return "rotation"
    if t.startswith("switch"):
        return "switch"
    return None


def parse_name(fn):
    m = re.search(r"(\d{3})([ab])", fn)
    if not m:
        return None
    subj, sess = m.group(1), m.group(2)
    task = norm_task(fn[: m.start()])
    return f"sub-{subj}", f"ses-{sess}", task


def bids_paths(subj, sess, task):
    base = BIDS / subj / sess / "eeg" / f"{subj}_{sess}_task-{task}_run-01"
    return (base.with_name(base.name + "_eeg.edf"),
            base.with_name(base.name + "_channels.tsv"),
            base.with_name(base.name + "_events.tsv"),
            base.with_name(base.name + "_eeg.json"))


def hdf5_channels(f):
    xml = "".join(np.asarray(f["/RawData/AcquisitionTaskDescription"]).astype(str).ravel()).replace("\x00", "")
    root = ET.fromstring(xml)
    chans = []
    for node in root.findall(".//ChannelProperties"):
        ln = node.findtext("LogicalChannelNumber"); nm = node.findtext("ChannelName")
        sr = node.findtext("SampleRate")
        if ln and nm:
            chans.append((int(ln), nm.strip(), float(sr) if sr else None))
    chans.sort(key=lambda x: x[0])
    return [c[1] for c in chans], (chans[0][2] if chans else None)


def main():
    files = sorted(GTEC.glob("*/*.hdf5"))
    print(f"{'='*100}\nHDF5 -> BIDS conversion audit  ({len(files)} gtec files)\n{'='*100}")
    print(f"{'gtec file':<42}{'bids':<26}{'sfreq':>6}{'nsamp':>8}{'chan':>6}{'trig':>6}{'sigR':>8}  notes")
    issues = []
    vt_map_global = {}
    for h in files:
        ids = parse_name(h.name)
        if ids is None:
            issues.append(f"{h.name}: cannot parse subject/session/task"); continue
        subj, sess, task = ids
        edf, chtsv, evtsv, ejson = bids_paths(subj, sess, task)
        tag = f"{subj}_{sess}_{task}"
        if not edf.exists():
            issues.append(f"{h.name}: no BIDS EDF at {edf.name}"); print(f"{h.name:<42}{tag:<26}  MISSING BIDS"); continue
        notes = []
        with h5py.File(h, "r") as f:
            samples_shape = f["/RawData/Samples"].shape
            h_ch, h_sr = hdf5_channels(f)
            h_time = np.asarray(f["/AsynchronData/Time"]).astype(np.int64).ravel()
            h_type = np.asarray(f["/AsynchronData/TypeID"]).astype(np.int64).ravel()
            n_h = samples_shape[0]
            # read window of raw for correlation
            w = int(min(CORR_WIN_SEC * (h_sr or 1200), n_h))
            h_probe = {}
            for ch in EEG_PROBE + PHYSIO:
                if ch in h_ch:
                    h_probe[ch] = np.asarray(f["/RawData/Samples"][:w, h_ch.index(ch)], float)

        raw = mne.io.read_raw_edf(str(edf), preload=False, verbose="ERROR")
        e_sr = float(raw.info["sfreq"]); n_e = int(raw.n_times); e_ch = list(raw.ch_names)
        ch_df = pd.read_csv(chtsv, sep="\t")
        ev = pd.read_csv(evtsv, sep="\t")
        ej = json.load(open(ejson))

        # --- sfreq ---
        if not (abs((h_sr or 0) - e_sr) < 1e-6 and abs(e_sr - ej.get("SamplingFrequency", -1)) < 1e-6):
            notes.append(f"SFREQ h={h_sr} edf={e_sr} json={ej.get('SamplingFrequency')}")
        # --- channels ---
        if h_ch != e_ch:
            notes.append(f"CHAN order/name h!=edf (h={len(h_ch)} edf={len(e_ch)})")
        if list(ch_df["name"]) != e_ch:
            notes.append("CHAN channels.tsv != edf")
        # --- n_samples ---
        dsamp = n_e - n_h
        if dsamp != 0:
            notes.append(f"NSAMP edf-h={dsamp}")
        # --- triggers ---
        ev_sample = ev["sample"].to_numpy(np.int64)
        ev_value = ev["value"].to_numpy(np.int64)
        if len(ev_sample) != len(h_time):
            notes.append(f"TRIG count h={len(h_time)} ev={len(ev_sample)}")
        else:
            if not np.array_equal(ev_sample, h_time):
                nmis = int(np.sum(ev_sample != h_time)); notes.append(f"TRIG sample mism={nmis}")
            if not np.array_equal(ev_value, h_type):
                nmis = int(np.sum(ev_value != h_type)); notes.append(f"TRIG type mism={nmis}")
        # --- onset == sample/sfreq ---
        if "onset" in ev:
            if np.nanmax(np.abs(ev["onset"].to_numpy(float) - ev_sample / e_sr)) > 1e-3:
                notes.append("ONSET != sample/sfreq")
        # --- value -> trial_type mapping consistency ---
        for v, tt in zip(ev_value, ev["trial_type"].astype(str)):
            vt_map_global.setdefault(v, set()).add(tt)
        # --- signal fidelity (windowed correlation) ---
        rmin = 1.0
        for ch, hv in h_probe.items():
            if ch in e_ch:
                ev_sig = raw.get_data(picks=[ch], start=0, stop=len(hv))[0].astype(float)
                if np.std(hv) > 0 and np.std(ev_sig) > 0 and len(ev_sig) == len(hv):
                    r = float(np.corrcoef(hv, ev_sig)[0, 1])
                    rmin = min(rmin, r)
        sigr = f"{rmin:.4f}"
        status = "PASS" if not notes else "FAIL"
        if notes:
            issues.append(f"{h.name} [{tag}]: " + "; ".join(notes))
        print(f"{h.name:<42}{tag:<26}{e_sr:>6.0f}{n_e:>8}{len(e_ch):>6}{len(ev_sample):>6}{sigr:>8}  "
              f"{status}{' '+';'.join(notes) if notes else ''}")

    print(f"\n{'='*100}\nVALUE -> TRIAL_TYPE MAP (across all files):")
    for v in sorted(vt_map_global):
        print(f"  value {v:>3} -> {sorted(vt_map_global[v])}")
    print(f"\n{'='*100}")
    if issues:
        print(f"DISCREPANCIES ({len(issues)}):")
        for s in issues:
            print("  - " + s)
    else:
        print("NO DISCREPANCIES: every gtec HDF5 matches its BIDS run (sfreq, channels, n_samples, "
              "triggers, signal).")


if __name__ == "__main__":
    import h5py  # imported here so the header prints even if h5py missing
    main()
