"""audit_bids_conversion2.py
Targeted follow-ups to audit_bids_conversion.py:
  (1) sub-004 ses-b: HDF5 channel-name XML is empty -> verify signal by CHANNEL POSITION (assuming the
      fixed g.tec order = 64 EEG + ECG1/2 + GSR1/2 + Respiration) against the EDF, all 69 channels.
  (2) per-file value->trial_type uniqueness (must be 1:1 WITHIN each file) + trial_type vocabulary.
  (3) NSAMP: confirm the EDF/HDF5 sample difference is benign TRAILING padding (EDF[:n_h] matches HDF5
      exactly per channel; the appended tail carries NO triggers).
"""
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import mne
mne.set_log_level("ERROR")
import warnings
warnings.filterwarnings("ignore")

GTEC = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\gtec")
BIDS = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
ALL_CHANNELS = (['FP1','FPz','FP2','AF7','AF3','AF4','AF8','F7','F5','F3','F1','Fz','F2','F4','F6','F8',
 'FT7','FC5','FC3','FC1','FCz','FC2','FC4','FC6','FT8','T7','C5','C3','C1','Cz','C2','C4','C6','T8','TP7',
 'CP5','CP3','CP1','CPz','CP2','CP4','CP6','TP8','P7','P5','P3','P1','Pz','P2','P4','P6','P8','PO7','PO3',
 'POz','PO4','PO8','O1','Oz','O2','F9','F10','A1','A2'] + ['ECG1','ECG2','GSR1','GSR2','Respiration'])


def evpath(subj, sess, task):
    b = BIDS / subj / sess / "eeg" / f"{subj}_{sess}_task-{task}_run-01"
    return b.with_name(b.name + "_eeg.edf"), b.with_name(b.name + "_events.tsv")


print("=" * 90)
print("(1) sub-004 ses-b : signal fidelity BY CHANNEL POSITION (XML names were empty)")
print("=" * 90)
files_004b = {"color": "004/color_004b_2026.01.15_13.02.11.hdf5",
              "nback": "004/nback_004b_2026.01.15_12.30.44.hdf5",
              "rotation": "004/rotation_004b_2026.01.15_12.18.45.hdf5",
              "switch": "004/switch_004b_2026.01.15_12.49.56.hdf5"}
for task, rel in files_004b.items():
    h = GTEC / rel
    edf, _ = evpath("sub-004", "ses-b", task)
    with h5py.File(h, "r") as f:
        xml = "".join(np.asarray(f["/RawData/AcquisitionTaskDescription"]).astype(str).ravel())
        n_names = len(re.findall(r"<ChannelName>([^<]+)</ChannelName>", xml))
        w = min(72000, f["/RawData/Samples"].shape[0])
        S = np.asarray(f["/RawData/Samples"][:w, :], float)   # (w, 69)
    raw = mne.io.read_raw_edf(str(edf), preload=False)
    e_ch = list(raw.ch_names)
    rmins, worst = [], None
    for i in range(S.shape[1]):
        name = ALL_CHANNELS[i] if i < len(ALL_CHANNELS) else None
        if name in e_ch:
            es = raw.get_data(picks=[name], start=0, stop=w)[0].astype(float)
            if np.std(S[:, i]) > 0 and np.std(es) > 0:
                r = float(np.corrcoef(S[:, i], es)[0, 1]); rmins.append(r)
                if worst is None or r < worst[1]:
                    worst = (name, r)
    print(f"  sub-004_ses-b_{task:<8} xml_names={n_names:>2}  edf_ch={len(e_ch)}  "
          f"min_pos_corr={min(rmins):.4f}  worst={worst}")

print("\n" + "=" * 90)
print("(2) per-file value->trial_type uniqueness (1:1 within file) + vocabulary")
print("=" * 90)
bad_map = []
vocab_all = set()
nfiles = 0
for evtsv in sorted(BIDS.glob("sub-*/ses-*/eeg/*_events.tsv")):
    ev = pd.read_csv(evtsv, sep="\t")
    nfiles += 1
    g = ev.groupby("value")["trial_type"].nunique()
    multi = g[g > 1]
    vocab_all |= set(ev["trial_type"].astype(str).unique())
    if len(multi):
        bad_map.append((evtsv.name, dict(multi)))
print(f"  events.tsv files checked: {nfiles}")
print(f"  files where a 'value' maps to >1 trial_type WITHIN the file: {len(bad_map)}")
for nm, mm in bad_map[:10]:
    print("    -", nm, mm)
print(f"  trial_type vocabulary across all files: {sorted(vocab_all)}")

print("\n" + "=" * 90)
print("(3) NSAMP padding: EDF[:n_h] == HDF5 (full-length corr) + trailing tail check + no triggers in tail")
print("=" * 90)
checks = [("sub-001", "ses-a", "color", "001/color_001a_2025.12.21_13.16.49.hdf5"),
          ("sub-007", "ses-a", "switch", "007/switch_007a_2026.01.26_12.06.28.hdf5"),
          ("sub-009", "ses-b", "nback", "009/nback_009b_2026.02.16_10.44.59.hdf5")]
for subj, sess, task, rel in checks:
    h = GTEC / rel
    edf, evtsv = evpath(subj, sess, task)
    with h5py.File(h, "r") as f:
        n_h = f["/RawData/Samples"].shape[0]
        col = np.asarray(f["/RawData/Samples"][:, 0], float)            # full channel 0 (FP1)
        t_max = int(np.asarray(f["/AsynchronData/Time"]).ravel().max())
    raw = mne.io.read_raw_edf(str(edf), preload=False)
    n_e = int(raw.n_times)
    e0 = raw.get_data(picks=[0], start=0, stop=n_h)[0].astype(float)
    r_full = float(np.corrcoef(col, e0)[0, 1])
    tail = raw.get_data(picks=[0], start=n_h, stop=n_e)[0].astype(float)
    ev = pd.read_csv(evtsv, sep="\t")
    trig_in_tail = int((ev["sample"] >= n_h).sum())
    print(f"  {subj}_{sess}_{task}: n_h={n_h} n_e={n_e} pad={n_e-n_h} | full-len corr(ch0)={r_full:.6f} | "
          f"last_trigger@{t_max} (< n_h: {t_max < n_h}) | triggers_in_pad={trig_in_tail} | "
          f"tail std={np.std(tail):.3g}")
