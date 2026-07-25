"""channel_audit_allrec.py  (NEW FILE - uses the FIXED detector from the COPY; reads raw EDFs read-only)

Per-RECORDING GSR/ECG good/bad channel audit for ALL 96 recordings (subjects could move between tasks,
so a sensor may disconnect mid-session - the check must be per recording, not per session). For each
recording it scores BOTH raw channels (GSR1 & GSR2, ECG1 & ECG2) with the FIXED detector in
preprocessing_chanfix_25062026.py (GSR by smoothness, ECG by plausible/regular HR), picks the better one,
and flags a metric CORRUPT only if BOTH channels are unusable. -> _channel_audit_allrec.json +
_channel_corrupt_mask.json (recordings where a metric is truly corrupt). NON-DESTRUCTIVE.
"""
import sys
import re
import json
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import mne
mne.set_log_level("ERROR")

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import preprocessing_chanfix_25062026 as PC   # the COPY with the FIXED detector
import extract_physio_25062026 as P            # for FEATURE_COLUMNS (mask cols)

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RAW = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
GSR_TH = getattr(PC, "GSR_USABLE_THRESH", 0.90)
ECG_TH = getattr(PC, "ECG_USABLE_THRESH", 0.0)
GCOLS = [c for c in P.FEATURE_COLUMNS if c.startswith("gsr_")]
ECOLS = [c for c in P.FEATURE_COLUMNS if c.startswith("ecg_")]


def label(sub, sess, task):
    tk = "colors" if task == "color" else task
    return f"{tk}_{int(sub):02d}{sess}"


def main():
    edfs = sorted(RAW.glob("sub-*/ses-*/eeg/*task-*_eeg.edf"))
    print(f"{len(edfs)} raw recordings")
    out = {}
    mask = {}
    for i, f in enumerate(edfs, 1):
        m = re.search(r"sub-(\d+)_ses-([ab])_task-([a-z]+)", f.name)
        if not m:
            continue
        sub, sess, task = m.group(1), m.group(2), m.group(3)
        lab = label(sub, sess, task)
        try:
            raw = mne.io.read_raw_edf(str(f), preload=False, verbose="ERROR")
            picks = [c for c in ["GSR1", "GSR2", "ECG1", "ECG2"] if c in raw.ch_names]
            raw.pick(picks).load_data(verbose="ERROR")
            fs = float(raw.info["sfreq"])

            def sg(ch):
                return PC._nk_gsr_quality(raw.get_data(picks=ch)[0], fs) if ch in picks else -np.inf

            def se(ch):
                return PC._nk_ecg_quality(raw.get_data(picks=ch)[0], fs) if ch in picks else -np.inf
            g1, g2 = sg("GSR1"), sg("GSR2")
            e1, e2 = se("ECG1"), se("ECG2")
            gbest = "GSR1" if g1 >= g2 else "GSR2"
            ebest = "ECG1" if e1 >= e2 else "ECG2"
            gcorrupt = max(g1, g2) < GSR_TH
            ecorrupt = max(e1, e2) <= ECG_TH
            out[lab] = {"gsr1": round(g1, 3) if np.isfinite(g1) else None,
                        "gsr2": round(g2, 3) if np.isfinite(g2) else None, "gsr_best": gbest,
                        "gsr_corrupt": bool(gcorrupt),
                        "ecg1": round(e1, 3) if np.isfinite(e1) else None,
                        "ecg2": round(e2, 3) if np.isfinite(e2) else None, "ecg_best": ebest,
                        "ecg_corrupt": bool(ecorrupt)}
            cols = (GCOLS if gcorrupt else []) + (ECOLS if ecorrupt else [])
            if cols:
                mask[lab] = {"cols": cols}
            print(f"[{i:3}/{len(edfs)}] {lab:12} GSR {g1 if np.isfinite(g1) else '-'}/"
                  f"{g2 if np.isfinite(g2) else '-'} best {gbest}{' CORRUPT' if gcorrupt else ''} | "
                  f"ECG best {ebest}{' CORRUPT' if ecorrupt else ''}")
            json.dump(out, open(HERE / "_channel_audit_allrec.json", "w"), indent=1)
            json.dump(mask, open(HERE / "_channel_corrupt_mask.json", "w"), indent=1)
        except Exception as exc:
            print(f"[{i:3}] {f.name} FAILED: {exc}")
    ng = sum(v["gsr_corrupt"] for v in out.values()); ne = sum(v["ecg_corrupt"] for v in out.values())
    g1best = sum(v["gsr_best"] == "GSR1" for v in out.values())
    print(f"\nGSR truly corrupt (both bad): {ng}/{len(out)}  | ECG truly corrupt: {ne}/{len(out)}")
    print(f"GSR1 chosen in {g1best}/{len(out)} (old pipeline mostly chose GSR2)")
    print("saved _channel_audit_allrec.json + _channel_corrupt_mask.json")


if __name__ == "__main__":
    main()
