"""mask_block_physio.py

Apply the SAME section-50 corrupted-channel mask (the set of recordings whose GSR / ECG channel
is corrupted) to the BLOCK-level physio set. The flags are a property of the recording's channel,
not of the window length, so they are detected on the 8 s set (exactly as mask_bad_physio.py does)
and then applied to features_physio_block_25062026 -> ..._masked. NON-DESTRUCTIVE.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import mask_bad_physio as M

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
SRC_8S = ROOT / "features_physio_25062026"          # detect flags here (within-recording variability)
SRC_BLK = ROOT / "features_physio_block_25062026"   # apply to the block set
DST_BLK = ROOT / "features_physio_block_25062026_masked"


def detect_bad():
    files = sorted(SRC_8S.glob("*_physio.csv"))
    labs, G, E = [], [], []
    for f in files:
        df = pd.read_csv(f)
        labs.append(f.name[:-len("_physio.csv")])
        G.append(np.nanstd(pd.to_numeric(df["gsr_mean_SCL"], errors="coerce")))
        E.append(np.nanstd(pd.to_numeric(df["ecg_std_HR"], errors="coerce")))
    zg, ze = M.modz(np.array(G)), M.modz(np.array(E))
    gsr_bad = {labs[i] for i in range(len(labs)) if zg[i] > M.Z}
    ecg_bad = {labs[i] for i in range(len(labs)) if ze[i] > M.Z}
    return gsr_bad, ecg_bad


def main():
    gsr_bad, ecg_bad = detect_bad()
    print(f"GSR-corrupted ({len(gsr_bad)}): {sorted(gsr_bad)}")
    print(f"ECG-corrupted ({len(ecg_bad)}): {sorted(ecg_bad)}")
    if DST_BLK.exists():
        shutil.rmtree(DST_BLK)
    DST_BLK.mkdir(parents=True)
    files = sorted(SRC_BLK.glob("*_physio.csv"))
    for f in files:
        lab = f.name[:-len("_physio.csv")]
        df = pd.read_csv(f)
        if lab in gsr_bad:
            df[M.GSR_COLS] = np.nan
        if lab in ecg_bad:
            df[M.ECG_COLS] = np.nan
        df.to_csv(DST_BLK / f.name, index=False)
    print(f"wrote {len(files)} masked block CSVs -> {DST_BLK.name}")


if __name__ == "__main__":
    main()
