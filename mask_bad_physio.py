"""mask_bad_physio.py

Per-recording detection + masking of corrupted physiological channels. For each recording,
the within-recording standard deviation of a marker feature (GSR: gsr_mean_SCL; ECG:
ecg_std_HR) is robust-z-scored across all 96 recordings; recordings with |z|>5 have that
modality's features set to NaN. Writes a NON-DESTRUCTIVE masked copy of the physio features
(features_physio_25062026_masked); the existing NaN filter in the decoder then removes them.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
SRC = ROOT / "features_physio_25062026"
DST = ROOT / "features_physio_25062026_masked"

GSR_COLS = ["gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL", "gsr_SCR_count",
            "gsr_mean_SCR_amplitude", "gsr_mean_SCR_latency", "gsr_SCR_area", "gsr_SCR_area_AUC"]
ECG_COLS = ["ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR", "ecg_HRV_RMSSD", "ecg_HRV_pNN50"]
Z = 5.0


def modz(x):
    m = np.nanmedian(x); mad = np.nanmedian(np.abs(x - m))
    return 0.6745 * (x - m) / mad if mad else np.zeros_like(x)


def main():
    files = sorted(SRC.glob("*_physio.csv"))
    labs, G, E = [], [], []
    for f in files:
        df = pd.read_csv(f)
        labs.append(f.name[:-len("_physio.csv")])
        G.append(np.nanstd(pd.to_numeric(df["gsr_mean_SCL"], errors="coerce")))
        E.append(np.nanstd(pd.to_numeric(df["ecg_std_HR"], errors="coerce")))
    zg, ze = modz(np.array(G)), modz(np.array(E))
    gsr_bad = {labs[i] for i in range(len(labs)) if zg[i] > Z}
    ecg_bad = {labs[i] for i in range(len(labs)) if ze[i] > Z}
    print(f"GSR-corrupted ({len(gsr_bad)}): {sorted(gsr_bad)}")
    print(f"ECG-corrupted ({len(ecg_bad)}): {sorted(ecg_bad)}")

    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    for f in files:
        lab = f.name[:-len("_physio.csv")]
        df = pd.read_csv(f)
        if lab in gsr_bad:
            df[GSR_COLS] = np.nan
        if lab in ecg_bad:
            df[ECG_COLS] = np.nan
        df.to_csv(DST / f.name, index=False)
    print(f"wrote {len(files)} masked CSVs -> {DST.name}")
    return sorted(gsr_bad), sorted(ecg_bad)


if __name__ == "__main__":
    main()
