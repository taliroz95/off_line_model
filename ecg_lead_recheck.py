"""ecg_lead_recheck.py  (NEW - reads raw EDFs read-only, writes one PNG)  2026-07-10

Re-examine the 8 recordings where R-peak-SNR picked ECG2 over ECG1 (all of sub-002 ses-a + sub-005
ses-b). The current SNR = median|R| / MAD(whole cleaned signal); MAD is contaminated by T-waves and
R-wave size, so a lead with LARGER real deflections can score lower. Here we add a fairer measure:
  snr_iso = median|R-peak| / median(std of the mid-diastole isoelectric segment between beats)
i.e. QRS height above the TRUE resting-baseline noise. Also HF-noise (std of the >20 Hz residual) and
R-height CV. Plots cleaned ECG1 vs ECG2 (6 s zoom, shared y) for each, so morphology is directly
comparable. -> _ecg_lead_recheck.png + printed table. NON-DESTRUCTIVE.
"""
import re
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import mne
mne.set_log_level("ERROR")
import neurokit2 as nk
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_ecg_lead_recheck.png")
# 8 ECG2-chosen + 2 clear ECG1-winners as reference
CASES = [("002", "a", "color"), ("002", "a", "nback"), ("002", "a", "rotation"), ("002", "a", "switch"),
         ("005", "b", "color"), ("005", "b", "nback"), ("005", "b", "rotation"), ("005", "b", "switch"),
         ("001", "a", "color"), ("004", "a", "nback")]
WIN = 180.0
ZOOM = 6.0


def metrics(x, fs):
    clean = nk.ecg_clean(np.asarray(x, float)[: int(WIN * fs)], sampling_rate=fs)
    _, info = nk.ecg_peaks(clean, sampling_rate=fs, correct_artifacts=True)
    pk = np.asarray(info.get("ECG_R_Peaks", []), int)
    pk = pk[(pk >= 0) & (pk < clean.size)]
    if pk.size < 5:
        return clean, pk, dict(snr_mad=np.nan, snr_iso=np.nan, hf=np.nan, rcv=np.nan)
    rh = np.abs(clean[pk])
    mad = 1.4826 * np.median(np.abs(clean - np.median(clean))) + 1e-30
    iso = []
    for a, b in zip(pk[:-1], pk[1:]):
        s, e = a + int(0.35 * (b - a)), a + int(0.6 * (b - a))
        if e > s:
            iso.append(np.std(clean[s:e]))
    iso = np.median(iso) + 1e-30 if iso else np.nan
    blo, alo = butter(4, 20.0 / (fs / 2), btype="high")
    hf = np.std(filtfilt(blo, alo, clean))
    return clean, pk, dict(snr_mad=float(np.median(rh) / mad), snr_iso=float(np.median(rh) / iso),
                           hf=float(hf), rcv=float(np.std(rh) / (np.mean(rh) + 1e-30)))


def main():
    fig, axes = plt.subplots(len(CASES), 1, figsize=(15, 22))
    print(f"{'recording':16} {'snr_mad E1/E2':16} {'snr_iso E1/E2':16} {'HFnoise E1/E2':18} "
          f"{'Rcv E1/E2':14} winner(iso)")
    for ax, (sub, sess, task) in zip(axes, CASES):
        lab = f"{'colors' if task=='color' else task}_{int(sub):02d}{sess}"
        fs_ = sorted(RAW.glob(f"sub-{sub}/ses-{sess}/eeg/*task-{task}*_eeg.edf"))
        raw = mne.io.read_raw_edf(str(fs_[0]), preload=False, verbose="ERROR")
        picks = [c for c in ["ECG1", "ECG2"] if c in raw.ch_names]
        raw.pick(picks).load_data(verbose="ERROR")
        fs = float(raw.info["sfreq"])
        c1, p1, m1 = metrics(raw.get_data(picks="ECG1")[0], fs)
        c2, p2, m2 = metrics(raw.get_data(picks="ECG2")[0], fs)
        z = slice(int(60 * fs), int((60 + ZOOM) * fs))
        t = np.arange(z.stop - z.start) / fs
        both = np.concatenate([c1[z], c2[z]])
        lo, hi = np.percentile(both, [0.2, 99.8]); pad = 0.1 * (hi - lo)
        ax.plot(t, c1[z], lw=0.8, color="#c0392b", label=f"ECG1 (iso-SNR {m1['snr_iso']:.1f})")
        ax.plot(t, c2[z], lw=0.8, color="#1a7f37", label=f"ECG2 (iso-SNR {m2['snr_iso']:.1f})")
        ax.set_ylim(lo - pad, hi + pad)
        win = "ECG1" if m1["snr_iso"] >= m2["snr_iso"] else "ECG2"
        ax.set_ylabel(lab, fontsize=9, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        ax.set_title(f"{lab}   iso-SNR winner = {win}", fontsize=9, loc="left")
        print(f"{lab:16} {m1['snr_mad']:6.1f}/{m2['snr_mad']:<6.1f}  {m1['snr_iso']:6.1f}/{m2['snr_iso']:<6.1f}  "
              f"{m1['hf']:.2e}/{m2['hf']:.2e}  {m1['rcv']:.2f}/{m2['rcv']:<5.2f} {win}")
    axes[-1].set_xlabel("time (s)  -  6 s cleaned-ECG zoom, shared y")
    fig.suptitle("ECG1 (red) vs ECG2 (green) cleaned - the 8 ECG2-chosen cases (top) + 2 ECG1-winners (bottom)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT, dpi=95); plt.close(fig)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
