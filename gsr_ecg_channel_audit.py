"""gsr_ecg_channel_audit.py  (NEW FILE - reads raw EDFs read-only)

Audits BOTH raw channels (GSR1 & GSR2, ECG1 & ECG2) per recording, so a metric is called CORRUPTED
only when BOTH of its channels are bad (otherwise the good channel was available and our selector just
picked the wrong one - salvageable, not corrupted). GSR quality: smoothness (lag-1s autocorrelation),
dynamic range (std), rail/clip fraction, flatline fraction. ECG quality: neurokit2 detected mean HR,
beat count, RR regularity (polarity-invariant, so a reversed ECG that still yields a plausible HR is
FINE). One nback recording per (subject, session) - channel quality is a per-session hardware property.
Saves _gsr_ecg_audit.json + trace plots. NON-DESTRUCTIVE.
"""
import sys
import json
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import mne
mne.set_log_level("ERROR")
import neurokit2 as nk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RAW = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
CHECK = [("003", "b"), ("004", "b"), ("001", "a"), ("002", "b"), ("005", "a"),
         ("008", "a"), ("008", "b"), ("007", "a"), ("007", "b"), ("001", "b")]


def gsr_quality(x, fs):
    x = np.asarray(x, float)
    xd = x[::int(max(1, fs // 20))]                      # ~20 Hz for smoothness/flatline
    lag = int(round(1.0 * (fs / max(1, fs // 20))))      # ~1 s lag
    ac = float(np.corrcoef(xd[:-lag], xd[lag:])[0, 1]) if len(xd) > lag + 2 else np.nan
    rng = np.nanmax(x) - np.nanmin(x)
    clip = float(np.mean((x <= np.nanmin(x) + 1e-9 * rng) | (x >= np.nanmax(x) - 1e-9 * rng)))
    flat = float(np.mean(np.abs(np.diff(xd)) < 1e-6 * (np.nanstd(xd) + 1e-30)))
    bad = (not np.isfinite(ac)) or ac < 0.90 or clip > 0.05 or flat > 0.5
    return {"std": float(np.nanstd(x)), "autocorr_1s": round(ac, 3) if np.isfinite(ac) else None,
            "clip_frac": round(clip, 3), "flat_frac": round(flat, 3), "BAD": bool(bad)}


def ecg_quality(x, fs):
    try:
        clean = nk.ecg_clean(np.asarray(x, float), sampling_rate=fs)
        _, info = nk.ecg_peaks(clean, sampling_rate=fs, correct_artifacts=True)
        pk = info["ECG_R_Peaks"]
        if len(pk) < 5:
            return {"hr": None, "n_beats": int(len(pk)), "rr_cv": None, "BAD": True}
        rr = np.diff(pk) / fs
        hr = 60.0 / np.median(rr)
        cv = float(np.std(rr) / (np.mean(rr) + 1e-9))
        bad = not (40 <= hr <= 180) or cv > 0.5
        return {"hr": round(float(hr), 1), "n_beats": int(len(pk)), "rr_cv": round(cv, 3), "BAD": bool(bad)}
    except Exception as exc:
        return {"hr": None, "error": str(exc)[:40], "BAD": True}


def main():
    out = {}
    for sub, sess in CHECK:
        edfs = sorted(RAW.glob(f"sub-{sub}/ses-{sess}/eeg/*task-nback*_eeg.edf"))
        if not edfs:
            print(f"sub-{sub} ses-{sess}: no edf"); continue
        raw = mne.io.read_raw_edf(str(edfs[0]), preload=False, verbose="ERROR")
        picks = [c for c in ["GSR1", "GSR2", "ECG1", "ECG2"] if c in raw.ch_names]
        raw.pick(picks).load_data(verbose="ERROR")
        fs = float(raw.info["sfreq"]); rec = f"sub-{sub}_ses-{sess}"
        q = {"GSR1": gsr_quality(raw.get_data(picks="GSR1")[0], fs) if "GSR1" in picks else None,
             "GSR2": gsr_quality(raw.get_data(picks="GSR2")[0], fs) if "GSR2" in picks else None,
             "ECG1": ecg_quality(raw.get_data(picks="ECG1")[0], fs) if "ECG1" in picks else None,
             "ECG2": ecg_quality(raw.get_data(picks="ECG2")[0], fs) if "ECG2" in picks else None}
        q["GSR_corrupt_BOTH"] = bool(q["GSR1"] and q["GSR2"] and q["GSR1"]["BAD"] and q["GSR2"]["BAD"])
        q["ECG_corrupt_BOTH"] = bool(q["ECG1"] and q["ECG2"] and q["ECG1"]["BAD"] and q["ECG2"]["BAD"])
        out[rec] = q
        print(f"{rec}: GSR1 {'BAD' if q['GSR1']['BAD'] else 'ok '} (ac={q['GSR1']['autocorr_1s']},"
              f"clip={q['GSR1']['clip_frac']}) GSR2 {'BAD' if q['GSR2']['BAD'] else 'ok '} "
              f"(ac={q['GSR2']['autocorr_1s']},clip={q['GSR2']['clip_frac']}) -> "
              f"{'GSR CORRUPT(both)' if q['GSR_corrupt_BOTH'] else 'gsr salvageable/ok'}")
        print(f"          ECG1 hr={q['ECG1']['hr']} {'BAD' if q['ECG1']['BAD'] else 'ok'}  "
              f"ECG2 hr={q['ECG2']['hr']} {'BAD' if q['ECG2']['BAD'] else 'ok'} -> "
              f"{'ECG CORRUPT(both)' if q['ECG_corrupt_BOTH'] else 'ecg salvageable/ok'}")
        # plot a 60 s window of all four
        fig, ax = plt.subplots(4, 1, figsize=(11, 7), sharex=True)
        seg = slice(int(60 * fs), int(120 * fs))
        for a, ch in zip(ax, ["GSR1", "GSR2", "ECG1", "ECG2"]):
            if ch in picks:
                a.plot(raw.get_data(picks=ch)[0][seg], lw=0.5); a.set_ylabel(ch)
        ax[0].set_title(f"{rec}  (60-120 s)"); fig.tight_layout()
        fig.savefig(HERE / f"_audit_{rec}.png", dpi=90); plt.close(fig)
    json.dump(out, open(HERE / "_gsr_ecg_audit.json", "w"), indent=1)
    print("\nsaved _gsr_ecg_audit.json + _audit_*.png")


if __name__ == "__main__":
    main()
