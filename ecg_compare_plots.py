"""ecg_compare_plots.py  (NEW - reads raw EDFs read-only, writes only PNGs)  2026-07-10

ECG-only comparison plot per recording so the two leads can be compared at a fair, readable scale.
Both ECG1 and ECG2 are drawn (a) over the whole recording with the first & last 10% TRIMMED (so onset/
offset jumps don't blow up the y-axis) and (b) zoomed to an 8 s mid-window at full sampling (QRS shape).
The two channels ALWAYS share EXACTLY the same y-limits (full panels share one range; zoom panels share
another), so amplitude/SNR are directly comparable. R-peak SNR (channel_quality_v2) is annotated; the
lead the v2 detector picks is marked. -> _ecg_compare/{label}.png. NON-DESTRUCTIVE.
"""
import re
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import mne
mne.set_log_level("ERROR")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import channel_quality_v2 as Q

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RAW = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
OUT = HERE / "_ecg_compare"
OUT.mkdir(exist_ok=True)
TRIM = 0.10          # drop first & last 10%
ZOOM_SEC = 8.0
DEC_HZ = 200.0
GREEN, GRAY = "#1a7f37", "#999999"


def label(sub, sess, task):
    return f"{'colors' if task=='color' else task}_{int(sub):02d}{sess}"


def common_ylim(*arrs, lo=0.3, hi=99.7, pad=0.10):
    both = np.concatenate([a[np.isfinite(a)] for a in arrs if a.size])
    a, b = np.percentile(both, [lo, hi])
    m = pad * (b - a + 1e-30)
    return a - m, b + m


def process(edf, idx, total):
    m = re.search(r"sub-(\d+)_ses-([ab])_task-([a-z]+)", edf.name)
    sub, sess, task = m.group(1), m.group(2), m.group(3)
    lab = label(sub, sess, task)
    raw = mne.io.read_raw_edf(str(edf), preload=False, verbose="ERROR")
    picks = [c for c in ["ECG1", "ECG2"] if c in raw.ch_names]
    if not picks:
        print(f"[{idx:3}/{total}] {lab}: no ECG"); return
    raw.pick(picks).load_data(verbose="ERROR")
    fs = float(raw.info["sfreq"])
    sig = {ch: raw.get_data(picks=ch)[0] if ch in picks else None for ch in ["ECG1", "ECG2"]}
    snr = {ch: Q.ecg_snr(sig[ch], fs) if sig[ch] is not None else float("nan") for ch in sig}
    ebest = Q.choose_ecg(snr["ECG1"], snr["ECG2"])

    n = max(len(v) for v in sig.values() if v is not None)
    a, b = int(TRIM * n), int((1 - TRIM) * n)
    step = max(1, int(round(fs / DEC_HZ)))
    full, tful = {}, {}
    for ch, x in sig.items():
        if x is None:
            continue
        xt = x[a:b]
        full[ch] = xt[::step]
        tful[ch] = a / fs + np.arange(full[ch].size) * step / fs
    ylf = common_ylim(*full.values())

    z0 = a + (b - a) // 2                       # 8 s window from the middle of the trimmed signal
    w = int(ZOOM_SEC * fs)
    zoom, tz = {}, {}
    for ch, x in sig.items():
        if x is None:
            continue
        zoom[ch] = x[z0:z0 + w]
        tz[ch] = z0 / fs + np.arange(zoom[ch].size) / fs
    ylz = common_ylim(*zoom.values(), lo=0.2, hi=99.8)

    fig, ax = plt.subplots(4, 1, figsize=(14, 9))
    rows = [("ECG1", full, tful, ylf, "full (10% edges trimmed)"),
            ("ECG2", full, tful, ylf, "full (10% edges trimmed)"),
            ("ECG1", zoom, tz, ylz, f"{ZOOM_SEC:.0f} s zoom (full sampling)"),
            ("ECG2", zoom, tz, ylz, f"{ZOOM_SEC:.0f} s zoom (full sampling)")]
    for axi, (ch, data, tt, yl, note) in zip(ax, rows):
        chosen = ch == ebest
        col = GREEN if chosen else GRAY
        if ch in data:
            axi.plot(tt[ch], data[ch], lw=0.5, color=col)
            axi.set_ylim(yl)
        s = f"{snr[ch]:.1f}" if np.isfinite(snr[ch]) else "n/a"
        axi.set_ylabel(f"{ch}{'  <- CHOSEN' if chosen else ''}", color=col,
                       fontweight="bold" if chosen else "normal")
        axi.text(0.005, 0.95, f"R-peak SNR = {s}   [{note}]", transform=axi.transAxes,
                 ha="left", va="top", fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))
    ax[-1].set_xlabel("time (s)")
    fig.suptitle(f"{lab}   ({edf.name})\nECG1 vs ECG2 (shared y-axis)   ->  chosen: {ebest} "
                 f"(SNR {snr['ECG1']:.1f} vs {snr['ECG2']:.1f})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / f"{lab}.png", dpi=95)
    plt.close(fig)
    print(f"[{idx:3}/{total}] {lab:14} SNR {snr['ECG1']:.1f}/{snr['ECG2']:.1f} -> {ebest}")


def main():
    edfs = sorted(RAW.glob("sub-*/ses-*/eeg/*task-*_eeg.edf"))
    print(f"{len(edfs)} raw recordings -> {OUT}")
    for i, f in enumerate(edfs, 1):
        try:
            process(f, i, len(edfs))
        except Exception as exc:
            print(f"[{i:3}/{len(edfs)}] {f.name} FAILED: {exc}")
    print(f"\nsaved {len(list(OUT.glob('*.png')))} PNGs in {OUT}")


if __name__ == "__main__":
    main()
