"""channel_plots_v2.py  (NEW - reads raw EDFs read-only, writes only PNGs)  2026-07-10

Per-RECORDING 4-panel plot (GSR1/GSR2/ECG1/ECG2, whole recording, decimated) annotated with the
IMPROVED v2 detector (channel_quality_v2): GSR by amplitude-band + onset-trimmed autocorr with a
per-channel STATUS (ok / rescale / dead / oscillatory); ECG lead by R-peak SNR. The chosen channel is
coloured (green=ok, orange=rescale gain-error, red=corrupt) with '<- CHOSEN'; others gray. The shaded
band is the onset skipped before GSR scoring. Reads _channel_gsr_rescale_v2.json for the rescale gain.
-> _channel_plots_v2/{label}.png. NON-DESTRUCTIVE.
"""
import re
import json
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
OUT = HERE / "_channel_plots_v2"
OUT.mkdir(exist_ok=True)
RESCALE = json.load(open(HERE / "_channel_gsr_rescale_v2.json")) if (HERE / "_channel_gsr_rescale_v2.json").exists() else {}
GSR_HZ, ECG_HZ = 20.0, 125.0
COL = {"ok": "#1a7f37", "rescale": "#d68910", "dead": "#c0392b", "oscillatory": "#c0392b"}
GRAY = "#999999"


def label(sub, sess, task):
    return f"{'colors' if task=='color' else task}_{int(sub):02d}{sess}"


def decimate(x, fs, hz):
    step = max(1, int(round(fs / hz)))
    xd = np.asarray(x, float)[::step]
    return np.arange(xd.size) * step / fs, xd


def gsr_panel(ax, ch, x, fs, chosen, gain):
    if x is None:
        ax.text(0.5, 0.5, f"{ch}: not recorded", transform=ax.transAxes, ha="center", va="center",
                color=GRAY); ax.set_ylabel(ch); ax.set_yticks([]); return
    status, rng, ac = Q.gsr_status(x, fs)
    t, xd = decimate(x, fs, GSR_HZ)
    col = COL[status] if chosen else GRAY
    ax.plot(t, xd, lw=0.6, color=col)
    ax.axvspan(0, min(Q.GSR_TRIM_SEC, t[-1] if t.size else Q.GSR_TRIM_SEC), color="0.85", alpha=0.35, zorder=0)
    tag = "  <- CHOSEN" + (f"  (rescale x{gain:.2g})" if (chosen and status == "rescale") else "") if chosen else ""
    ax.set_ylabel(f"{ch}{tag}", color=col, fontweight="bold" if chosen else "normal", fontsize=10)
    acs = f"{ac:+.2f}" if np.isfinite(ac) else "n/a"
    ax.text(0.005, 0.96, f"range={rng:.2e} S | trimmed-ac={acs} -> {status.upper()}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))


def ecg_panel(ax, ch, x, fs, chosen):
    if x is None:
        ax.text(0.5, 0.5, f"{ch}: not recorded", transform=ax.transAxes, ha="center", va="center",
                color=GRAY); ax.set_ylabel(ch); ax.set_yticks([]); return
    snr = Q.ecg_snr(x, fs)
    t, xd = decimate(x, fs, ECG_HZ)
    col = "#1a7f37" if chosen else GRAY
    ax.plot(t, xd, lw=0.6, color=col)
    ax.set_ylabel(f"{ch}{'  <- CHOSEN' if chosen else ''}", color=col,
                  fontweight="bold" if chosen else "normal", fontsize=10)
    s = f"{snr:.1f}" if np.isfinite(snr) else "n/a"
    ax.text(0.005, 0.96, f"R-peak SNR = {s}", transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))


def process(edf, idx, total):
    m = re.search(r"sub-(\d+)_ses-([ab])_task-([a-z]+)", edf.name)
    sub, sess, task = m.group(1), m.group(2), m.group(3)
    lab = label(sub, sess, task)
    raw = mne.io.read_raw_edf(str(edf), preload=False, verbose="ERROR")
    picks = [c for c in ["GSR1", "GSR2", "ECG1", "ECG2"] if c in raw.ch_names]
    raw.pick(picks).load_data(verbose="ERROR")
    fs = float(raw.info["sfreq"])

    def dat(ch):
        return raw.get_data(picks=ch)[0] if ch in picks else None
    g1, g2 = Q.gsr_quality(dat("GSR1"), fs), Q.gsr_quality(dat("GSR2"), fs)
    e1, e2 = Q.ecg_snr(dat("ECG1"), fs), Q.ecg_snr(dat("ECG2"), fs)
    gbest = "GSR1" if g1 >= g2 else "GSR2"
    ebest = Q.choose_ecg(e1, e2)
    gstat = Q.gsr_status(dat(gbest), fs)[0] if gbest in picks else "dead"
    gain = RESCALE.get(lab, {}).get("gain", 1.0)

    fig, ax = plt.subplots(4, 1, figsize=(14, 8.5), sharex=True)
    gsr_panel(ax[0], "GSR1", dat("GSR1"), fs, gbest == "GSR1", gain)
    gsr_panel(ax[1], "GSR2", dat("GSR2"), fs, gbest == "GSR2", gain)
    ecg_panel(ax[2], "ECG1", dat("ECG1"), fs, ebest == "ECG1")
    ecg_panel(ax[3], "ECG2", dat("ECG2"), fs, ebest == "ECG2")
    ax[-1].set_xlabel("time (s)   |   shaded = first 45 s skipped before GSR scoring")
    gtag = f"GSR -> {gbest} [{gstat}]" + (f" gain x{gain:.2g}" if gstat == "rescale" else "")
    fig.suptitle(f"{lab}   ({edf.name})\nv2 detector:  {gtag}    |    ECG -> {ebest} (by R-peak SNR)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT / f"{lab}.png", dpi=95)
    plt.close(fig)
    print(f"[{idx:3}/{total}] {lab:14} {gtag:34} | ECG -> {ebest}")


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
