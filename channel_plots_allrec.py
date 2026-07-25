"""channel_plots_allrec.py  (NEW FILE - reads raw EDFs read-only, writes only PNGs)

Per-RECORDING diagnostic plot of BOTH GSR channels (GSR1, GSR2) and BOTH ECG channels (ECG1, ECG2)
for ALL raw recordings, so the fixed channel detector's choice can be eyeballed (validate/tune the
GSR 'corrupt' threshold before trusting the mask). For each recording it draws a 4-panel figure
(GSR1/GSR2/ECG1/ECG2, whole recording, decimated for fast rendering) and MARKS which channel the
fixed detector chose (green + '<- CHOSEN'); the non-chosen channel is gray. Each panel is annotated
with that channel's detector score (GSR = 5 s-lag autocorr - 2*clip, threshold GSR_USABLE_THRESH;
ECG = 1 - RR coefficient-of-variation), and the first-120 s window the score is actually computed on
(the _qc_window cap) is shaded. Scores/choice/corrupt flags are READ from _channel_audit_allrec.json
so the plot annotation matches the mask EXACTLY (falls back to recomputing with the fixed detector if a
label is missing). -> _channel_plots/{label}.png  (one per recording). NON-DESTRUCTIVE.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import preprocessing_chanfix_25062026 as PC   # the COPY with the FIXED detector

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RAW = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
OUT = HERE / "_channel_plots"
OUT.mkdir(exist_ok=True)
AUDIT = json.load(open(HERE / "_channel_audit_allrec.json")) if (HERE / "_channel_audit_allrec.json").exists() else {}
GSR_TH = getattr(PC, "GSR_USABLE_THRESH", 0.60)
ECG_TH = getattr(PC, "ECG_USABLE_THRESH", 0.0)
QC_SEC = 120.0                       # _qc_window cap: the score is computed on the first 120 s
GSR_HZ, ECG_HZ = 20.0, 125.0         # decimation targets for rendering only
GREEN, GRAY, RED = "#1a7f37", "#999999", "#c0392b"


def label(sub, sess, task):
    tk = "colors" if task == "color" else task
    return f"{tk}_{int(sub):02d}{sess}"


def score(ch, kind, raw, picks):
    """Detector score for one channel, matching channel_audit_allrec.py (full channel; _qc_window caps)."""
    if ch not in picks:
        return None
    x = raw.get_data(picks=ch)[0]
    fs = float(raw.info["sfreq"])
    s = PC._nk_gsr_quality(x, fs) if kind == "gsr" else PC._nk_ecg_quality(x, fs)
    return float(s) if np.isfinite(s) else None


def decimate(x, fs, target_hz):
    step = max(1, int(round(fs / target_hz)))
    xd = np.asarray(x, float)[::step]
    t = np.arange(xd.size) * step / fs
    return t, xd


def draw_panel(ax, ch, x, fs, kind, chosen, corrupt, sc, thr):
    if x is None:
        ax.text(0.5, 0.5, f"{ch}: not recorded", transform=ax.transAxes, ha="center",
                va="center", color=GRAY, fontsize=11)
        ax.set_ylabel(ch); ax.set_yticks([]); return
    t, xd = decimate(x, fs, GSR_HZ if kind == "gsr" else ECG_HZ)
    dur = xd.size and t[-1]
    col = (RED if (chosen and corrupt) else GREEN) if chosen else GRAY
    ax.plot(t, xd, lw=0.6, color=col)
    ax.axvspan(0, min(QC_SEC, dur or QC_SEC), color="0.85", alpha=0.35, zorder=0)  # scored window
    tag = "  <- CHOSEN" + (" (corrupt)" if corrupt else "") if chosen else ""
    ax.set_ylabel(f"{ch}{tag}", color=col, fontweight="bold" if chosen else "normal", fontsize=10)
    if sc is None:
        txt = "score: n/a (no plausible signal)"
    elif kind == "gsr":
        verdict = "USABLE" if sc >= thr else "unusable"
        txt = f"GSR smoothness = {sc:.3f}  (thr {thr:.2f} -> {verdict})"
    else:
        verdict = "USABLE" if sc > thr else "unusable"
        txt = f"ECG HR-regularity = {sc:.3f}  ({verdict})"
    ax.text(0.005, 0.96, txt, transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))


def process(edf, idx, total):
    m = re.search(r"sub-(\d+)_ses-([ab])_task-([a-z]+)", edf.name)
    if not m:
        return
    sub, sess, task = m.group(1), m.group(2), m.group(3)
    lab = label(sub, sess, task)
    raw = mne.io.read_raw_edf(str(edf), preload=False, verbose="ERROR")
    picks = [c for c in ["GSR1", "GSR2", "ECG1", "ECG2"] if c in raw.ch_names]
    raw.pick(picks).load_data(verbose="ERROR")
    fs = float(raw.info["sfreq"])

    a = AUDIT.get(lab, {})
    gbest = a.get("gsr_best") or ("GSR1" if (score("GSR1", "gsr", raw, picks) or -9) >=
                                  (score("GSR2", "gsr", raw, picks) or -9) else "GSR2")
    ebest = a.get("ecg_best") or ("ECG1" if (score("ECG1", "ecg", raw, picks) or -9) >=
                                  (score("ECG2", "ecg", raw, picks) or -9) else "ECG2")
    gcorrupt = bool(a.get("gsr_corrupt", False))
    ecorrupt = bool(a.get("ecg_corrupt", False))
    sc = {"GSR1": a.get("gsr1"), "GSR2": a.get("gsr2"), "ECG1": a.get("ecg1"), "ECG2": a.get("ecg2")}
    for ch, kind in [("GSR1", "gsr"), ("GSR2", "gsr"), ("ECG1", "ecg"), ("ECG2", "ecg")]:
        if sc[ch] is None and ch in picks:
            sc[ch] = score(ch, kind, raw, picks)

    fig, ax = plt.subplots(4, 1, figsize=(14, 8.5), sharex=True)
    order = [("GSR1", "gsr", gbest, gcorrupt, GSR_TH), ("GSR2", "gsr", gbest, gcorrupt, GSR_TH),
             ("ECG1", "ecg", ebest, ecorrupt, ECG_TH), ("ECG2", "ecg", ebest, ecorrupt, ECG_TH)]
    for axi, (ch, kind, best, corr, thr) in zip(ax, order):
        x = raw.get_data(picks=ch)[0] if ch in picks else None
        draw_panel(axi, ch, x, fs, kind, chosen=(ch == best), corrupt=corr, sc=sc[ch], thr=thr)
    ax[-1].set_xlabel("time (s)   |   shaded = first 120 s the detector score is computed on")
    gtag = f"GSR -> {gbest}" + ("  CORRUPT(both bad)" if gcorrupt else "  ok")
    etag = f"ECG -> {ebest}" + ("  CORRUPT(both bad)" if ecorrupt else "  ok")
    fig.suptitle(f"{lab}   ({edf.name})\nfixed detector:  {gtag}    |    {etag}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT / f"{lab}.png", dpi=95)
    plt.close(fig)
    print(f"[{idx:3}/{total}] {lab:14} {gtag:28} | {etag}")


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
