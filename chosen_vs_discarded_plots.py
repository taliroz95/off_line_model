"""chosen_vs_discarded_plots.py  (STANDALONE - no import of other project scripts)  2026-07-10

Per-recording plot of the CHOSEN vs THROWN-AWAY channel for GSR and ECG, using the validated
metric-based selection (inlined here so this script stands alone). Layout, per recording:
  - GSR1 vs GSR2 over a 2-MINUTE window (after the onset), on an IDENTICAL y-axis (so the discarded
    dead/noise channel is visibly tiny next to the real one).
  - ECG1 vs ECG2 over a 2-SECOND window, on an IDENTICAL y-axis (so R-peak amplitude is comparable).
The chosen channel is green (+ '<- CHOSEN'), the discarded one gray. GSR annotated with range/status/
autocorr; ECG with isoelectric-baseline SNR. -> _chosen_vs_discarded/{label}.png. NON-DESTRUCTIVE.
"""
import re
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

RAW = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_chosen_vs_discarded")
OUT.mkdir(exist_ok=True)
GSR_WIN_MIN, ECG_WIN_SEC_PLOT = 2.0, 2.0            # zoom windows for the plot
GREEN, GRAY = "#1a7f37", "#999999"
ORANGE, RED = "#d68910", "#c0392b"

# ---- inlined metric-based detector (same as preprocessing_10072026 / channel_quality_v2) ----------
GSR_MIN_RANGE, GSR_MAX_RANGE, GSR_DEAD_RANGE = 1e-7, 1e-3, 5e-9
GSR_AC_THRESH, GSR_TRIM_SEC, GSR_WIN_SEC = 0.20, 45.0, 180.0
ECG_WIN_SEC, ECG_TIE_MARGIN = 180.0, 0.10


def gsr_range(sig):
    x = np.asarray(sig, float); x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    p5, p95 = np.percentile(x, [5, 95]); return float(p95 - p5)


def gsr_ac_trim(sig, sfreq):
    x = np.asarray(sig, float)
    a = int(GSR_TRIM_SEC * sfreq); b = min(x.size, a + int(GSR_WIN_SEC * sfreq))
    seg = x[a:b]; seg = seg[np.isfinite(seg)]
    if seg.size < int(30 * sfreq):
        seg = x[np.isfinite(x)]
    step = max(1, int(sfreq // 20)); xd = seg[::step]
    lag = max(1, int(round(5.0 * sfreq / step)))
    if len(xd) <= lag + 2 or np.std(xd) == 0:
        return np.nan
    return float(np.corrcoef(xd[:-lag], xd[lag:])[0, 1])


def gsr_status(sig, sfreq):
    rng = gsr_range(sig); ac = gsr_ac_trim(sig, sfreq)
    smooth = np.isfinite(ac) and ac >= GSR_AC_THRESH
    if not np.isfinite(rng) or rng < GSR_DEAD_RANGE:
        return "dead", rng, ac
    if not smooth:
        return "oscillatory", rng, ac
    if GSR_MIN_RANGE <= rng <= GSR_MAX_RANGE:
        return "ok", rng, ac
    return "rescale", rng, ac


def gsr_quality(sig, sfreq):
    status, rng, ac = gsr_status(sig, sfreq)
    return float(ac) if status in ("ok", "rescale") and np.isfinite(ac) else float("-inf")


def ecg_snr(sig, sfreq):
    try:
        x = np.asarray(sig, float)[: int(ECG_WIN_SEC * float(sfreq))]
        clean = nk.ecg_clean(x, sampling_rate=float(sfreq))
        _, info = nk.ecg_peaks(clean, sampling_rate=float(sfreq), correct_artifacts=True)
        pk = np.asarray(info.get("ECG_R_Peaks", []), int); pk = pk[(pk >= 0) & (pk < clean.size)]
        if pk.size < 5:
            return float("-inf")
        hr = 60.0 / np.median(np.diff(pk) / float(sfreq))
        if not (40.0 <= hr <= 180.0):
            return float("-inf")
        iso = [np.std(clean[a + int(0.35 * (b - a)): a + int(0.60 * (b - a))])
               for a, b in zip(pk[:-1], pk[1:]) if b - a > 3]
        noise = float(np.median(iso)) if iso else np.nan
        return float(np.median(np.abs(clean[pk])) / noise) if np.isfinite(noise) and noise > 0 else float("-inf")
    except Exception:
        return float("-inf")


def choose_ecg(s1, s2):
    s1 = s1 if np.isfinite(s1) else -np.inf
    s2 = s2 if np.isfinite(s2) else -np.inf
    return "ECG2" if s2 > (1.0 + ECG_TIE_MARGIN) * s1 else "ECG1"
# ---------------------------------------------------------------------------------------------------


def label(sub, sess, task):
    return f"{'colors' if task=='color' else task}_{int(sub):02d}{sess}"


def gsr_window(x, fs):
    """2-minute window starting after the onset trim (fallback: from start if too short)."""
    a = int(GSR_TRIM_SEC * fs); b = a + int(GSR_WIN_MIN * 60 * fs)
    if b > x.size:
        a, b = 0, min(x.size, int(GSR_WIN_MIN * 60 * fs))
    return a, b


def process(edf, idx, total):
    m = re.search(r"sub-(\d+)_ses-([ab])_task-([a-z]+)", edf.name)
    sub, sess, task = m.group(1), m.group(2), m.group(3)
    lab = label(sub, sess, task)
    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose="ERROR")
    picks = [c for c in ["GSR1", "GSR2", "ECG1", "ECG2"] if c in raw.ch_names]
    fs = float(raw.info["sfreq"])

    def dat(ch):
        return raw.get_data(picks=ch)[0] if ch in picks else None
    g1, g2 = gsr_quality(dat("GSR1"), fs), gsr_quality(dat("GSR2"), fs)
    gbest = "GSR1" if g1 >= g2 else "GSR2"
    gstat = gsr_status(dat(gbest), fs)[0] if gbest in picks else "dead"
    e1, e2 = ecg_snr(dat("ECG1"), fs), ecg_snr(dat("ECG2"), fs)
    ebest = choose_ecg(e1, e2)

    fig, ax = plt.subplots(4, 1, figsize=(14, 9))
    # --- GSR: 2-min window, GSR1 & GSR2 share identical y-limits ---
    xg = dat("GSR1") if dat("GSR1") is not None else dat("GSR2")
    a, b = gsr_window(xg, fs)
    tg = np.arange(b - a) / fs
    gdata = {ch: dat(ch)[a:b] for ch in ["GSR1", "GSR2"] if dat(ch) is not None}
    gall = np.concatenate(list(gdata.values()))
    glo, ghi = np.nanmin(gall), np.nanmax(gall); gpad = 0.05 * (ghi - glo + 1e-30)
    for axi, ch in zip(ax[:2], ["GSR1", "GSR2"]):
        chosen = ch == gbest
        col = {"ok": GREEN, "rescale": ORANGE, "dead": RED, "oscillatory": RED}[gstat] if chosen else GRAY
        if ch in gdata:
            axi.plot(tg, gdata[ch], lw=0.7, color=col)
        axi.set_ylim(glo - gpad, ghi + gpad)            # identical y for GSR1 & GSR2
        st, rng, acv = gsr_status(dat(ch), fs) if ch in gdata else ("n/a", np.nan, np.nan)
        acs = f"{acv:+.2f}" if np.isfinite(acv) else "n/a"
        tag = ("  <- CHOSEN" + (f" [{gstat}]" if gstat != "ok" else "")) if chosen else "  (discarded)"
        axi.set_ylabel(f"{ch}{tag}", color=col, fontweight="bold" if chosen else "normal", fontsize=10)
        axi.text(0.005, 0.95, f"range={rng:.2e} S | trimmed-ac={acs} -> {st.upper()}",
                 transform=axi.transAxes, ha="left", va="top", fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))
    ax[1].set_xlabel(f"time (s)   -   GSR {GSR_WIN_MIN:.0f}-min window (after {GSR_TRIM_SEC:.0f} s onset), identical y-axis")

    # --- ECG: 2-s window, neurokit-CLEANED for a crisp QRS view; ECG1 & ECG2 share identical y ---
    xe = dat("ECG1") if dat("ECG1") is not None else dat("ECG2")
    pad = int(5 * fs)
    ea = int(xe.size * 0.5); eb = ea + int(ECG_WIN_SEC_PLOT * fs)
    te = np.arange(eb - ea) / fs
    edata = {}
    for ch in ["ECG1", "ECG2"]:
        if dat(ch) is None:
            continue
        s0 = max(0, ea - pad)
        seg = dat(ch)[s0:eb + pad]
        try:
            cl = nk.ecg_clean(seg, sampling_rate=fs)
        except Exception:
            cl = seg
        off = ea - s0
        edata[ch] = cl[off:off + (eb - ea)]
    eall = np.concatenate(list(edata.values()))
    elo, ehi = np.nanmin(eall), np.nanmax(eall); epad = 0.08 * (ehi - elo + 1e-30)
    snr = {"ECG1": e1, "ECG2": e2}
    for axi, ch in zip(ax[2:], ["ECG1", "ECG2"]):
        chosen = ch == ebest
        col = GREEN if chosen else GRAY
        if ch in edata:
            axi.plot(te, edata[ch], lw=0.9, color=col)
        axi.set_ylim(elo - epad, ehi + epad)            # identical y for ECG1 & ECG2
        s = f"{snr[ch]:.1f}" if np.isfinite(snr[ch]) else "n/a"
        tag = "  <- CHOSEN" if chosen else "  (discarded)"
        axi.set_ylabel(f"{ch}{tag}", color=col, fontweight="bold" if chosen else "normal", fontsize=10)
        axi.text(0.005, 0.95, f"isoelectric R-peak SNR = {s}", transform=axi.transAxes, ha="left",
                 va="top", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))
    ax[3].set_xlabel(f"time (s)   -   ECG {ECG_WIN_SEC_PLOT:.0f}-s window (mid-recording, neurokit-cleaned), identical y-axis")

    gt = f"GSR -> {gbest} [{gstat}]"
    fig.suptitle(f"{lab}   ({edf.name})\nchosen vs discarded:  {gt}    |    ECG -> {ebest} (isoelectric SNR)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT / f"{lab}.png", dpi=95)
    plt.close(fig)
    print(f"[{idx:3}/{total}] {lab:14} {gt:24} | ECG -> {ebest}")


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
