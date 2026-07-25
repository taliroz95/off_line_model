"""physio_events_before_vs_after.py  (NON-DESTRUCTIVE)
Visualize detected physiological events when detection is done BEFORE window extraction (over the whole
recording, then windows are just labels) vs AFTER extraction (independently inside each isolated 8 s
window). One figure per task (colour, n-back, rotation, switch), sub-005 ses-a, over ~5 consecutive 8 s
windows of one block. Panels: ECG R-peaks, EDA phasic + SCR peaks, respiration breaths.
  green o  = event detected BEFORE extraction (whole recording)
  red x    = event detected AFTER extraction (isolated 8 s window)
Windows shaded; solid vertical lines = window seams. -> _physio_events_before_vs_after/*.png
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import neurokit2 as nk
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
FIFROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_15072026")
WIN = HERE / "_winsweep_10072026"
OUT = HERE / "_physio_events_before_vs_after"; OUT.mkdir(exist_ok=True)
WSEC = 8.0
SUB, SES = "sub-005", "ses-a"
# (bids task name in FIF, winsweep label prefix, display)
TASKS = [("color", "colors", "colour"), ("nback", "nback", "n-back"),
         ("rotation", "rotation", "rotation"), ("switch", "switch", "switch")]
GREEN, RED = "#2CA02C", "#D62728"


def _c(raw, name):
    return np.asarray(raw.get_data(picks=[name]).squeeze(), float) if name in raw.ch_names else None


def pick_windows(wdf, fs, n=5):
    """5 consecutive 8 s windows from the block that has the most windows (contiguous, mid-recording)."""
    counts = wdf.groupby("block").size()
    blk = counts.idxmax()
    sub = wdf[wdf["block"] == blk].sort_values("t_start")
    sub = sub.iloc[: n]
    starts = [int(round(t * fs)) for t in sub["t_start"]]
    return [(s, s + int(round(WSEC * fs))) for s in starts], int(blk), sub["y"].iloc[0]


def rpeaks(sig, fs):
    _, info = nk.ecg_peaks(sig, sampling_rate=fs, correct_artifacts=True)
    return np.asarray(info.get("ECG_R_Peaks", []), int)


def scr_peaks(phasic, fs):
    try:
        _, p = nk.eda_peaks(phasic, sampling_rate=fs); return np.asarray(p.get("SCR_Peaks", []), int)
    except Exception:
        return np.array([], int)


def rsp_peaks(sig, fs):
    try:
        _, info = nk.rsp_process(sig, sampling_rate=fs); return np.asarray(info.get("RSP_Peaks", []), int)
    except Exception:
        return np.array([], int)


def in_span(ev, s0, s1):
    ev = np.asarray(ev, int); return ev[(ev >= s0) & (ev < s1)]


def mark(ax, ev_samples, sig, fs, color, marker, yoff, label):
    if len(ev_samples):
        ax.scatter(ev_samples / fs, sig[ev_samples] + yoff, c=color, marker=marker, s=55,
                   zorder=5, label=label, edgecolor="k", linewidth=0.4)


def plot_task(task_bids, task_ws, disp):
    fifs = glob.glob(str(FIFROOT / SUB / SES / "eeg" / f"*task-{task_bids}*_desc-preprocessed_eeg.fif"))
    label = f"{task_ws}_{int(SUB.split('-')[1]):02d}{SES.split('-')[1]}"
    wcsv = WIN / f"{label}_w8.csv"
    if not fifs or not wcsv.exists():
        print(f"  {disp}: missing"); return
    raw = mne.io.read_raw_fif(fifs[0], preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    wins, blk, y = pick_windows(pd.read_csv(wcsv), fs)
    s0, s1 = wins[0][0], wins[-1][1]
    t = np.arange(s0, s1) / fs
    ecg = _c(raw, "ECG_clean"); phasic_w = _c(raw, "EDA_phasic"); eda_clean = _c(raw, "EDA_clean")
    rsp = _c(raw, "RSP_clean")

    # BEFORE extraction: whole-recording detections (restricted to the span for display)
    rp_before = in_span(rpeaks(ecg, fs), s0, s1)
    scr_before = in_span(scr_peaks(phasic_w, fs), s0, s1)
    br_before = in_span(rsp_peaks(rsp, fs), s0, s1)

    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
    cond = "Easy" if y == 0 else "High"
    fig.suptitle(f"{disp}  -  {SUB} {SES}  block {blk} ({cond})  -  detected physio events BEFORE vs AFTER "
                 f"window extraction\ngreen o = whole-recording (before);  red x = isolated 8 s window (after)",
                 fontsize=13, fontweight="bold")

    # shade windows + seams (all panels)
    for ax in axes:
        for k, (ws, we) in enumerate(wins):
            ax.axvspan(ws / fs, we / fs, color=("0.90" if k % 2 == 0 else "0.97"), zorder=0)
            ax.axvline(ws / fs, color="0.4", lw=1.1, zorder=1)
        ax.axvline(wins[-1][1] / fs, color="0.4", lw=1.1, zorder=1)

    # ---- ECG ----
    ax = axes[0]; ax.plot(t, ecg[s0:s1], color="0.55", lw=0.8, zorder=2)
    mark(ax, rp_before, ecg, fs, GREEN, "o", 0, "before (whole)")
    for ws, we in wins:
        rp = rpeaks(ecg[ws:we], fs) + ws
        mark(ax, in_span(rp, s0, s1), ecg, fs, RED, "x", 0, None)
    ax.set_ylabel("ECG_clean"); ax.set_title("ECG: R-peaks", fontsize=10, loc="left")
    ax.legend(loc="upper right", fontsize=8)

    # ---- EDA ----
    ax = axes[1]; ax.plot(t, phasic_w[s0:s1], color="0.55", lw=1.0, zorder=2, label="whole-recording phasic")
    mark(ax, scr_before, phasic_w, fs, GREEN, "o", 0, "before (whole)")
    for ws, we in wins:
        ph_iso = nk.eda_phasic(eda_clean[ws:we], sampling_rate=fs)["EDA_Phasic"].to_numpy()
        ax.plot(np.arange(ws, we) / fs, ph_iso, color=RED, lw=0.8, ls="--", alpha=0.8, zorder=3)
        sp = scr_peaks(ph_iso, fs)
        if len(sp):
            ax.scatter((ws + sp) / fs, ph_iso[sp], c=RED, marker="x", s=55, zorder=5,
                       edgecolor="k", linewidth=0.4)
    ax.plot([], [], color=RED, ls="--", label="isolated 8 s phasic")
    ax.scatter([], [], c=RED, marker="x", label="after (isolated)")
    ax.set_ylabel("EDA phasic"); ax.set_title("EDA: phasic decomposition + SCR peaks", fontsize=10, loc="left")
    ax.legend(loc="upper right", fontsize=8)

    # ---- Respiration ----
    ax = axes[2]; ax.plot(t, rsp[s0:s1], color="0.55", lw=0.9, zorder=2)
    mark(ax, br_before, rsp, fs, GREEN, "o", 0, "before (whole)")
    n_iso = 0
    for ws, we in wins:
        bp = rsp_peaks(rsp[ws:we], fs) + ws; bp = in_span(bp, s0, s1)
        n_iso += len(bp)
        mark(ax, bp, rsp, fs, RED, "x", 0, None)
    ax.set_ylabel("RSP_clean"); ax.set_xlabel("time (s)")
    ax.set_title(f"Respiration: breaths  (isolated-8s detected {n_iso} breaths total across the 5 windows)",
                 fontsize=10, loc="left")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUT / f"events_{task_ws}_{SUB}_{SES}.png"
    fig.savefig(out, dpi=145); plt.close(fig)
    print(f"  {disp}: block {blk} ({cond}); before R/SCR/breath = {len(rp_before)}/{len(scr_before)}/{len(br_before)} -> {out.name}")


def main():
    print(f"before-vs-after physio events ({SUB} {SES}, 5 windows/block):")
    for tb, tw, disp in TASKS:
        plot_task(tb, tw, disp)
    print(f"\nsaved to {OUT.name}/")


if __name__ == "__main__":
    main()
