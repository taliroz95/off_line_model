"""gsr012a_upscale.py  (NEW - reads raw EDFs read-only, writes one PNG)  2026-07-10

Diagnostic: is the tiny sub-012 ses-a GSR1 real (low-amplitude) skin conductance, or dead/quantized
noise? Plots GSR1 for sub-012 all tasks x both sessions, each edge-trimmed (10%) and AUTOSCALED to its
own range (= upscaled view), so ses-a (tiny ~1e-8) and ses-b (small-but-usable ~3e-7) can be compared
as SHAPES. Annotates robust range, onset-trimmed 5 s autocorr, and a QUANTIZATION check (number of
distinct sample values + smallest step) - a signal near the ADC floor shows few levels / staircase.
-> _gsr012_upscale.png. NON-DESTRUCTIVE.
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

RAW = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_gsr012_upscale.png")
TASKS = ["color", "nback", "rotation", "switch"]
SESS = ["a", "b"]
TRIM = 0.10


def quant(x):
    """(#distinct values, smallest positive step) on the trimmed signal - staircase => quantized."""
    u = np.unique(x[np.isfinite(x)])
    d = np.diff(u)
    d = d[d > 0]
    return int(u.size), (float(d.min()) if d.size else np.nan)


def main():
    fig, axes = plt.subplots(len(TASKS), len(SESS), figsize=(15, 10))
    for ti, task in enumerate(TASKS):
        for si, sess in enumerate(SESS):
            ax = axes[ti, si]
            fs_ = sorted(RAW.glob(f"sub-012/ses-{sess}/eeg/*task-{task}*_eeg.edf"))
            if not fs_:
                ax.set_axis_off(); continue
            raw = mne.io.read_raw_edf(str(fs_[0]), preload=False, verbose="ERROR")
            if "GSR1" not in raw.ch_names:
                ax.set_axis_off(); continue
            raw.pick(["GSR1"]).load_data(verbose="ERROR")
            fs = float(raw.info["sfreq"])
            x = raw.get_data(picks="GSR1")[0]
            n = x.size
            xt = x[int(TRIM * n):int((1 - TRIM) * n)]
            t = int(TRIM * n) / fs + np.arange(xt.size) / fs
            status, rng, ac = Q.gsr_status(x, fs)
            nu, step = quant(xt)
            col = {"ok": "#1a7f37", "rescale": "#d68910", "dead": "#c0392b",
                   "oscillatory": "#c0392b"}[status]
            ax.plot(t[::30], xt[::30], lw=0.6, color=col)               # autoscaled y = "upscaled"
            ax.set_title(f"sub-012 ses-{sess} {task}   [{status}]", color=col, fontsize=10,
                         fontweight="bold")
            ax.text(0.01, 0.97,
                    f"range={rng:.2e} S | ac={ac:+.2f}\ndistinct levels={nu} | step={step:.2e}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))
            ax.set_ylabel("GSR1 (S)")
            print(f"sub-012 ses-{sess} {task:9} [{status:11}] range={rng:.2e} ac={ac:+.2f} "
                  f"levels={nu} step={step:.2e}")
    axes[-1, 0].set_xlabel("time (s)"); axes[-1, 1].set_xlabel("time (s)")
    fig.suptitle("sub-012 GSR1 upscaled (each panel autoscaled to its own range, 10% edges trimmed)\n"
                 "ses-a is tiny-amplitude; is it real GSR shape (SCRs + tonic drift) or quantized noise?",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT, dpi=110)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
