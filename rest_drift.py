"""rest_drift.py  (NEW FILE - modifies nothing)

Does the fronto-central low-beta / posterior alpha DRIFT during the ~30 s RESTING baseline, per task?
If a consistent rest drift existed and matched the task drift, it could be measured causally (from
rest) and subtracted without needing future task data. For each baseline FIF: 3 s / 1 s sliding
low-beta (FC1/FCz/FC2/C1/Cz/C2, 13-20 Hz) and alpha (Pz/P3/P4/POz/Oz/O1/O2, 8-13 Hz) power, expressed
in dB relative to that rest's OWN mean (so 0 = mean, trend = drift); first 3 s dropped. Per recording a
linear slope (dB/s) is fit; per task the mean trajectory (+/-SEM) and the slope (Wilcoxon vs 0) are
reported and plotted. NON-DESTRUCTIVE -> _rest_drift.json, _rest_drift.png
"""
import sys
import json
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import mne
mne.set_log_level("ERROR")
from scipy.signal import hilbert
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
FC = ["FC1", "FCz", "FC2", "C1", "Cz", "C2"]
PO = ["Pz", "P3", "P4", "POz", "Oz", "O1", "O2"]
WIN_S, STEP_S, TRIM_S = 3.0, 1.0, 3.0
BETA, ALPHA = (13.0, 20.0), (8.0, 13.0)
TASKS = ["color", "nback", "rotation", "switch"]
TDISP = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}


def env(raw, chans, band):
    ch = [c for c in chans if c in raw.ch_names]
    x = raw.copy().pick(ch).get_data()
    xf = mne.filter.filter_data(x, raw.info["sfreq"], band[0], band[1], verbose="ERROR")
    return (np.abs(hilbert(xf, axis=1)) ** 2).mean(axis=0)


def centered_trace(power, fs):
    win, step, trim = int(WIN_S * fs), int(STEP_S * fs), int(TRIM_S * fs)
    starts = range(trim, len(power) - win + 1, step)
    vals = np.array([power[s:s + win].mean() for s in starts])
    if len(vals) < 4:
        return None, None
    c = 10.0 * np.log10(vals / vals.mean())
    times = np.array([(TRIM_S + WIN_S / 2) + k * STEP_S for k in range(len(vals))])
    return c, times


def main():
    per = {t: {"beta": [], "alpha": [], "slope_b": [], "slope_a": []} for t in TASKS}
    for f in sorted(Path(E.PREPROCESSED_ROOT).rglob("*_desc-baseline_eeg.fif")):
        _, _, task, _ = E.parse_bids_stem(f)
        if task not in TASKS:
            continue
        rb = mne.io.read_raw_fif(str(f), preload=True, verbose="ERROR")
        rb.pick(E.get_channels_by_type(rb, "eeg"))
        if rb.info["sfreq"] > E.DOWNSAMPLE_HZ:
            rb.resample(E.DOWNSAMPLE_HZ, verbose="ERROR")
        fs = rb.info["sfreq"]
        cb, tb = centered_trace(env(rb, FC, BETA), fs)
        ca, _ = centered_trace(env(rb, PO, ALPHA), fs)
        if cb is None or ca is None:
            continue
        per[task]["beta"].append((tb, cb)); per[task]["alpha"].append((tb, ca))
        per[task]["slope_b"].append(float(np.polyfit(tb, cb, 1)[0]))
        per[task]["slope_a"].append(float(np.polyfit(tb, ca, 1)[0]))

    def grid_mean(series):
        maxn = max(len(c) for _, c in series)
        M = np.full((len(series), maxn), np.nan)
        for i, (_, c) in enumerate(series):
            M[i, :len(c)] = c
        counts = np.isfinite(M).sum(0)
        keep = counts >= max(3, len(series) // 2)   # extend while >= half the recordings have data
        M = M[:, keep]; cnt = counts[keep]
        t = np.array([(TRIM_S + WIN_S / 2) + k * STEP_S for k in range(maxn)])[keep]
        return t, np.nanmean(M, 0), np.nanstd(M, 0) / np.sqrt(cnt)

    res = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, task in zip(axes.ravel(), TASKS):
        res[task] = {}
        for band, col, lab in (("beta", "#C0504D", "low-beta"), ("alpha", "#4472C4", "alpha")):
            series = per[task][band]
            t, m, sem = grid_mean(series)
            ax.plot(t, m, "-", color=col, lw=2.2, label=lab)
            ax.fill_between(t, m - sem, m + sem, color=col, alpha=0.2)
            sl = np.array(per[task]["slope_b" if band == "beta" else "slope_a"])
            p = float(wilcoxon(sl).pvalue) if len(sl) > 5 else np.nan
            res[task][band] = {"n": len(sl), "mean_slope_dB_per_s": round(float(sl.mean()), 4),
                               "p_vs_0": round(p, 3),
                               "mean_slope_over_24s_dB": round(float(sl.mean() * 24), 3)}
        ax.axhline(0, color="k", lw=0.7); ax.grid(alpha=0.25)
        ax.set_title(TDISP[task] + f"  (beta slope {res[task]['beta']['mean_slope_dB_per_s']:+.4f} dB/s "
                     f"p={res[task]['beta']['p_vs_0']}, alpha {res[task]['alpha']['mean_slope_dB_per_s']:+.4f} "
                     f"p={res[task]['alpha']['p_vs_0']})", fontsize=9.5)
        ax.legend(fontsize=9, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("time within rest (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("power drift (dB vs rest mean)")
    fig.suptitle("Drift of low-beta and alpha DURING the ~30 s resting baseline, per task "
                 "(ribbons = +/-1 SEM across 24 recordings)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(HERE / "_rest_drift.png", dpi=170); plt.close(fig)
    json.dump(res, open(HERE / "_rest_drift.json", "w"), indent=2)
    print("REST-baseline drift (mean linear slope; + = rises over the rest):")
    for t in TASKS:
        b, a = res[t]["beta"], res[t]["alpha"]
        print(f"  {t:9} beta {b['mean_slope_dB_per_s']:+.4f} dB/s (p={b['p_vs_0']}, "
              f"~{b['mean_slope_over_24s_dB']:+.2f} dB over 24 s) | "
              f"alpha {a['mean_slope_dB_per_s']:+.4f} dB/s (p={a['p_vs_0']}, "
              f"~{a['mean_slope_over_24s_dB']:+.2f} dB over 24 s)")
    print("\nsaved _rest_drift.json, _rest_drift.png")


if __name__ == "__main__":
    main()
