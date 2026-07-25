"""fatigue_subband_residual.py

Load-vs-fatigue dissociation, the two cheap follow-ups:

(A) LOWER vs UPPER alpha sub-band split. Lower alpha (8-10 Hz) is more tied to general
    alertness/vigilance; upper alpha (10-13 Hz) is more task-specific. If the High<Easy LOAD gap
    concentrates in UPPER alpha while the session DRIFT sits more in LOWER alpha, the dissociation
    is sharper. Needs a FIF pass (posterior region-mean Welch PSD, integrate each sub-band -> dB).

(B) RESIDUALIZATION. Regress posterior alpha on the fatigue/time axis (block position + the four
    section-60 complexity features sampen/fd, posterior & frontal), per recording, and test whether
    the High-Easy gap SURVIVES on the residual. If it does, the load effect is independent of the
    modeled time/fatigue variance. Uses the existing _svetatest_features.csv (no FIF pass).

Between-subject stats: per-subject High-Easy differences, Wilcoxon across the 12 subjects.
NON-DESTRUCTIVE. Usage: python fatigue_subband_residual.py [smoke]
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DS = 300
POST = E.WORKLOAD_POSTERIOR_ALPHA_CHANNELS
LOW, UP = (8.0, 10.0), (10.0, 13.0)
EASY_C, HIGH_C = "#2C6FB5", "#E07B2A"


def bandpow_db(f, p, band):
    m = (f >= band[0]) & (f < band[1])
    if not m.any():
        return np.nan
    return float(10 * np.log10(np.trapz(p[m], f[m]) + 1e-20))


def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"]); chs = raw.ch_names
    idx = [chs.index(c) for c in E._match_channels_case_insensitive(chs, POST)]
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    data = raw.get_data() * 1e6
    nper = int(round(2.0 * fs)); nov = nper // 2; nfft = int(round(8 * fs))
    rows = []
    for _, r in tdf.iterrows():
        lo = hi = np.nan
        if r["valid_window"]:
            s, e = int(r["window_start_sample"]), int(r["window_end_sample"])
            seg = data[idx, s:e].mean(0)
            if len(seg) >= nper:
                f, p = welch(seg, fs=fs, window="hamming", nperseg=nper, noverlap=nov, nfft=nfft)
                lo = bandpow_db(f, p, LOW); hi = bandpow_db(f, p, UP)
        rows.append({"subject": r["subject"], "session": r["session"], "task": r["task"],
                     "block": int(r["block"]), "y": int(r["y"]),
                     "low_alpha_db": lo, "up_alpha_db": hi})
    return pd.DataFrame(rows)


def per_subject_gap(df, col):
    """per-subject mean(High)-mean(Easy) after removing each recording's own mean (offset)."""
    d = df.dropna(subset=[col]).copy()
    d["c"] = d.groupby(["subject", "session", "task"])[col].transform(lambda s: s - s.mean())
    g = d.groupby(["subject", "y"])["c"].mean().unstack("y")
    diff = (g[1] - g[0]).dropna()   # High - Easy
    return diff


def drift_slope(df, col):
    d = df.dropna(subset=[col])
    sb = d.groupby(["subject", "block"])[col].mean().reset_index()
    mb = sb.groupby("block")[col].mean()
    x = mb.index.to_numpy(float)
    return float(np.polyfit(x, mb.to_numpy(), 1)[0])


def report_gap(name, diff):
    m = float(diff.mean()); sem = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    try:
        p = float(wilcoxon(diff)[1])
    except Exception:
        p = np.nan
    neg = int((diff < 0).sum())
    print(f"  {name:<34} High-Easy = {m:+.3f} +/- {sem:.3f}  (Wilcoxon p={p:.3f}; {neg}/{len(diff)} subjects negative)")
    return m, sem, p


# ---------------- (B) residualization ----------------
def residualize(g, ycol, xcols):
    d = g.dropna(subset=[ycol] + xcols)
    if len(d) < len(xcols) + 3 or d["y"].nunique() < 2:
        return None
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in xcols])
    y = d[ycol].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    out = d[["subject", "y"]].copy(); out["resid"] = resid
    return out


def gap_from(frames):
    df = pd.concat(frames, ignore_index=True)
    g = df.groupby(["subject", "y"])["resid"].mean().unstack("y")
    return (g[1] - g[0]).dropna()


def residual_analysis():
    fp = HERE / "_svetatest_features.csv"
    if not fp.exists():
        print("  (skip residualization: _svetatest_features.csv not found)")
        return
    df = pd.read_csv(fp)
    ycol = "workload_posterior_alpha_power"
    covsets = {
        "raw alpha (no removal)": [],
        "detrend only (block)": ["block"],
        "time+complexity (block+sampen+fd)": ["block", "sampen_post", "fd_post",
                                              "sampen_front", "fd_front"],
    }
    print("\n(B) RESIDUALIZATION - does the High-Easy alpha gap survive removing the fatigue/time axis?")
    for name, xcols in covsets.items():
        if not xcols:
            g = df.groupby(["subject", "y"])[ycol].mean().unstack("y")
            diff = (g[1] - g[0]).dropna()
        else:
            frames = []
            for _, gg in df.groupby(["subject", "session", "task"]):
                r = residualize(gg, ycol, xcols)
                if r is not None:
                    frames.append(r)
            diff = gap_from(frames)
        report_gap(name, diff)


def main():
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if smoke:
        fifs = fifs[:2]
    print(f"{'SMOKE ' if smoke else ''}sub-band extraction over {len(fifs)} recordings")
    frames = []
    for i, fif in enumerate(fifs, 1):
        try:
            frames.append(process(fif))
        except Exception as exc:
            print(f"  WARN {fif.name}: {exc}")
        if i % 12 == 0:
            print(f"  ... {i}/{len(fifs)}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(HERE / "_fatigue_subband_trials.csv", index=False)
    if smoke:
        print("smoke ok:\n", df.dropna().head())
        return

    print("\n(A) SUB-BAND SPLIT - posterior lower (8-10 Hz) vs upper (10-13 Hz) alpha")
    print("  LOAD gap (High-Easy, per-subject, recording-mean-removed):")
    dlow = per_subject_gap(df, "low_alpha_db")
    dup = per_subject_gap(df, "up_alpha_db")
    report_gap("lower alpha 8-10 Hz", dlow)
    report_gap("upper alpha 10-13 Hz", dup)
    print("  DRIFT slope over the 8 blocks (dB/block):")
    print(f"    lower alpha: {drift_slope(df,'low_alpha_db'):+.3f}   upper alpha: {drift_slope(df,'up_alpha_db'):+.3f}")

    residual_analysis()

    # figure: load gap per sub-band (bar) + drift slope
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.2))
    labels = ["lower\n8-10 Hz", "upper\n10-13 Hz"]
    gaps = [dlow.mean(), dup.mean()]
    sems = [dlow.std(ddof=1)/np.sqrt(len(dlow)), dup.std(ddof=1)/np.sqrt(len(dup))]
    ax[0].bar(labels, gaps, yerr=sems, color=["#8aa9c9", "#3a6ea5"], capsize=4)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_ylabel("High - Easy (dB)")
    ax[0].set_title("Load gap by alpha sub-band\n(more negative = stronger load suppression)")
    drifts = [drift_slope(df, "low_alpha_db"), drift_slope(df, "up_alpha_db")]
    ax[1].bar(labels, drifts, color=["#d9a066", "#c46a1f"])
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("drift slope (dB/block)")
    ax[1].set_title("Session drift by alpha sub-band")
    fig.tight_layout()
    fig.savefig(HERE / "_fatigue_subband.png", dpi=170)
    print("\nsaved _fatigue_subband.png")


if __name__ == "__main__":
    main()
