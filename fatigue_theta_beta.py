"""fatigue_theta_beta.py

Load-vs-fatigue dissociation for the OTHER two workload markers, same tests as posterior alpha:
  - frontal-midline theta  (workload_frontal_theta_power, Fz/FCz/Cz, 4-8 Hz)
  - fronto-central low-beta (workload_low_beta_power, FC1/FCz/FC2/C1/Cz/C2, 13-20 Hz)

(A) PARALLEL DRIFT: per-block Easy vs High, the session drift slope and the load gap (per-subject
    High-Easy, Wilcoxon across the 12 subjects).
(B) RESIDUALIZATION: does the load gap survive removing the fatigue/time axis (block position, then
    block + the section-60 complexity features sampen/fd)?

Reads existing CSVs only (features_eeg_25062026 + _svetatest_features.csv for the complexity
covariates). NON-DESTRUCTIVE.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EEG_DIR = E.OUTPUT_ROOT / "features_eeg_25062026"
THETA, LOWBETA, ALPHA = ("workload_frontal_theta_power", "workload_low_beta_power",
                         "workload_posterior_alpha_power")
COMPLEX = ["sampen_post", "fd_post", "sampen_front", "fd_front"]
EASY_C, HIGH_C = "#2C6FB5", "#E07B2A"


def load_eeg():
    frames = []
    for f in sorted(EEG_DIR.glob("*_eeg.csv")):
        d = pd.read_csv(f, usecols=lambda c: c in
                        {"subject", "session", "task", "block", "y", THETA, LOWBETA, ALPHA})
        d["label"] = f.name[:-len("_eeg.csv")]
        frames.append(d)
    return frames


def per_subject_gap_raw(df, col):
    g = df.dropna(subset=[col]).groupby(["subject", "y"])[col].mean().unstack("y")
    return (g[1] - g[0]).dropna()


def report_gap(name, diff):
    m = float(diff.mean()); sem = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    try:
        p = float(wilcoxon(diff)[1])
    except Exception:
        p = np.nan
    pos = int((diff > 0).sum())
    print(f"  {name:<36} High-Easy = {m:+.3f} +/- {sem:.3f} dB  (Wilcoxon p={p:.3f}; "
          f"{pos}/{len(diff)} subjects positive)")


def block_stats(df, col):
    d = df.dropna(subset=[col])
    cond = d.groupby("block")["y"].agg(lambda s: int(round(s.mean()))).to_dict()
    blocks = sorted(cond)
    sb = d.groupby(["subject", "block"])[col].mean().reset_index()
    mean_b = {b: float(sb.loc[sb.block == b, col].mean()) for b in blocks}
    sem_b = {b: float(sb.loc[sb.block == b, col].std(ddof=1) /
                      np.sqrt(sb.loc[sb.block == b, col].notna().sum())) for b in blocks}
    allslope = float(np.polyfit(np.array(blocks, float), [mean_b[b] for b in blocks], 1)[0])
    easy_b = [b for b in blocks if cond[b] == 0]; high_b = [b for b in blocks if cond[b] == 1]
    es = float(np.polyfit(easy_b, [mean_b[b] for b in easy_b], 1)[0])
    hs = float(np.polyfit(high_b, [mean_b[b] for b in high_b], 1)[0])
    return cond, blocks, mean_b, sem_b, allslope, es, hs


def residualize(g, ycol, xcols):
    d = g.dropna(subset=[ycol] + xcols)
    if len(d) < len(xcols) + 3 or d["y"].nunique() < 2:
        return None
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in xcols])
    beta, *_ = np.linalg.lstsq(X, d[ycol].to_numpy(float), rcond=None)
    out = d[["subject", "y"]].copy(); out["resid"] = d[ycol].to_numpy(float) - X @ beta
    return out


def resid_gap(merged, ycol, xcols):
    if not xcols:
        g = merged.dropna(subset=[ycol]).groupby(["subject", "y"])[ycol].mean().unstack("y")
        return (g[1] - g[0]).dropna()
    frames = [residualize(gg, ycol, xcols) for _, gg in merged.groupby("label")]
    frames = [f for f in frames if f is not None]
    df = pd.concat(frames, ignore_index=True)
    g = df.groupby(["subject", "y"])["resid"].mean().unstack("y")
    return (g[1] - g[0]).dropna()


def build_merged(eeg_frames):
    """attach the section-60 complexity covariates row-for-row (same trial order per recording)."""
    sv = pd.read_csv(HERE / "_svetatest_features.csv")
    sv_by = {lab: g.reset_index(drop=True) for lab, g in sv.groupby("label")}
    out = []
    for ed in eeg_frames:
        lab = ed["label"].iloc[0]
        sd = sv_by.get(lab)
        ed = ed.reset_index(drop=True)
        if sd is not None:
            n = min(len(ed), len(sd))
            m = ed.iloc[:n].copy()
            for c in COMPLEX:
                m[c] = sd[c].to_numpy()[:n]
        else:
            m = ed.copy()
            for c in COMPLEX:
                m[c] = np.nan
        out.append(m)
    return pd.concat(out, ignore_index=True)


def main():
    eeg_frames = load_eeg()
    df = pd.concat(eeg_frames, ignore_index=True)
    merged = build_merged(eeg_frames)

    feats = [("frontal-midline theta (4-8 Hz)", THETA),
             ("fronto-central low-beta (13-20 Hz)", LOWBETA)]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, (name, col) in zip(axes, feats):
        print("\n" + "=" * 78)
        print(name)
        print("=" * 78)
        cond, blocks, mean_b, sem_b, allslope, es, hs = block_stats(df, col)
        print("  per-block mean +/- SEM (dB vs rest):")
        for b in blocks:
            print(f"    block {b} ({'High' if cond[b] else 'Easy'}): {mean_b[b]:+.3f} +/- {sem_b[b]:.3f}")
        print(f"  drift slope: overall {allslope:+.3f} | Easy {es:+.3f} | High {hs:+.3f} dB/block")
        print("  (A) LOAD gap:")
        report_gap("raw", per_subject_gap_raw(df, col))
        print("  (B) RESIDUALIZATION - gap after removing fatigue/time axis:")
        report_gap("raw alpha (no removal)", resid_gap(merged, col, []))
        report_gap("detrend only (block)", resid_gap(merged, col, ["block"]))
        report_gap("time+complexity (block+sampen+fd)", resid_gap(merged, col, ["block"] + COMPLEX))

        for b in blocks:
            c = HIGH_C if cond[b] else EASY_C
            ax.errorbar(b, mean_b[b], yerr=sem_b[b], fmt="o", color=c, ms=7, capsize=3, zorder=3)
        xs = np.linspace(1, 8, 100)
        easy_b = [b for b in blocks if cond[b] == 0]; high_b = [b for b in blocks if cond[b] == 1]
        ec = np.polyfit(easy_b, [mean_b[b] for b in easy_b], 1)
        hc = np.polyfit(high_b, [mean_b[b] for b in high_b], 1)
        ax.plot(xs, np.polyval(ec, xs), "--", color=EASY_C, lw=1.6)
        ax.plot(xs, np.polyval(hc, xs), "--", color=HIGH_C, lw=1.6)
        ax.scatter([], [], color=EASY_C, s=55, label="Easy block")
        ax.scatter([], [], color=HIGH_C, s=55, label="High block")
        ax.axhline(0, color="grey", lw=0.8, ls=":")
        ax.set_xticks(blocks); ax.set_xlabel("Block position (session order)")
        ax.set_ylabel("power (dB, vs rest)")
        ax.set_title(name); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "_fatigue_theta_beta.png", dpi=170)
    print("\nsaved _fatigue_theta_beta.png")


if __name__ == "__main__":
    main()
