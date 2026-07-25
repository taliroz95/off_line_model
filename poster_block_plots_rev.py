"""poster_block_plots_rev.py

PI-revised COPIES of the alpha / low-beta / theta per-block poster plots (originals kept):
  - Easy/High shading recoloured to match the reference image (blue / orange)
  - fixed y-axis -4..4 (same scale across the three)
  - dashed vertical lines separating the individual blocks
  - subtitle removed; legend removed
  - y-label "<region> power (dB)\n(relative to rest)"; x-label "Block"; axis labels NOT bold
  - bigger text (kept non-overlapping)
For each feature: a "_rev" version (individual subject lines + group mean) AND a "_sem" version
(group mean + shaded +/-1 SEM). PNG (300 dpi) + PDF. NON-DESTRUCTIVE.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
BLOCK_ORDER8 = ["easy", "hard", "hard", "easy", "easy", "hard", "hard", "easy"]
# Blue / orange matched to the reference image, a touch brighter (approximate; give exact hex to tune)
EASY_C, HARD_C = "#9FCBEE", "#FBD49A"
# all-saturated, background-contrasting subject colours (no faint pastels)
SUBJECT_COLORS = [plt.get_cmap("tab10")(i) for i in range(10)] + ["#393b79", "#843c39"]

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.2, "axes.edgecolor": "0.2"})

FEATURES = [
    ("nback", "n-back", "workload_posterior_alpha_power", "Posterior alpha", "_poster_alpha_nback_blocks"),
    ("nback", "n-back", "workload_low_beta_power", "Fronto-central low-beta", "_poster_lowbeta_nback_blocks"),
    ("switch", "switch", "workload_frontal_theta_power", "Frontal-midline theta", "_poster_frontaltheta_switch_blocks"),
]


def load(disp, feature):
    recs = []
    for p in sorted(EEG_DIR.glob(f"{disp}_*a_eeg.csv")):
        m = re.match(rf"{disp}_(\d+)a_eeg\.csv", p.name)
        if not m:
            continue
        df = pd.read_csv(p)
        v = pd.to_numeric(df[feature], errors="coerce").to_numpy(float)
        bm = pd.Series(v).groupby(df["block"].to_numpy(int)).mean()
        recs.append((int(m.group(1)), bm))
    return recs


def decorate(ax, region):
    for b in range(8):
        ax.axvspan(b + 0.5, b + 1.5, color=EASY_C if BLOCK_ORDER8[b] == "easy" else HARD_C,
                   lw=0, zorder=0)
    for x in (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5):          # dashed block separators
        ax.axvline(x, color="0.35", ls="--", lw=1.0, zorder=1)
    ax.axhline(0, color="0.25", lw=1.0, zorder=1)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for b in range(8):
        ax.text(b + 1, 1.02, BLOCK_ORDER8[b], transform=trans, ha="center", va="bottom",
                fontsize=14, color="0.25")
    ax.set_xlim(0.5, 8.5); ax.set_xticks(range(1, 9)); ax.set_ylim(-4, 4)
    ax.set_xlabel("Block", fontsize=18, labelpad=8)                              # not bold
    ax.set_ylabel(f"{region} power (dB)\n(relative to rest)", fontsize=16, labelpad=10)  # not bold
    ax.tick_params(labelsize=15)


def make(disp, task, feature, region, stem, sem):
    recs = load(disp, feature)
    subs = sorted(sn for sn, _ in recs)
    blocks = sorted({int(b) for _, bm in recs for b in bm.index})
    mat = pd.DataFrame({sn: bm for sn, bm in recs}).reindex(blocks)
    group = mat.mean(axis=1)

    fig, ax = plt.subplots(figsize=(11.0, 7.0))
    fig.subplots_adjust(top=0.84, right=0.97, left=0.155, bottom=0.135)
    decorate(ax, region)

    color = {sn: SUBJECT_COLORS[i % len(SUBJECT_COLORS)] for i, sn in enumerate(subs)}
    for sn, bm in recs:                       # ALL subjects shown in both versions
        ax.plot(bm.index, bm.to_numpy(), color=color[sn],
                lw=1.4 if sem else 1.9, alpha=0.45 if sem else 0.85,
                marker="o", ms=4, zorder=2)
    if sem:
        s = mat.std(axis=1, ddof=1) / np.sqrt(mat.notna().sum(axis=1))
        ax.fill_between(group.index, (group - s).to_numpy(), (group + s).to_numpy(),
                        color="0.15", alpha=0.32, lw=0, zorder=4)
    ax.plot(group.index, group.to_numpy(), color="black", lw=3.8, marker="o", ms=8, zorder=5)

    hard = group.reindex([2, 3, 6, 7]).mean()
    easy = group.reindex([1, 4, 5, 8]).mean()
    verb = "decreases" if (hard - easy) < 0 else "increases"
    fig.text(0.5, 0.955, f"{region} power {verb} under cognitive load ({task})",
             ha="center", fontsize=18, fontweight="bold")
    if sem:
        fig.text(0.5, 0.905, f"thick line = group mean; shaded band = ±1 SEM "
                 f"(SD across the {len(subs)} subjects ÷ √{len(subs)} per block)",
                 ha="center", fontsize=11.5, color="0.30", style="italic")

    tag = "_sem2" if sem else "_rev2"          # new copies; previous _rev/_sem kept
    fig.savefig(OUT / f"{stem}{tag}.png", dpi=300)
    fig.savefig(OUT / f"{stem}{tag}.pdf")
    plt.close(fig)
    print(f"saved {stem}{tag}  (group hard-easy = {hard-easy:+.2f} dB -> {verb})")


def main():
    for disp, task, feat, region, stem in FEATURES:
        make(disp, task, feat, region, stem, sem=False)
        make(disp, task, feat, region, stem, sem=True)


if __name__ == "__main__":
    main()
