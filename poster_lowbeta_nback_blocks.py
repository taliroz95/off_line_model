"""poster_lowbeta_nback_blocks.py

Poster-quality, N-BACK-ONLY version of _drift_blocks_blockphysio_workload_low_beta_power:
per-block mean fronto-central low-beta power (dB vs each recording's own rest) for every ses-a
subject, Easy/High blocks shaded + labelled, a bold group-mean line, full axis labels and legends,
styled to match the EEG spectrogram figures. Saves PNG (300 dpi) + PDF (vector). NON-DESTRUCTIVE.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR = ROOT / "features_eeg_25062026"
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
FEAT = "workload_low_beta_power"
BLOCK_ORDER8 = ["easy", "hard", "hard", "easy", "easy", "hard", "hard", "easy"]
EASY_C, HARD_C = "#cfe8f3", "#fbe3d6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13,
    "axes.linewidth": 1.2, "axes.edgecolor": "0.2",
    "xtick.major.width": 1.2, "ytick.major.width": 1.2,
})


def main():
    recs = []
    for p in sorted(EEG_DIR.glob("nback_*a_eeg.csv")):
        m = re.match(r"nback_(\d+)a_eeg\.csv", p.name)
        if not m:
            continue
        df = pd.read_csv(p)
        v = pd.to_numeric(df[FEAT], errors="coerce").to_numpy(float)
        bm = pd.Series(v).groupby(df["block"].to_numpy(int)).mean()
        recs.append((int(m.group(1)), bm))
    subs = sorted(sn for sn, _ in recs)
    cmap = plt.get_cmap("tab20")
    color = {sn: cmap(i % 20) for i, sn in enumerate(subs)}
    blocks = sorted({int(b) for _, bm in recs for b in bm.index})
    group = pd.DataFrame({sn: bm for sn, bm in recs}).reindex(blocks).mean(axis=1)

    fig, ax = plt.subplots(figsize=(11.5, 7.0))
    fig.subplots_adjust(top=0.82, right=0.79, left=0.095, bottom=0.115)

    for b in range(8):
        ax.axvspan(b + 0.5, b + 1.5, color=EASY_C if BLOCK_ORDER8[b] == "easy" else HARD_C,
                   lw=0, zorder=0)
    ax.axhline(0, color="0.35", lw=1.1, ls="--", zorder=1)
    for sn, bm in recs:
        ax.plot(bm.index, bm.to_numpy(), color=color[sn], lw=1.7, alpha=0.7,
                marker="o", ms=4.5, zorder=2)
    ax.plot(group.index, group.to_numpy(), color="black", lw=3.4, marker="o", ms=8,
            zorder=5)

    # Easy/High labels across the top (data x, axes y)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for b in range(8):
        ax.text(b + 1, 1.015, BLOCK_ORDER8[b], transform=trans, ha="center", va="bottom",
                fontsize=12.5, color="0.25")

    ax.set_xlim(0.5, 8.5); ax.set_xticks(range(1, 9))
    ax.set_xlabel("Block (1 = first, 8 = last)", fontsize=16, fontweight="bold", labelpad=8)
    ax.set_ylabel("Fronto-central low-beta power\n(dB vs personal rest)", fontsize=15,
                  fontweight="bold", labelpad=8)
    ax.tick_params(labelsize=13)

    subj_handles = [Line2D([0], [0], color=color[sn], lw=2.2, marker="o", ms=5,
                           label=f"sub-{sn:02d}") for sn in subs]
    leg1 = ax.legend(handles=subj_handles, title="Subject (ses-a)", loc="upper left",
                     bbox_to_anchor=(1.015, 1.0), fontsize=10.5, title_fontsize=12,
                     frameon=False, handlelength=1.6, labelspacing=0.35)
    ax.add_artist(leg1)
    cond_handles = [Patch(color=EASY_C, label="Easy block"), Patch(color=HARD_C, label="High block"),
                    Line2D([0], [0], color="black", lw=3.2, marker="o", ms=7, label="Group mean")]
    ax.legend(handles=cond_handles, loc="lower left", bbox_to_anchor=(1.015, 0.02),
              fontsize=11.5, frameon=False, handlelength=1.8)

    hard = group.reindex([2, 3, 6, 7]).mean()
    easy = group.reindex([1, 4, 5, 8]).mean()
    verb = "decreases" if (hard - easy) < 0 else "increases"
    fig.text(0.5, 0.955, f"Fronto-central low-beta power {verb} under cognitive load (n-back)",
             ha="center", fontsize=18, fontweight="bold")
    fig.text(0.5, 0.910, "Per-block mean power (dB vs personal rest) - each thin line = one subject "
             "(ses-a); thick line = group mean", ha="center", fontsize=12, color="0.25")

    fig.savefig(OUT / "_poster_lowbeta_nback_blocks.png", dpi=300)
    fig.savefig(OUT / "_poster_lowbeta_nback_blocks.pdf")
    plt.close(fig)
    print(f"saved _poster_lowbeta_nback_blocks.png/.pdf  ({len(recs)} subjects; "
          f"group hard-easy = {hard - easy:+.2f} dB -> {verb})")


if __name__ == "__main__":
    main()
