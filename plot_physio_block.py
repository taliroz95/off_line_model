"""plot_physio_block.py
Grouped-bar comparison of 8 s vs BLOCK-level physiology across the four regimes (masked /
honest numbers), with the EEG reference and chance lines. Reads the saved result JSONs.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
unmasked = json.load(open(HERE / "_gen_physio_block_results.json"))
masked = json.load(open(HERE / "_gen_physio_block_masked_results.json"))

REGIMES = [("within", "within-subject\n(block-CV)"), ("loso", "cross-subject\n(LOSO)"),
           ("loto", "cross-task\n(LOTO)"), ("xsession", "cross-session")]
SERIES = [("physio_8s_masked", "physio 8 s", "#9ecae1"),
          ("physio_block_masked", "physio BLOCK", "#3182bd"),
          ("both_8s_masked", "both 8 s", "#fdae6b"),
          ("both_block_masked", "both BLOCK", "#e6550d")]

fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(REGIMES)); w = 0.19
for i, (key, lab, col) in enumerate(SERIES):
    vals = [masked[key][r] for r, _ in REGIMES]
    bars = ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=col, edgecolor="black", linewidth=0.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
# EEG reference (dashed) per regime
eeg = [unmasked["eeg"][r] for r, _ in REGIMES]
for xi, ev in zip(x, eeg):
    ax.plot([xi - 2 * w, xi + 2 * w], [ev, ev], color="green", ls="--", lw=1.6)
ax.plot([], [], color="green", ls="--", lw=1.6, label="EEG (reference)")
ax.axhline(0.50, color="grey", ls=":", lw=1.2, label="chance (0.50)")
ax.set_xticks(x); ax.set_xticklabels([l for _, l in REGIMES], fontsize=10)
ax.set_ylabel("balanced accuracy", fontsize=11)
ax.set_ylim(0.48, 0.63)
ax.set_title("Slow physiology over the whole BLOCK vs 8 s windows (masked / corrupted-channel-free)\n"
             "block-level physiology helps WITHIN-SUBJECT and CROSS-TASK; LOSO win is artifact",
             fontsize=11)
ax.legend(ncol=3, fontsize=9, loc="upper right")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "_physio_block_compare.png", dpi=150)
print("saved _physio_block_compare.png")
