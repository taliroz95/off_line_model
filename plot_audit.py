"""plot_audit.py - visualize the drift-confound audit (within-subject block-CV)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
R = json.load(open(HERE / "_audit_results.json"))["controls"]

conds = [("raw", "raw\n(no detrend)", "raw_perm_null"),
         ("leakfree_detrend", "leak-free detrend\n(HONEST)", "leakfree_detrend_perm_null"),
         ("global_detrend", "global detrend\n(transductive)", "global_detrend_perm_null")]
mods = [("eeg", "EEG", "#2c7fb8"), ("p8", "physio 8 s", "#7fcdbb"), ("pblk", "physio block", "#d95f0e")]

fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(conds)); w = 0.25
for i, (mk, ml, col) in enumerate(mods):
    vals = [R[c][mk] for c, _, _ in conds]
    nulls = [R[n][mk] for _, _, n in conds]
    bars = ax.bar(x + (i - 1) * w, vals, w, label=ml, color=col, edgecolor="black", linewidth=0.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    # permutation null markers
    for b, nv in zip(bars, nulls):
        ax.plot([b.get_x(), b.get_x() + b.get_width()], [nv, nv], color="black", lw=1.6)
ax.plot([], [], color="black", lw=1.6, label="permutation null")
ax.axhline(0.50, color="grey", ls=":", lw=1.2)
ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in conds], fontsize=10)
ax.set_ylabel("within-subject balanced accuracy", fontsize=11)
ax.set_ylim(0.45, 0.85)
ax.set_title("Within-subject block-CV audit: drift masks the load signal; EEG ~ physio once removed.\n"
             "All permutation nulls ~0.50 (no leak/bug). Leak-free detrend = honest; global detrend = optimistic.",
             fontsize=11)
ax.legend(ncol=4, fontsize=9, loc="upper left")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "_audit_drift_controls.png", dpi=150)
print("saved _audit_drift_controls.png")
