"""detrend_demo.py  (standalone illustration; does not modify any existing script)

Shows ONE real EEG feature (posterior alpha, the strongest drifter) averaged per
block across the first-session 8-block recordings, BEFORE and AFTER a simple linear
within-session detrend, to illustrate the concept.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import within_subject_blockcv as W
W.FEATURE_SET = "eeg"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"

FEAT = "workload_posterior_alpha_power"
PNG = r"C:\Users\USER\PycharmProjects\off_line_model\_detrend_demo.png"

# block order is E,H,H,E,E,H,H,E -> Easy at positions 1,4,5,8 ; Hard at 2,3,6,7
EASY_POS = {1, 4, 5, 8}

per_block = {b: [] for b in range(1, 9)}
n_rec = 0
for lab in W.discover_labels():
    try:
        d = W.load_recording_by_label(lab)
    except Exception:
        continue
    if d["session"] != "ses-a":
        continue
    feat = W.feature_frame(d)
    if FEAT not in feat.columns:
        continue
    block = np.asarray(d["block"], int)
    if len(np.unique(block)) != 8:        # keep only the standard 8-block recordings
        continue
    x = feat[FEAT].to_numpy(float)
    ok = True
    vals = {}
    for b in range(1, 9):
        v = np.nanmean(x[block == b])
        if not np.isfinite(v):
            ok = False; break
        vals[b] = v
    if ok:
        n_rec += 1
        for b in range(1, 9):
            per_block[b].append(vals[b])

t = np.arange(1, 9)
means = np.array([np.mean(per_block[b]) for b in range(1, 9)])
sems = np.array([np.std(per_block[b]) / np.sqrt(len(per_block[b])) for b in range(1, 9)])

# --- the "gentle line" = linear trend across blocks (the drift) ---
slope, intercept = np.polyfit(t, means, 1)
line = slope * t + intercept
# --- detrend: remove the slope, keep the overall level ---
detr = means - slope * (t - t.mean())

easy_mask = np.array([b in EASY_POS for b in t])
print(f"n recordings = {n_rec}")
print("block means (before):", np.round(means, 3))
print("block means (after): ", np.round(detr, 3))
print(f"BEFORE  Easy mean={means[easy_mask].mean():.3f}  Hard mean={means[~easy_mask].mean():.3f}  "
      f"within-Easy spread(SD)={means[easy_mask].std():.3f}")
print(f"AFTER   Easy mean={detr[easy_mask].mean():.3f}  Hard mean={detr[~easy_mask].mean():.3f}  "
      f"within-Easy spread(SD)={detr[easy_mask].std():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
BLUE, RED = "#1F3B73", "#C0392B"


def scatter(ax, y):
    for b, yy, se in zip(t, y, sems):
        c = BLUE if b in EASY_POS else RED
        ax.errorbar(b, yy, yerr=se, fmt="o", color=c, ms=9, capsize=3, zorder=3)
    ax.set_xticks(t); ax.set_xlabel("block (in time order)")
    ax.grid(alpha=0.25)


ax = axes[0]
scatter(ax, means)
ax.plot(t, line, "--", color="gray", lw=2, label="the slow 'drift' line (tiredness)")
ax.set_title("BEFORE: the slow climb (drift) hides the Easy/High wiggle", fontsize=10)
ax.set_ylabel(f"{FEAT}\n(dB vs rest, averaged over {n_rec} recordings)")
ax.legend(fontsize=8, loc="upper left")

ax = axes[1]
scatter(ax, detr)
ax.axhline(detr.mean(), color="gray", ls="--", lw=2, label="drift removed (flat)")
ax.set_title("AFTER detrending: Easy (blue) sits above High (red)", fontsize=10)
ax.legend(fontsize=8, loc="upper left")

# shared legend for easy/hard
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=9, label="Easy block"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, markersize=9, label="High block")]
fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Within-session detrending on real data (posterior alpha)", y=1.06, fontsize=12)
fig.tight_layout()
fig.savefig(PNG, dpi=150, bbox_inches="tight")
print("saved", PNG)
