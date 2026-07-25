"""beh_eeg_correlation.py  (reads _beh_success_rates.csv; NON-DESTRUCTIVE)
Across recordings, correlate the within-recording EEG decode accuracy (w8, causal-z, no-calibration) with
the BEHAVIOURAL load cost = Easy - High balanced success rate (per recording). Per task + pooled; Pearson
and Spearman. Saves a scatter figure. -> _beh_eeg_corr.png, prints table + stats."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
df = pd.read_csv(HERE / "_beh_success_rates.csv")
df["gap"] = df["easy_bal"] - df["high_bal"]          # behavioural load cost (Easy - High), balanced
df["eeg"] = df["eeg_w8_within_acc"]
df["rec"] = df["subject"].map(lambda s: f"{int(s):02d}") + df["session"]
TASKS = [("colors", "COLOUR", "#4C72B0"), ("nback", "N-BACK", "#DD8452"),
         ("rotation", "ROTATION", "#55A868"), ("switch", "SWITCH", "#C44E52")]


def stats(sub):
    d = sub.dropna(subset=["eeg", "gap"])
    if len(d) < 4:
        return None
    pr, pp = pearsonr(d["eeg"], d["gap"])
    sr, sp = spearmanr(d["eeg"], d["gap"])
    return {"n": len(d), "pearson_r": round(float(pr), 3), "pearson_p": round(float(pp), 3),
            "spearman_r": round(float(sr), 3), "spearman_p": round(float(sp), 3)}


fig, axes = plt.subplots(2, 3, figsize=(16, 9)); axes = axes.ravel()
print(f"{'task':9} {'n':>3} {'Pearson r':>10} {'p':>7}   {'Spearman r':>11} {'p':>7}")
print("-" * 60)
for ax, (task, disp, col) in zip(axes, TASKS):
    sub = df[df["task"] == task]
    st = stats(sub)
    d = sub.dropna(subset=["eeg", "gap"])
    ax.scatter(d["gap"], d["eeg"], color=col, s=45, edgecolor="k", linewidth=0.4)
    if st and len(d) >= 2:
        m, b = np.polyfit(d["gap"], d["eeg"], 1)
        xs = np.linspace(d["gap"].min(), d["gap"].max(), 50)
        ax.plot(xs, m * xs + b, color=col, lw=2, alpha=0.8)
    ax.axhline(0.5, color="0.6", ls=":", lw=1); ax.axvline(0, color="0.6", ls=":", lw=1)
    ttl = f"{disp}\nPearson r={st['pearson_r']} (p={st['pearson_p']}), n={st['n']}" if st else disp
    ax.set_title(ttl, fontsize=11)
    ax.set_xlabel("behavioural load cost  (Easy - High balanced)"); ax.set_ylabel("EEG within acc")
    if st:
        print(f"{disp:9} {st['n']:>3} {st['pearson_r']:>10} {st['pearson_p']:>7}   "
              f"{st['spearman_r']:>11} {st['spearman_p']:>7}")

# pooled (all recordings) + pooled colored
axp = axes[4]
for task, disp, col in TASKS:
    d = df[df["task"] == task].dropna(subset=["eeg", "gap"])
    axp.scatter(d["gap"], d["eeg"], color=col, s=35, edgecolor="k", linewidth=0.3, label=disp)
st_all = stats(df)
dall = df.dropna(subset=["eeg", "gap"])
m, b = np.polyfit(dall["gap"], dall["eeg"], 1)
xs = np.linspace(dall["gap"].min(), dall["gap"].max(), 50)
axp.plot(xs, m * xs + b, color="k", lw=2)
axp.axhline(0.5, color="0.6", ls=":", lw=1); axp.axvline(0, color="0.6", ls=":", lw=1)
axp.set_title(f"POOLED (all 96)\nPearson r={st_all['pearson_r']} (p={st_all['pearson_p']}), n={st_all['n']}",
              fontsize=11)
axp.set_xlabel("behavioural load cost  (Easy - High balanced)"); axp.set_ylabel("EEG within acc")
axp.legend(fontsize=8)
axes[5].axis("off")
print("-" * 60)
print(f"{'POOLED':9} {st_all['n']:>3} {st_all['pearson_r']:>10} {st_all['pearson_p']:>7}   "
      f"{st_all['spearman_r']:>11} {st_all['spearman_p']:>7}")
fig.suptitle("EEG within-recording accuracy vs behavioural load cost (Easy - High balanced success), per recording",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(HERE / "_beh_eeg_corr.png", dpi=150); plt.close(fig)

# per-recording table
out = df[["rec", "task", "eeg", "easy_bal", "high_bal", "gap"]].copy()
out.to_csv(HERE / "_beh_eeg_corr_table.csv", index=False)
print("\nsaved _beh_eeg_corr.png, _beh_eeg_corr_table.csv")
