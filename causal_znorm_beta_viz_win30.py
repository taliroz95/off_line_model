"""causal_znorm_beta_viz.py  (NON-DESTRUCTIVE)
Visualize the CAUSAL z-normalization for LOW-BETA. For each recording, windows are walked in temporal
order (t_start); the running mean/SD is computed over ONLY the preceding windows (WARM=2 cold start), just
as window_sweep_decode does. For each BLOCK's FIRST window (the one classified at block onset) we show:
  - the DISTRIBUTION it is normalized against = all preceding windows' low-beta values (hist + rug), with
    the running mean mu (dashed) and +/-1 sigma band;
  - WHERE the first window stands = a coloured line at its value (blue=Easy, red=High) + its z-score.
A top timeline strip shows the whole low-beta trajectory with the expanding running mean and the
block-first-windows marked. 3 random subjects x 4 tasks (session a). Reads _winsweep_10072026/*_w8.csv.
-> _causal_znorm_lowbeta/*.png
"""
import random
from math import ceil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
WIN = HERE / "_winsweep_10072026"
OUT = HERE / "_causal_znorm_lowbeta_win30"; OUT.mkdir(exist_ok=True)
FEAT = "workload_low_beta_power"
SIZE = "w8"
WARM = 2
MAXWIN = 30          # SLIDING causal window: the distribution is the last <=30 preceding windows only
TASKS = ["colors", "nback", "rotation", "switch"]
TNAME = {"colors": "colour", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
SUBJECTS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]
EASY_C, HIGH_C = "#2C6FB5", "#E07B2A"
random.seed(20260716)


def running_stats(x):
    """SLIDING causal mean/SD over ONLY the last MAXWIN windows before each index i (population SD).
    Returns mu[i], sd[i] over x[max(0,i-MAXWIN):i]; entries with fewer than WARM preceding are NaN
    (cold start = raw, not normalised)."""
    n = len(x); mu = np.full(n, np.nan); sd = np.full(n, np.nan)
    for i in range(n):
        prec = x[max(0, i - MAXWIN):i]
        if len(prec) >= WARM:
            mu[i] = prec.mean()
            sd[i] = np.sqrt(max(prec.var(), 1e-12))
    return mu, sd


def plot_recording(df, task, sub, sess):
    df = df.sort_values("t_start").reset_index(drop=True)
    x = df[FEAT].to_numpy(float)
    blk = df["block"].to_numpy(int)
    y = df["y"].to_numpy(int)
    mu, sd = running_stats(x)
    blocks = sorted(np.unique(blk))
    # first window (min t_start = first in sorted order) global index per block
    first_idx = {b: int(np.where(blk == b)[0][0]) for b in blocks}
    panel_blocks = [b for b in blocks if first_idx[b] >= WARM]   # blocks with a preceding distribution

    ncol = 4; nrow = ceil(len(panel_blocks) / ncol)
    fig = plt.figure(figsize=(4.2 * ncol, 2.7 * (nrow + 1)))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1.15] + [1] * nrow, hspace=0.55, wspace=0.3)

    # ---- top timeline strip ----
    axt = fig.add_subplot(gs[0, :])
    axt.plot(range(len(x)), x, color="0.6", lw=1.0, zorder=1)
    axt.plot(range(len(x)), mu, color="k", lw=1.6, label="running mean (causal)", zorder=2)
    axt.fill_between(range(len(x)), mu - sd, mu + sd, color="k", alpha=0.10, zorder=0)
    # block shading + first-window dots
    for b in blocks:
        idxs = np.where(blk == b)[0]
        axt.axvspan(idxs[0] - 0.5, idxs[-1] + 0.5, color=(EASY_C if y[idxs[0]] == 0 else HIGH_C),
                    alpha=0.08, zorder=0)
        fi = first_idx[b]
        axt.scatter([fi], [x[fi]], s=55, color=(EASY_C if y[fi] == 0 else HIGH_C),
                    edgecolor="k", linewidth=0.6, zorder=3)
    axt.set_title(f"{TNAME[task]}  -  sub-{sub:03d} ses-{sess}  -  SLIDING causal z-norm of low-beta at each "
                  f"block's first window (8 s windows; distribution = last <={MAXWIN} windows)\ntop: whole "
                  f"low-beta trace (grey), sliding running mean (black) +/-1 sigma; dots = block-first windows "
                  f"(blue=Easy, red=High)", fontsize=11, fontweight="bold")
    axt.set_xlabel("window index (temporal order)"); axt.set_ylabel(f"low-beta (dB)")
    axt.legend(fontsize=8, loc="upper right")

    # ---- per-block distribution panels ----
    for k, b in enumerate(panel_blocks):
        ax = fig.add_subplot(gs[1 + k // ncol, k % ncol])
        i = first_idx[b]
        prec = x[max(0, i - MAXWIN):i]    # distribution = ONLY the last <=MAXWIN preceding windows
        cur = x[i]; m = mu[i]; s = sd[i]
        z = (cur - m) / s
        cond = "Easy" if y[i] == 0 else "High"; col = EASY_C if y[i] == 0 else HIGH_C
        ax.hist(prec, bins=min(12, max(5, len(prec) // 3)), color="0.75", edgecolor="white", density=True)
        ax.plot(prec, np.full_like(prec, 0), "|", color="0.4", markersize=8, markeredgewidth=1)  # rug
        ax.axvspan(m - s, m + s, color="0.5", alpha=0.12)
        ax.axvline(m, color="k", ls="--", lw=1.3)
        ax.axvline(cur, color=col, lw=2.6)
        ax.annotate(f"z = {z:+.2f}", xy=(cur, ax.get_ylim()[1] * 0.86), color=col, fontsize=10,
                    fontweight="bold", ha="left" if z >= 0 else "right",
                    xytext=(4 if z >= 0 else -4, 0), textcoords="offset points")
        ax.set_title(f"block {b}  ({cond})   n_prec={len(prec)}", fontsize=9.5, color=col, fontweight="bold")
        ax.set_yticks([]); ax.tick_params(labelsize=7)
        if k // ncol == nrow - 1:
            ax.set_xlabel("low-beta (dB)", fontsize=8)

    out = OUT / f"{task}_sub-{sub:03d}_ses-{sess}_lowbeta_causal_znorm.png"
    fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    return out


def main():
    picks = {t: sorted(random.sample(SUBJECTS, 3)) for t in TASKS}
    print("random participants per task:", {TNAME[t]: v for t, v in picks.items()})
    n = 0
    for task in TASKS:
        for sub in picks[task]:
            f = WIN / f"{task}_{sub:02d}a_{SIZE}.csv"
            if not f.exists():
                print(f"  missing {f.name}"); continue
            df = pd.read_csv(f)
            out = plot_recording(df, task, sub, "a")
            n += 1; print(f"  {out.name}")
    print(f"\nsaved {n} figures to {OUT.name}")


if __name__ == "__main__":
    main()
