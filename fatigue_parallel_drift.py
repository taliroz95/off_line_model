"""fatigue_parallel_drift.py

Load-vs-fatigue dissociation, figure 1 of 2: the PARALLEL-DRIFT figure.
Posterior alpha (dB vs rest) across the 8 blocks, Easy blocks vs High blocks. If BOTH conditions
drift upward across the session (fatigue / time-on-task) while the High<Easy gap stays roughly
constant (load), the two effects are dissociable and additive.

Reads only the existing features_eeg_25062026 CSVs (workload_posterior_alpha_power, block, y).
Between-subject SEM = SD across the 12 subjects' per-block means / sqrt(n). NON-DESTRUCTIVE.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EEG_DIR = E.OUTPUT_ROOT / "features_eeg_25062026"
ALPHA = "workload_posterior_alpha_power"
EASY_C, HIGH_C = "#2C6FB5", "#E07B2A"   # Easy blue, High orange

def load():
    rows = []
    for f in sorted(EEG_DIR.glob("*_eeg.csv")):
        d = pd.read_csv(f, usecols=lambda c: c in
                        {"subject", "session", "task", "block", "y", ALPHA})
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main():
    df = load()
    df = df[np.isfinite(df[ALPHA])]
    # per-subject per-block mean (pooled over that subject's tasks & sessions)
    sub_block = df.groupby(["subject", "block"])[ALPHA].mean().reset_index()
    # the (deterministic) condition of each block position
    cond = df.groupby("block")["y"].agg(lambda s: int(round(s.mean()))).to_dict()
    blocks = sorted(cond)   # 1..8

    mean_b, sem_b = {}, {}
    for b in blocks:
        v = sub_block.loc[sub_block["block"] == b, ALPHA].to_numpy()
        mean_b[b] = float(np.mean(v))
        sem_b[b] = float(np.std(v, ddof=1) / np.sqrt(len(v)))
    easy_b = [b for b in blocks if cond[b] == 0]
    high_b = [b for b in blocks if cond[b] == 1]

    def fit(bs):
        x = np.array(bs, float); y = np.array([mean_b[b] for b in bs])
        m, c = np.polyfit(x, y, 1)
        return m, c
    em, ec = fit(easy_b); hm, hc = fit(high_b)
    gap = np.mean([mean_b[b] for b in high_b]) - np.mean([mean_b[b] for b in easy_b])
    gap_first = (np.mean([mean_b[b] for b in high_b if b <= 4]) -
                 np.mean([mean_b[b] for b in easy_b if b <= 4]))
    gap_last = (np.mean([mean_b[b] for b in high_b if b >= 5]) -
                np.mean([mean_b[b] for b in easy_b if b >= 5]))
    # overall drift (all 8 blocks vs position)
    allm, _ = np.polyfit(np.array(blocks, float), [mean_b[b] for b in blocks], 1)

    print(f"subjects={sub_block['subject'].nunique()}  blocks={blocks}")
    print(f"condition per block: {cond}")
    print("\nposterior alpha (dB vs rest) mean +/- SEM per block:")
    for b in blocks:
        print(f"  block {b} ({'High' if cond[b] else 'Easy'}): {mean_b[b]:+.3f} +/- {sem_b[b]:.3f}")
    print(f"\nEasy trend  slope = {em:+.3f} dB/block")
    print(f"High trend  slope = {hm:+.3f} dB/block")
    print(f"overall drift slope (all 8) = {allm:+.3f} dB/block")
    print(f"High-Easy gap: overall {gap:+.3f} | first half {gap_first:+.3f} | second half {gap_last:+.3f} dB")

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for b in blocks:
        c = HIGH_C if cond[b] else EASY_C
        ax.errorbar(b, mean_b[b], yerr=sem_b[b], fmt="o", color=c, ms=8, capsize=3, zorder=3)
    xs = np.linspace(1, 8, 100)
    ax.plot(xs, em * xs + ec, "--", color=EASY_C, lw=1.8, label=f"Easy trend ({em:+.2f} dB/block)")
    ax.plot(xs, hm * xs + hc, "--", color=HIGH_C, lw=1.8, label=f"High trend ({hm:+.2f} dB/block)")
    # legend proxies for the points
    ax.scatter([], [], color=EASY_C, s=64, label="Easy block")
    ax.scatter([], [], color=HIGH_C, s=64, label="High block")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Block position (session order)")
    ax.set_ylabel("Posterior alpha power (dB)\n(relative to rest)")
    ax.set_title("Posterior alpha across the session: Easy vs High blocks")
    ax.set_xticks(blocks)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out = HERE / "_fatigue_parallel_drift.png"
    fig.savefig(out, dpi=170)
    print(f"\nsaved {out.name}")


if __name__ == "__main__":
    main()
