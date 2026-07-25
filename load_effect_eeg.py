"""load_effect_eeg.py

Group-level EEG correlates of cognitive load (not single-trial decoding).

For each recording, compute the within-file mean of each workload EEG feature on
HARD vs EASY trials, take the difference (hard - easy), then test across all
recordings whether that difference is reliably non-zero and in the expected
direction. Single-trial decoding can be near chance while a group-level effect
is robust.

Expected from the cognitive-load EEG literature:
  frontal-midline theta : INCREASES with load (hard - easy > 0)
  posterior alpha       : DECREASES with load (hard - easy < 0)
  engagement index      : INCREASES with load
"""
import numpy as np
from scipy.stats import wilcoxon

import within_subject_blockcv as W

FEATURES = [
    ("workload_frontal_theta_power",   "frontal theta", "up"),
    ("workload_posterior_alpha_power", "posterior alpha", "down"),
    ("workload_low_beta_power",        "low beta", "?"),
    ("workload_theta_alpha_ratio",     "theta/alpha", "up"),
    ("workload_engagement_index",      "engagement idx", "up"),
]


def load_all():
    labels = [p.name[:-len("_eeg.csv")] for p in sorted(W.EEG_DIR.glob("*_eeg.csv"))]
    out = []
    for label in labels:
        try:
            out.append(W.load_recording_by_label(label))
        except Exception:
            pass
    return out


def main():
    recs = load_all()
    print(f"{'='*70}\nGROUP-LEVEL EEG LOAD EFFECT (hard - easy), per recording\n{'='*70}")
    print(f"  {len(recs)} recordings\n")
    print(f"  {'feature':<16} {'mean d(z)':>9} {'%expected':>10} {'n>0':>6} {'Wilcoxon p':>11}")
    for col, name, direction in FEATURES:
        diffs = []
        for d in recs:
            if col not in d["eeg_df"].columns:
                continue
            x = d["eeg_df"][col].to_numpy(dtype=float)
            y = np.asarray(d["y"], dtype=int)
            m = np.isfinite(x)
            e = x[m & (y == 0)]; h = x[m & (y == 1)]
            if e.size < 5 or h.size < 5:
                continue
            sd = np.std(x[m])
            if not np.isfinite(sd) or sd == 0:
                continue
            # within-recording standardized difference, so recordings are comparable
            diffs.append((h.mean() - e.mean()) / sd)
        diffs = np.array(diffs, dtype=float)
        if diffs.size < 5:
            print(f"  {name:<16}  (insufficient data)")
            continue
        mean_d = diffs.mean()
        n_pos = int((diffs > 0).sum())
        if direction == "up":
            pct = 100.0 * n_pos / diffs.size
        elif direction == "down":
            pct = 100.0 * (diffs.size - n_pos) / diffs.size
        else:
            pct = 100.0 * max(n_pos, diffs.size - n_pos) / diffs.size
        try:
            p = wilcoxon(diffs).pvalue
        except Exception:
            p = np.nan
        star = "  <-- consistent" if (pct >= 65 and p < 0.05) else ""
        print(f"  {name:<16} {mean_d:>9.3f} {pct:>9.0f}% {n_pos:>6} {p:>11.4f}{star}")

    print(f"\n  Reading: mean d(z) is the within-recording standardized (hard-easy) shift,")
    print(f"  averaged over recordings. %expected = fraction of recordings in the")
    print(f"  literature-predicted direction. Low Wilcoxon p + high %expected = a")
    print(f"  reliable group-level load effect even if single-trial decoding is weak.")


if __name__ == "__main__":
    main()
