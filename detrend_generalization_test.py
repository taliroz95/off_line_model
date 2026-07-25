"""detrend_generalization_test.py  (standalone; does not modify any existing script)

Applies a simple within-session LINEAR detrend (per recording, vs block position,
label-free, keeps the level) to the feature frames, then runs all four generalization
regimes on ORIGINAL vs DETRENDED features and compares the numbers.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import within_subject_blockcv as W
import generalization_23062026 as G
W.FEATURE_SET = "both"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"
ORDER = 1
PNG = r"C:\Users\USER\PycharmProjects\off_line_model\_detrend_generalization.png"


def detrend_recording(d, order=ORDER):
    """Remove a low-order trend vs block position from each feature column of this
    recording, keeping the column mean (level). Label-free -> safe in every regime."""
    block = np.asarray(d["block"], float)
    t = block - block.mean()
    A = np.vander(t, N=order + 1, increasing=True)   # cols: 1, t, t^2, ...
    for key in ("eeg_df", "phys_df"):
        df = d.get(key)
        if df is None:
            continue
        Xv = df.to_numpy(float).copy()
        for j in range(Xv.shape[1]):
            f = Xv[:, j]; ok = np.isfinite(f)
            if ok.sum() <= order + 1:
                continue
            beta, *_ = np.linalg.lstsq(A[ok], f[ok], rcond=None)
            trend_nonconst = A @ beta - beta[0]      # slope*t (+ quad*t^2); keeps mean
            Xv[:, j] = f - trend_nonconst
        d[key] = pd.DataFrame(Xv, columns=df.columns, index=df.index)
    return d


def run_all(recs):
    idx_a = {(d["subject"], d["task"]): d for d in recs if d["session"] == "ses-a"}
    idx_bs = {(d["subject"], d["task"], d["session"]): d for d in recs}
    wvals = [W.within_subject_block_cv(d).get("linear_balanced_accuracy", np.nan) for d in recs]
    within = float(np.nanmean([v for v in wvals if np.isfinite(v)]))
    out = {"within": within}
    for level in ("trial", "block"):
        out[("loso", level)] = G.loso(idx_a, level)        # (lin, rbf, n)
        out[("loto", level)] = G.loto(idx_a, level)
        out[("xses", level)] = G.cross_session(idx_bs, level)
    return out


def main():
    recs_orig = G.load_all()
    recs_detr = [detrend_recording(copy.deepcopy(d)) for d in recs_orig]
    print(f"{len(recs_orig)} recordings; detrend order={ORDER}\n")

    R0 = run_all(recs_orig)
    R1 = run_all(recs_detr)

    def line(name, a, b):
        print(f"  {name:<26} {a:.3f} -> {b:.3f}   ({b-a:+.3f})")

    print("WITHIN-SUBJECT (block-CV, linear):")
    line("within total", R0["within"], R1["within"])
    print("\nCROSS regimes (linear):")
    rows = []
    for reg, nm in [("loso", "Cross-subject LOSO"), ("loto", "Cross-task LOTO"), ("xses", "Cross-session")]:
        for level in ("trial", "block"):
            a = R0[(reg, level)][0]; b = R1[(reg, level)][0]
            line(f"{nm} - {level}", a, b)
            rows.append((nm, level, a, b))

    # bar plot: block-level linear, original vs detrended, per regime
    regimes = ["Within-subject", "Cross-subject\nLOSO", "Cross-task\nLOTO", "Cross-session"]
    orig = [R0["within"], R0[("loso", "block")][0], R0[("loto", "block")][0], R0[("xses", "block")][0]]
    detr = [R1["within"], R1[("loso", "block")][0], R1[("loto", "block")][0], R1[("xses", "block")][0]]
    x = np.arange(len(regimes)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - w/2, orig, w, label="original", color="#7F8C8D", edgecolor="black")
    b2 = ax.bar(x + w/2, detr, w, label="detrended", color="#27AE60", edgecolor="black")
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width()/2, bb.get_height() + 0.004, f"{bb.get_height():.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.axhline(0.5, color="gray", ls="--", lw=1.0, label="chance")
    ax.set_xticks(x); ax.set_xticklabels(regimes, fontsize=9)
    ax.set_ylim(0.40, 0.70); ax.set_ylabel("balanced accuracy (block, linear)")
    ax.set_title(f"Does within-session detrending help? original vs detrended (order={ORDER})", fontsize=11)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(PNG, dpi=150); plt.close(fig)
    print(f"\nsaved {PNG}")


if __name__ == "__main__":
    main()
