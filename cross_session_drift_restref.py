"""cross_session_drift_restref.py

Clean version of the cross-session drift check (sharpens section 24).

Uses the REST-REFERENCED (baseline-corrected) features now available for BOTH
sessions: every block is expressed relative to THAT session's own 30 s resting
baseline (dB for band powers, difference for ratios / GSR). Because the
per-session electrode/setup offset is removed by each session's own rest, the
ABSOLUTE block levels are now comparable across sessions - so we can finally ask:

  is ses-b block-1 at the same elevation-above-rest as ses-a block-1 (RESET),
  or as ses-a block-8 (CONTINUATION)?

Outputs a 2x2 plot (mean +/- SEM across subjects) and a per-feature verdict.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import within_subject_blockcv as W
W.FEATURE_SET = "both"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"

PNG = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_cross_session_restref.png")
FEATURES = [
    ("workload_posterior_alpha_power", "Posterior alpha  (dB vs rest)", 1.0),
    ("workload_frontal_theta_power",   "Frontal theta  (dB vs rest)", 1.0),
    ("workload_theta_alpha_ratio",     "Theta/alpha ratio  (vs rest)", 1.0),
    ("gsr_mean_SCL",                   "GSR SCL  (uS vs rest)", 1e6),   # Siemens -> microSiemens
]


def load_all():
    recs = []
    for p in sorted(W.EEG_DIR.glob("*_eeg.csv")):
        try:
            recs.append(W.load_recording_by_label(p.name[: -len("_eeg.csv")]))
        except Exception:
            pass
    return recs


def per_block(d, col):
    feat = W.feature_frame(d)
    if col not in feat.columns:
        return None
    x = feat[col].to_numpy(float); block = np.asarray(d["block"], int)
    return {int(b): float(np.nanmean(x[block == b])) for b in np.unique(block)}


def main():
    recs = load_all()
    nsub = len({r["subject"] for r in recs})
    print(f"{'='*72}\nREST-REFERENCED CROSS-SESSION DRIFT  ({len(recs)} recs, {nsub} subjects)\n{'='*72}")

    # subject x session x block table (per subject = mean over that subject's tasks)
    tables = {}
    for col, _, scale in FEATURES:
        rows = []
        for d in recs:
            pb = per_block(d, col)
            if pb is None:
                continue
            for b, v in pb.items():
                if np.isfinite(v):
                    rows.append((d["subject"], d["session"], b, v * scale))
        df = pd.DataFrame(rows, columns=["subject", "session", "block", "val"])
        tables[col] = df.groupby(["subject", "session", "block"])["val"].mean().reset_index()

    # QC: flag implausible per-recording values (esp. GSR) and report them
    print("\n  QC - extreme per-subject values (|GSR| > 30 uS or |EEG| > 8):")
    flagged = False
    for col, name, scale in FEATURES:
        g = tables[col]
        thr = 30 if col == "gsr_mean_SCL" else 8
        ext = g[np.abs(g["val"]) > thr]
        for _, r in ext.iterrows():
            flagged = True
            print(f"    {name.split('  ')[0]:<18} {r['subject']} {r['session']} block{int(r['block'])}: {r['val']:.1f}")
    if not flagged:
        print("    none")
    # robust group aggregation (median) is used below so these outliers don't distort the result.

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    print(f"\n  {'feature':<20}{'a:blk1':>8}{'a:last':>8}{'b:blk1':>8}  verdict (median; b1 nearer a1=RESET / a8=CONTINUE)")
    for ax, (col, name, scale) in zip(axes.ravel(), FEATURES):
        g = tables[col]
        for sess, color in [("ses-a", "#1F3B73"), ("ses-b", "#C0392B")]:
            sub = g[g.session == sess]
            m = sub.groupby("block")["val"].median()
            q1 = sub.groupby("block")["val"].quantile(0.25)
            q3 = sub.groupby("block")["val"].quantile(0.75)
            ax.plot(m.index.values, m.values, marker="o", color=color, label=sess)
            ax.fill_between(m.index.values, q1.values, q3.values, color=color, alpha=0.15)
        ax.axhline(0, color="gray", lw=0.8, ls="--")     # 0 = that session's rest
        ax.set_title(name, fontsize=10); ax.set_xlabel("block"); ax.set_ylabel("relative to rest")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)

        a = g[g.session == "ses-a"].groupby("block")["val"].median()
        b = g[g.session == "ses-b"].groupby("block")["val"].median()
        last = max(a.index)
        a1, a8, b1 = a.get(1, np.nan), a.get(last, np.nan), b.get(1, np.nan)
        d_a1, d_a8 = abs(b1 - a1), abs(b1 - a8)
        verdict = "RESET (b1~a1)" if d_a1 < d_a8 else "CONTINUATION (b1~a8)"
        # per-subject paired count
        piv = g.pivot_table(index="subject", columns=["session", "block"], values="val")
        n_reset = n_tot = 0
        for s, row in piv.iterrows():
            try:
                sa1, sa8, sb1 = row[("ses-a", 1)], row[("ses-a", last)], row[("ses-b", 1)]
            except KeyError:
                continue
            if np.isfinite(sa1) and np.isfinite(sa8) and np.isfinite(sb1):
                n_tot += 1
                if abs(sb1 - sa1) < abs(sb1 - sa8):
                    n_reset += 1
        print(f"  {name.split('  ')[0]:<20}{a1:>8.2f}{a8:>8.2f}{b1:>8.2f}  {verdict}  "
              f"[{n_reset}/{n_tot} subjects RESET]")

    fig.suptitle("Per-block features relative to each session's resting baseline "
                 "(median, shaded = 25-75th percentile across subjects)\n"
                 "ses-a vs ses-b; 0 = that session's rest", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(str(PNG), dpi=150)
    plt.close(fig)
    print(f"\n  Plot saved: {PNG}")


if __name__ == "__main__":
    main()
