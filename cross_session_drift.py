"""cross_session_drift.py

Does the within-session feature drift CONTINUE across sessions, or RESET?
Compares the per-block trajectory of a few EEG features and GSR across session 1
(ses-a) and session 2 (ses-b).

Each (subject, session) feature series is z-scored WITHIN that session/subject
first - this removes the between-session electrode/setup offset and scale, so we
compare the SHAPE of the within-session drift (not absolute levels, which are
dominated by re-gelling electrodes on a different day).

Read-out per feature:
  drift_a, drift_b  = z[block8] - z[block1] for each session (size & direction of drift)
  corr(a,b)         = correlation of the two sessions' block trajectories (high =
                      the SAME drift shape re-appears each session -> RESET & re-drift)
  b1 vs a1 / a8     = is ses-b's block-1 (z) nearer ses-a's block-1 (RESET) or
                      ses-a's block-8 (CONTINUATION)?
"""
import numpy as np
import pandas as pd

import within_subject_blockcv as W
W.FEATURE_SET = "both"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg"        # original (both sessions, 8 subjects)
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio"

FEATURES = [
    ("workload_posterior_alpha_power", "posterior alpha"),
    ("workload_frontal_theta_power",   "frontal theta"),
    ("workload_theta_alpha_ratio",     "theta/alpha ratio"),
    ("gsr_mean_SCL",                   "GSR SCL"),
]
BLOCKS = list(range(1, 9))


def load_all():
    recs = []
    for p in sorted(W.EEG_DIR.glob("*_eeg.csv")):
        try:
            recs.append(W.load_recording_by_label(p.name[: -len("_eeg.csv")]))
        except Exception:
            pass
    return recs


def _z(x):
    x = np.asarray(x, float); m = np.isfinite(x)
    if m.sum() < 2:
        return np.full_like(x, np.nan)
    mu, sd = np.nanmean(x[m]), np.nanstd(x[m])
    return (x - mu) / sd if sd > 0 else np.zeros_like(x)


def per_block_z(d, col):
    feat = W.feature_frame(d)
    if col not in feat.columns:
        return None
    z = _z(feat[col].to_numpy(float))            # z within this recording/session
    block = np.asarray(d["block"], int)
    return {b: float(np.nanmean(z[block == b])) for b in np.unique(block)}


def main():
    recs = load_all()
    sess = {r["session"] for r in recs}
    nsub = len({r["subject"] for r in recs})
    print(f"{'='*72}\nCROSS-SESSION DRIFT: ses-a vs ses-b ({len(recs)} recs, {nsub} subjects)\n{'='*72}")

    for col, name in FEATURES:
        # collect per-block z trajectories, grouped by session, averaged over recordings
        traj = {"ses-a": {b: [] for b in BLOCKS}, "ses-b": {b: [] for b in BLOCKS}}
        for r in recs:
            if r["session"] not in traj:
                continue
            pb = per_block_z(r, col)
            if pb is None:
                continue
            for b in BLOCKS:
                if b in pb and np.isfinite(pb[b]):
                    traj[r["session"]][b].append(pb[b])
        a = np.array([np.mean(traj["ses-a"][b]) if traj["ses-a"][b] else np.nan for b in BLOCKS])
        b = np.array([np.mean(traj["ses-b"][b]) if traj["ses-b"][b] else np.nan for b in BLOCKS])
        m = np.isfinite(a) & np.isfinite(b)
        drift_a = a[m][-1] - a[m][0]; drift_b = b[m][-1] - b[m][0]
        corr = np.corrcoef(a[m], b[m])[0, 1] if m.sum() >= 3 else np.nan
        d_b1_a1 = abs(b[m][0] - a[m][0]); d_b1_a8 = abs(b[m][0] - a[m][-1])
        verdict = "RESET (b1~a1)" if d_b1_a1 < d_b1_a8 else "CONTINUATION (b1~a8)"

        print(f"\n  {name}  ({col})")
        print("    block:   " + " ".join(f"{x:>2}" for x in BLOCKS))
        print("    ses-a z: " + " ".join((f"{v:+.2f}" if np.isfinite(v) else "  . ") for v in a))
        print("    ses-b z: " + " ".join((f"{v:+.2f}" if np.isfinite(v) else "  . ") for v in b))
        print(f"    drift (z[last]-z[first]):  ses-a={drift_a:+.2f}  ses-b={drift_b:+.2f}")
        print(f"    trajectory corr(ses-a, ses-b) = {corr:+.2f}")
        print(f"    ses-b block1 closer to ses-a block1 (|d|={d_b1_a1:.2f}) vs block8 "
              f"(|d|={d_b1_a8:.2f})  ->  {verdict}")

    print(f"\n  NOTE: z-scored WITHIN each session, so this compares drift SHAPE, not absolute level "
          f"(absolute EEG/GSR differs by session due to electrode setup). A sharper absolute test needs "
          f"rest-referenced (baseline-corrected) features for ses-b too.")


if __name__ == "__main__":
    main()
