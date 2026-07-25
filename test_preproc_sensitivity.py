"""test_preproc_sensitivity.py

Empirical check: does a meaningful preprocessing change move the LEAK-FREE
within-subject decoding?

Variant tested: muscle-IC removal DISABLED (the one ICA step that touches the
beta band the features use). ICA is seeded (random_state=42), so the current
pipeline reproduces the existing FIFs exactly -> the existing block-CV results
are the valid "current" baseline; only the tweaked variant is re-run here.

Pipeline: re-preprocess 3 nback ses-a files with muscle removal off ->
extract EEG+physio features -> leak-free block-CV -> compare to the current
per-recording results.
"""
import os
import sys
os.environ.setdefault("MPLBACKEND", "Agg")
# The preprocessing module prints Unicode (box-drawing / check marks); make stdout
# tolerant so it does not crash when captured to a non-UTF-8 stream on Windows.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from mne.preprocessing import ICA

BASE   = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad")
EDF_ROOT = BASE / "Subjects" / "bids_edf"
EDFS = [
    EDF_ROOT / "sub-001/ses-a/eeg/sub-001_ses-a_task-nback_run-01_eeg.edf",
    EDF_ROOT / "sub-002/ses-a/eeg/sub-002_ses-a_task-nback_run-01_eeg.edf",
    EDF_ROOT / "sub-003/ses-a/eeg/sub-003_ses-a_task-nback_run-01_eeg.edf",
]
TMP      = BASE / "_preproc_sensitivity"
FIF_OUT  = TMP / "nomuscle_fif"
EEG_OUT  = TMP / "features_eeg"
PHYS_OUT = TMP / "features_physio"
BASELINE_CSV = BASE / "cross_generalisation_varica" / "within_subject_blockcv" / "per_recording.csv"


def stage1_preprocess():
    print("\n" + "=" * 72 + "\nSTAGE 1: tweaked preprocessing (muscle-IC removal DISABLED)\n" + "=" * 72)
    import preprocessing_autobatch_28052026_final as P

    # Monkeypatch: make muscle detection return nothing -> no muscle ICs excluded.
    def _no_muscle(self, inst, *a, **k):
        n = int(getattr(self, "n_components_", 0) or 0)
        return [], np.zeros(n)
    ICA.find_bads_muscle = _no_muscle

    FIF_OUT.mkdir(parents=True, exist_ok=True)
    for edf in EDFS:
        if not edf.exists():
            print(f"  MISSING EDF: {edf}")
            continue
        P.preprocess_file(str(edf), str(FIF_OUT), ica_qc_property_mode="none")


def stage2_extract():
    print("\n" + "=" * 72 + "\nSTAGE 2: extract features from tweaked FIFs\n" + "=" * 72)
    import extract_eeg_features as E
    import extract_physio_features as Ph
    E.EEG_DIR = EEG_OUT
    Ph.PHYSIO_DIR = PHYS_OUT
    fifs = sorted(FIF_OUT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"  {len(fifs)} tweaked FIF(s) to process")
    for f in fifs:
        E.process_and_save(f)
        Ph.process_and_save(f)


def stage3_compare():
    print("\n" + "=" * 72 + "\nSTAGE 3: leak-free block-CV  --  CURRENT vs TWEAK (muscle off)\n" + "=" * 72)
    import within_subject_blockcv as W
    W.EEG_DIR = EEG_OUT
    W.PHYSIO_DIR = PHYS_OUT

    base = pd.read_csv(BASELINE_CSV).set_index("label")
    labels = [p.name[: -len("_eeg.csv")] for p in sorted(EEG_OUT.glob("*_eeg.csv"))]

    print(f"\n  {'label':<14} {'CUR lin':>8} {'TWK lin':>8}   {'CUR rbf':>8} {'TWK rbf':>8}")
    rows = []
    for lab in labels:
        d = W.load_recording_by_label(lab)
        res = W.within_subject_block_cv(d)
        cl = float(base.loc[lab, "linear_balanced_accuracy"]) if lab in base.index else np.nan
        cr = float(base.loc[lab, "rbf_balanced_accuracy"]) if lab in base.index else np.nan
        tl, tr = res.get("linear_balanced_accuracy", np.nan), res.get("rbf_balanced_accuracy", np.nan)
        print(f"  {lab:<14} {cl:>8.3f} {tl:>8.3f}   {cr:>8.3f} {tr:>8.3f}")
        rows.append((lab, cl, tl, cr, tr))

    arr = np.array([[r[1], r[2], r[3], r[4]] for r in rows], dtype=float)
    m = np.nanmean(arr, axis=0)
    print(f"  {'MEAN':<14} {m[0]:>8.3f} {m[1]:>8.3f}   {m[2]:>8.3f} {m[3]:>8.3f}")
    dlin = m[1] - m[0]; drbf = m[3] - m[2]
    print(f"\n  Delta (tweak - current):  linear {dlin:+.3f}   rbf {drbf:+.3f}")
    print("\n  READ-OUT: if the deltas are small (~+/-0.02), a real preprocessing")
    print("  change does NOT move the leak-free signal -> preprocessing is not the")
    print("  bottleneck. Large positive deltas would mean it is worth improving.")


if __name__ == "__main__":
    stage1_preprocess()
    stage2_extract()
    stage3_compare()
    print("\nDONE.")
