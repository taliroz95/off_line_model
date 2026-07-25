"""run_extraction_on_simulated.py

Runs the CURRENT feature-extraction scripts (extract_eeg_features_rest.py and
extract_physio_features_rest_ecgclean.py) on the simulated unit-test dataset,
writing the outputs to SEPARATE folders inside the simulated-dataset directory so
the real feature folders are never touched.

The simulated resting baseline is exactly 8 s (= one trial window). For this test
we use the WHOLE 8 s baseline as the reference, so BASELINE_TRIM_SEC is overridden
to 0 at runtime (with a 0 s trim and an 8 s baseline, build_baseline_windows yields
a single window spanning the whole 8 s). This is a runtime override only - the real
scripts keep their 3 s trim, which is appropriate for the real ~20-30 s rests.

Blind test: this script only reads the simulated FIFs + R-peak sidecars. It does
NOT read any ground_truth_* file or the validator.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import importlib.util

SIM = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\simulated_feature_unit_test_dataset\simulated_feature_unit_test_dataset")
DATA = SIM / "simulation_batch_preprocessed_data_rest_20062026"
SRC = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
OUT_EEG = SIM / "extracted_features_eeg_rest"
OUT_PHYS = SIM / "extracted_features_physio_rest_ecgclean"


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, str(SRC / fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    fifs = sorted(DATA.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"Found {len(fifs)} task FIFs under {DATA.name}", flush=True)

    ee = load("ee", "extract_eeg_features_rest.py")
    ee.PREPROCESSED_ROOT = DATA
    ee.EEG_DIR = OUT_EEG
    ee.BASELINE_TRIM_SEC = 0.0          # use the whole 8 s baseline for this test
    print(f"\n{'#'*70}\n# EEG -> {OUT_EEG}  (BASELINE_TRIM_SEC=0, whole 8 s)\n{'#'*70}", flush=True)
    for fif in fifs:
        try:
            ee.process_and_save(fif)
        except Exception as exc:
            print(f"  WARNING {fif.name}: {exc}", flush=True)

    pe = load("pe", "extract_physio_features_rest_ecgclean.py")
    pe.PREPROCESSED_ROOT = DATA
    pe.PHYSIO_DIR = OUT_PHYS
    pe.BASELINE_TRIM_SEC = 0.0          # use the whole 8 s baseline for this test
    print(f"\n{'#'*70}\n# PHYSIO -> {OUT_PHYS}  (BASELINE_TRIM_SEC=0, whole 8 s)\n{'#'*70}", flush=True)
    for fif in fifs:
        try:
            pe.process_and_save(fif)
        except Exception as exc:
            print(f"  WARNING {fif.name}: {exc}", flush=True)

    n_eeg = len(list(OUT_EEG.glob("*.csv"))) if OUT_EEG.exists() else 0
    n_phys = len(list(OUT_PHYS.glob("*.csv"))) if OUT_PHYS.exists() else 0
    print(f"\nDONE: EEG {n_eeg} csv, PHYSIO {n_phys} csv", flush=True)


if __name__ == "__main__":
    main()
