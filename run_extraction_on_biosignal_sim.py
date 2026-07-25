"""run_extraction_on_biosignal_sim.py

Runs the CURRENT extractors on the new 1200 Hz biosignal-methods simulation package,
writing outputs to SEPARATE folders inside that package (real features untouched).
Uses DEFAULT settings (the simulated baseline is a clean, stationary 60 s, so the
3 s trim + windowed baseline are fine and this also exercises the 1200->300 Hz
EEG resampling branch). Reads only simulated FIFs + rpeak sidecars.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import importlib.util

PKG = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\simulated_biosignal_methods_package\simulation_biosignal_methods")
SRC = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
OUT_EEG = PKG / "extracted_features_eeg_rest"
OUT_PHYS = PKG / "extracted_features_physio_rest_ecgclean"


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, str(SRC / fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    fifs = sorted(PKG.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"Found {len(fifs)} task FIFs", flush=True)

    ee = load("ee", "extract_eeg_features_rest.py")
    ee.PREPROCESSED_ROOT = PKG
    ee.EEG_DIR = OUT_EEG
    print(f"\n{'#'*70}\n# EEG -> {OUT_EEG.name}\n{'#'*70}", flush=True)
    for fif in fifs:
        try:
            ee.process_and_save(fif)
        except Exception as exc:
            print(f"  WARNING {fif.name}: {exc}", flush=True)

    pe = load("pe", "extract_physio_features_rest_ecgclean.py")
    pe.PREPROCESSED_ROOT = PKG
    pe.PHYSIO_DIR = OUT_PHYS
    print(f"\n{'#'*70}\n# PHYSIO -> {OUT_PHYS.name}\n{'#'*70}", flush=True)
    for fif in fifs:
        try:
            pe.process_and_save(fif)
        except Exception as exc:
            print(f"  WARNING {fif.name}: {exc}", flush=True)

    n_e = len(list(OUT_EEG.glob('*.csv'))) if OUT_EEG.exists() else 0
    n_p = len(list(OUT_PHYS.glob('*.csv'))) if OUT_PHYS.exists() else 0
    print(f"\nDONE: EEG {n_e} csv, PHYSIO {n_p} csv", flush=True)


if __name__ == "__main__":
    main()
