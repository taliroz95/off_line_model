"""run_full_15072026.py  -  orchestrate the full 15072026 pipeline in order, with logging:
  1) preprocessing_15072026  (bids_edf -> batch_preprocessed_data_15072026, clean physio channels added)
  2) extract_eeg_15072026    (-> features_eeg_15072026)
  3) extract_physio_15072026 (-> features_physio_15072026, reads the pre-cleaned channels)
  4) generalization_15072026 (reads both feature sets)
Stops on the first stage that fails. Logs each stage to _run_full_15072026/. NON-DESTRUCTIVE."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DATA = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad")
PREP_OUT = DATA / "batch_preprocessed_data_15072026"
FEAT = DATA / "cross_generalisation_varica"
LOG = HERE / "_run_full_15072026"; LOG.mkdir(exist_ok=True)
PY = sys.executable

STAGES = [
    ("1_preprocessing", "preprocessing_15072026.py"),
    ("2_extract_eeg", "extract_eeg_15072026.py"),
    ("3_extract_physio", "extract_physio_15072026.py"),
    ("4_generalization", "generalization_15072026.py"),
]


def run(name, script):
    t0 = time.time()
    print(f"\n===== START {name}  ({time.strftime('%H:%M:%S')}) =====", flush=True)
    with open(LOG / f"{name}.out", "w", encoding="utf-8") as f:
        p = subprocess.run([PY, str(HERE / script)], stdout=f, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60.0
    print(f"===== END   {name}: exit {p.returncode} in {dt:.1f} min =====", flush=True)
    return p.returncode == 0


def count(glob_pat, root):
    return len(list(root.glob(glob_pat))) if root.exists() else 0


def main():
    print(f"Full 15072026 run started {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    for name, script in STAGES:
        ok = run(name, script)
        # progress snapshot
        if name == "1_preprocessing":
            n = count("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif", PREP_OUT)
            print(f"   preprocessed FIFs: {n}", flush=True)
            if n < 80:
                print("   TOO FEW FIFs - stopping.", flush=True); ok = False
        if name == "2_extract_eeg":
            print(f"   EEG feature CSVs: {count('*_eeg.csv', FEAT / 'features_eeg_15072026')}", flush=True)
        if name == "3_extract_physio":
            print(f"   physio feature CSVs: {count('*_physio.csv', FEAT / 'features_physio_15072026')}", flush=True)
        if not ok:
            (LOG / "DONE.marker").write_text(f"FAILED at {name}")
            print(f"\n*** STOPPED: {name} failed. See {LOG / (name + '.out')} ***", flush=True)
            return
    (LOG / "DONE.marker").write_text("ok")
    print(f"\n*** ALL DONE {time.strftime('%Y-%m-%d %H:%M:%S')} ***", flush=True)
    print(f"   preprocessed: {count('sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif', PREP_OUT)}", flush=True)
    print(f"   EEG feats: {count('*_eeg.csv', FEAT / 'features_eeg_15072026')}  "
          f"physio feats: {count('*_physio.csv', FEAT / 'features_physio_15072026')}", flush=True)


if __name__ == "__main__":
    main()
