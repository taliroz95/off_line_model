"""baseline_vectors.py

Cache the ABSOLUTE resting-baseline feature vector per recording (Appel et al. 2018's f_s: the
instruction/rest-phase feature vector used for the cross-subject baseline-similarity). Runs one pass
over the 96 baseline FIFs, computing the SAME EEG (191) and physio (22) features on the ~30 s rest
segment (absolute, NOT dB-referenced). Keyed by (subject, session, task) using the feature-CSV
convention so it aligns with stage_harness.load. NON-DESTRUCTIVE -> _baseline_eeg_vectors.csv /
_baseline_physio_vectors.csv
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E
import extract_physio_25062026 as P

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")


def main():
    fifs = sorted(Path(E.PREPROCESSED_ROOT).rglob("*_desc-preprocessed_eeg.fif"))
    print(f"{len(fifs)} preprocessed FIFs")
    eeg_rows, phys_rows = [], []
    for i, f in enumerate(fifs, 1):
        subject, session, task, _ = E.parse_bids_stem(f)
        bfif = E._baseline_fif_path(f)
        if bfif is None or not bfif.exists():
            print(f"  [{i}] no baseline FIF for {f.name}")
            continue
        key = {"subject": subject, "session": session, "task": task}
        try:
            ev = E.compute_baseline_eeg_features(bfif)
            eeg_rows.append({**key, **ev.to_dict()})
        except Exception as exc:
            print(f"  [{i}] EEG baseline fail {f.name}: {exc}")
        try:
            pv = P.compute_baseline_physio_features(bfif)
            phys_rows.append({**key, **pv.to_dict()})
        except Exception as exc:
            print(f"  [{i}] physio baseline fail {f.name}: {exc}")
        if i % 12 == 0:
            print(f"  ...{i}/{len(fifs)}")
    pd.DataFrame(eeg_rows).to_csv(HERE / "_baseline_eeg_vectors.csv", index=False)
    pd.DataFrame(phys_rows).to_csv(HERE / "_baseline_physio_vectors.csv", index=False)
    print(f"saved _baseline_eeg_vectors.csv ({len(eeg_rows)}), "
          f"_baseline_physio_vectors.csv ({len(phys_rows)})")
    if eeg_rows:
        print("sample key:", {k: eeg_rows[0][k] for k in ("subject", "session", "task")})


if __name__ == "__main__":
    main()
