"""da_ladder_trial.py

Extends the domain-adaptation ladder (da_ladder.py: none / z-norm / CORAL / OT) to the PER-TRIAL level
(each 8 s window = one sample, not block-averaged) and to three feature sets: EEG (191), physio (22),
EEG+physio (213). Cold-start (no target labels), LOSO + cross-session, linear SVM, balanced accuracy.
Reuses da_ladder.agg/da_one (methods identical). NON-DESTRUCTIVE.
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import da_ladder as DA
import calibration_benchmark as CB

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")


def load_trial(fs):
    recs = {}
    for ef in sorted(CB.EEG_DIR.glob("*_eeg.csv")):
        ed = pd.read_csv(ef)
        pf = CB.PHYS_DIR / ef.name.replace("_eeg.csv", "_physio.csv")
        pdf = pd.read_csv(pf) if pf.exists() else None
        n = min(len(ed), len(pdf)) if pdf is not None else len(ed)
        ecols = [c for c in ed.columns if c not in CB.META]
        pcols = [c for c in pdf.columns if c not in CB.META] if pdf is not None else []
        if fs == "eeg":
            X = ed[ecols].to_numpy(float)[:n]
        elif fs == "physio":
            if pdf is None:
                continue
            X = pdf[pcols].to_numpy(float)[:n]
        else:
            X = (np.concatenate([ed[ecols].to_numpy(float)[:n], pdf[pcols].to_numpy(float)[:n]], axis=1)
                 if pdf is not None else ed[ecols].to_numpy(float)[:n])
        y = ed["y"].to_numpy(int)[:n]
        X = X.astype(float)
        cm = np.nanmean(np.where(np.isfinite(X), X, np.nan), axis=0)
        cm = np.where(np.isfinite(cm), cm, 0.0)
        X = np.where(np.isfinite(X), X, cm)
        recs[(str(ed.subject.iloc[0]), str(ed.session.iloc[0]), str(ed.task.iloc[0]))] = \
            (np.nan_to_num(X), y)
    return recs


def main():
    res = {}
    print("PER-TRIAL cold-start (no target labels), balanced accuracy:")
    print(f"{'set':<8}{'regime':<15}{'none':>8}{'znorm':>8}{'CORAL':>8}{'OT':>8}")
    for fs in ("eeg", "both", "physio"):
        recs = load_trial(fs)
        res[fs] = {"loso": DA.agg(recs, "loso"), "cross_session": DA.agg(recs, "cross_session")}
        for reg in ("loso", "cross_session"):
            r = res[fs][reg]
            print(f"{fs:<8}{reg:<15}{str(r['none']):>8}{str(r['znorm']):>8}"
                  f"{str(r['coral']):>8}{str(r['ot']):>8}")
    (HERE / "_da_ladder_trial_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nsaved _da_ladder_trial_results.json")


if __name__ == "__main__":
    main()
