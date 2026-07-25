"""generalization_byfeatureset_23062026.py

COPY of generalization_23062026.py (originals untouched) that runs ALL FOUR
generalization regimes (within-subject block-CV, cross-subject LOSO, cross-task
LOTO, cross-session) SEPARATELY for three feature sets:

    * eeg    -> EEG features only          (features_eeg_rest)
    * physio -> physiological features only (features_physio_rest_ecgclean)
    * both   -> EEG + physio concatenated

What is new vs generalization_23062026.py: nothing in the decoding logic - it is the
same leak-free pipeline (train-fit StandardScaler -> linear/RBF SVM, balanced
accuracy, whole units held out). The only addition is an outer loop over
FEATURE_SETS that sets within_subject_blockcv.FEATURE_SET and RE-LOADS the
recordings so each feature set is decoded on its own columns.
"""
import numpy as np

import within_subject_blockcv as W
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"

# reuse all the decoding machinery from the single-feature-set version
import generalization_23062026 as G
from generalization_23062026 import (
    load_all, load_index, load_index_bysession, cross_gen, frames,
    loso, loto, cross_session, TASK_ORDER,
)

FEATURE_SETS = ["eeg", "physio", "both"]


def run_for_featureset(fs):
    """Set the feature set, reload, and run all four regimes. Returns a results dict."""
    W.FEATURE_SET = fs
    recs = load_all()
    idx = load_index()
    idx_bs = load_index_bysession(recs)

    # within-subject block-CV (linear balanced accuracy per recording, grouped by task)
    bt = {}
    for d in recs:
        res = W.within_subject_block_cv(d)
        if not res.get("error"):
            bt.setdefault(d["task"], []).append(res["linear_balanced_accuracy"])
    within = {t: (float(np.mean(v)), len(v)) for t, v in bt.items()}
    allv = [x for v in bt.values() for x in v]
    within_total = (float(np.mean(allv)), len(allv)) if allv else (np.nan, 0)

    out = {"feature_set": fs, "n_rec": len(recs), "within": within, "within_total": within_total}
    for level in ("trial", "block"):
        out[("loso", level)] = loso(idx, level)          # (lin, rbf, n)
        out[("loto", level)] = loto(idx, level)
        out[("xses", level)] = cross_session(idx_bs, level)
    return out


def main():
    print(f"{'='*70}\nGENERALIZATION BY FEATURE SET (eeg / physio / both)\n{'='*70}")
    results = {}
    for fs in FEATURE_SETS:
        r = run_for_featureset(fs)
        results[fs] = r
        print(f"\n----- feature set: {fs}  ({r['n_rec']} recordings) -----")
        wt = r["within_total"]
        per = "  ".join(f"{t}={r['within'].get(t,(float('nan'),0))[0]:.3f}" for t in TASK_ORDER)
        print(f"  within-subject block-CV (linear): {per}  TOTAL={wt[0]:.3f} (n={wt[1]})")
        for level in ("trial", "block"):
            s = r[("loso", level)]; t = r[("loto", level)]; c = r[("xses", level)]
            print(f"  {level:<6} LOSO {s[0]:.3f}/{s[1]:.3f} (f={s[2]})   "
                  f"LOTO {t[0]:.3f}/{t[1]:.3f} (f={t[2]})   "
                  f"x-session {c[0]:.3f}/{c[1]:.3f} (f={c[2]})")
    return results


if __name__ == "__main__":
    main()
