"""decode_physio_block.py

Re-decode all FOUR generalization regimes comparing 8 s vs BLOCK-level physiology, so the
question "does better-estimated slow physiology help?" is answered apples-to-apples.

Feature sets evaluated (linear SVM, balanced accuracy, leak-free / whole blocks held out):
    eeg          - EEG only (unchanged, 8 s)
    physio_8s    - physio only, 8 s windows (the section-42 set)
    physio_block - physio only, WHOLE-BLOCK features (new)
    both_8s      - EEG + 8 s physio
    both_block   - EEG + whole-block physio

Regimes: within-subject block-CV (TOTAL), cross-subject LOSO, cross-task LOTO, cross-session.
Cross regimes reported at BLOCK level (matching the section-52 headline); within-subject is the
block-grouped CV. Saves _gen_physio_block_results.json + prints a comparison table.
NON-DESTRUCTIVE. Imports the existing engine + generalization helpers.
"""
import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import within_subject_blockcv as W
import generalization_25062026 as G

EEG_DIR  = W.OUTPUT_ROOT / "features_eeg_25062026"
PHYS_8S  = W.OUTPUT_ROOT / "features_physio_25062026"
PHYS_BLK = W.OUTPUT_ROOT / "features_physio_block_25062026"
OUT      = Path(r"C:\Users\USER\PycharmProjects\off_line_model")


def labels_all():
    return sorted(p.name[: -len("_eeg.csv")] for p in EEG_DIR.glob("*_eeg.csv"))


def load_recs(labels):
    recs = []
    for lab in labels:
        try:
            recs.append(W.load_recording_by_label(lab))
        except Exception:
            pass
    return recs


def within_total(recs):
    vals = []
    for d in recs:
        r = W.within_subject_block_cv(d)
        if not r.get("error"):
            vals.append(r["linear_balanced_accuracy"])
    return float(np.mean(vals)) if vals else float("nan")


def regimes_for(feature_set, eeg_dir, phys_dir, level="block"):
    W.FEATURE_SET = feature_set
    W.EEG_DIR = eeg_dir
    W.PHYSIO_DIR = phys_dir
    recs = load_recs(labels_all())
    within = within_total(recs)
    idx = {(d["subject"], d["task"]): d for d in recs if d["session"] == "ses-a"}
    idx_bs = {(d["subject"], d["task"], d["session"]): d for d in recs}
    s = G.loso(idx, level)
    t = G.loto(idx, level)
    c = G.cross_session(idx_bs, level)
    return {"within": within, "loso": s[0], "loto": t[0], "xsession": c[0],
            "loso_folds": s[2], "loto_folds": t[2], "xsession_folds": c[2], "n_recs": len(recs)}


def main():
    print(f"{'='*78}\nPHYSIO 8s vs BLOCK-LEVEL  -  all four regimes (linear, balanced acc, chance 0.50)\n{'='*78}")
    configs = [
        ("eeg",          "eeg",    EEG_DIR, PHYS_8S),
        ("physio_8s",    "physio", EEG_DIR, PHYS_8S),
        ("physio_block", "physio", EEG_DIR, PHYS_BLK),
        ("both_8s",      "both",   EEG_DIR, PHYS_8S),
        ("both_block",   "both",   EEG_DIR, PHYS_BLK),
    ]
    results = {}
    for name, fs, ed, pd_ in configs:
        if pd_ is not None and fs in ("physio", "both") and not pd_.exists():
            print(f"  {name:<13} SKIP - missing {pd_.name}")
            continue
        r = regimes_for(fs, ed, pd_)
        results[name] = r
        print(f"  {name:<13} within {r['within']:.3f} | LOSO {r['loso']:.3f} (f={r['loso_folds']}) | "
              f"LOTO {r['loto']:.3f} (f={r['loto_folds']}) | x-session {r['xsession']:.3f} (f={r['xsession_folds']})")

    print(f"\n{'-'*78}\nDELTAS (block - 8s):")
    for pair in (("physio_block", "physio_8s"), ("both_block", "both_8s")):
        a, b = pair
        if a in results and b in results:
            ra, rb = results[a], results[b]
            print(f"  {a:<13} vs {b:<11}  "
                  f"within {ra['within']-rb['within']:+.3f} | LOSO {ra['loso']-rb['loso']:+.3f} | "
                  f"LOTO {ra['loto']-rb['loto']:+.3f} | x-session {ra['xsession']-rb['xsession']:+.3f}")

    (OUT / "_gen_physio_block_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nsaved {OUT / '_gen_physio_block_results.json'}")


if __name__ == "__main__":
    main()
