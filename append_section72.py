"""append_section72.py - Section 72: corrupted-channel masking robustness (honest physiology). Reads
the unmasked and masked Stage-1/2/3 result files. Stand-alone opening paragraph. NON-DESTRUCTIVE."""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import prov

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
S1 = json.load(open(HERE / "_stage1_results.json"))
S1M = json.load(open(HERE / "_stage1_masked_results.json"))
S2 = json.load(open(HERE / "_stage2_block_results.json"))
S2M = json.load(open(HERE / "_stage2_block_masked_results.json"))
S3 = json.load(open(HERE / "_stage3_results.json"))
S3M = json.load(open(HERE / "_stage3_masked_results.json"))


def arrow(a, b):
    return f"{a} -> {b}"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("72.") for p in d.paragraphs):
        raise SystemExit("Section 72 already present.")

    d.add_heading("72. Corrupted-channel masking: are the cross-subject physiology numbers real, and "
                  "what happens to EEG+physio when the bad channels are removed?", level=1)
    prov.opening(d)
    prov.raw(d); prov.preprocessing(d)
    prov.windowing(d, "the block level")
    prov.features(d); prov.baseline(d)

    prov.stephead(d, 6, "This section's processing - masking the corrupted physiological channels")
    prov.sub(d, "6.1", "The problem", "the preprocessing chooses the better of the two ECG and the two "
             "GSR channels by a neurokit2 quality score, but it has NO absolute quality gate - if BOTH "
             "channels of a recording are unusable it still keeps the 'best' bad one. Some recordings "
             "therefore carry physiologically impossible signals; the clearest is subject 004's ses-b "
             "GSR, whose baseline-referenced skin-conductance level reaches thousands of microsiemens "
             "(real EDA is single-digit microsiemens), i.e. a disconnected/saturated sensor.")
    prov.sub(d, "6.2", "The mask", "for each recording whose selected ECG or GSR channel fails a "
             "plausibility check, the affected physiological features are blanked out (eight recordings "
             "for GSR, including all of subject 004 ses-b; six for ECG, mostly subject 007), producing "
             "a parallel MASKED physio feature set; the EEG features are untouched.")
    prov.sub(d, "6.3", "The test", "re-run the physio-only and EEG+physio cells of the classifier "
             "comparison (linear SVM and Extra-Trees), the domain-adaptation ladder, and the single-"
             "feature test on the masked set, and compare against the unmasked numbers.")

    prov.stephead(d, 7, "Decoding, splits & folds")
    prov.sub(d, "7.1", "Regimes", "block-level cross-subject leave-one-subject-out (48 folds) and "
             "cross-session (96 folds), with per-recording z-norm and balanced accuracy (chance 0.50).")
    prov.sub(d, "7.2", "What is compared", "for each analysis the physio-only and EEG+physio accuracy, "
             "unmasked vs masked; the EEG-only numbers are unchanged by construction.")

    d.add_heading("72.1  Unmasked -> masked (block level)", level=2)
    prov.table(
        d, ["Analysis (block)", "regime", "physio: unmasked -> masked", "EEG+physio: unmasked -> masked"],
        [["per-recording z-norm, linear SVM", "cross-subject LOSO",
          arrow(S2["block"]["physio"]["loso"]["znorm"], S2M["block"]["physio"]["loso"]["znorm"]),
          arrow(S2["block"]["both"]["loso"]["znorm"], S2M["block"]["both"]["loso"]["znorm"])],
         ["per-recording z-norm, linear SVM", "cross-session",
          arrow(S2["block"]["physio"]["cross_session"]["znorm"],
                S2M["block"]["physio"]["cross_session"]["znorm"]),
          arrow(S2["block"]["both"]["cross_session"]["znorm"],
                S2M["block"]["both"]["cross_session"]["znorm"])],
         ["Extra-Trees (100 trees)", "cross-subject LOSO",
          arrow(S1["block"]["physio"]["extratrees"]["loso"], S1M["block"]["physio"]["extratrees"]["loso"]),
          arrow(S1["block"]["both"]["extratrees"]["loso"], S1M["block"]["both"]["extratrees"]["loso"])],
         ["single feature (SCL / alpha+SCL)", "cross-subject (all-tasks source)",
          arrow(S3["all_tasks"]["scl"]["block"]["overall"], S3M["all_tasks"]["scl"]["block"]["overall"]),
          arrow(S3["all_tasks"]["both"]["block"]["overall"],
                S3M["all_tasks"]["both"]["block"]["overall"])]])
    prov.cap(d, "Table 72.1: masking the corrupted channels DROPS physio-alone (e.g. z-norm LOSO 0.615 "
             "-> 0.592; single SCL 0.520 -> 0.474, below chance) but IMPROVES EEG+physio (z-norm LOSO "
             "0.641 -> 0.657; Extra-Trees 0.644 -> 0.667), a consistent pattern across analyses and "
             "regimes.")

    prov.img(d, "_fig72_masking.png")
    prov.cap(d, "Figure 72.1: unmasked (grey) vs masked (blue) z-norm accuracy for physio and "
             "EEG+physio, cross-subject and cross-session. Masking the corrupted channels lowers "
             "physio-alone but raises EEG+physio.")
    d.add_heading("72.2  Interpretation", level=2)
    d.add_paragraph(
        "Masking the corrupted physiological channels tells a consistent story with a useful twist. "
        "The physio-ONLY cross-subject accuracy DROPS when the bad channels are removed - the single "
        "skin-conductance feature falls from 0.520 to 0.474 (below chance) and the z-normed physio "
        "model from 0.615 to 0.592 - which means a real part of the apparent cross-subject 'physiology' "
        "was riding those artifacts, not autonomic signal. At the same time the EEG+physio model "
        "IMPROVES with masking (cross-subject 0.641 -> 0.657 for the linear SVM, 0.644 -> 0.667 for "
        "Extra-Trees; cross-session 0.692 -> 0.705), because removing the corrupted channels de-noises "
        "the combined feature vector rather than removing information. The EEG-only numbers are "
        "untouched by construction, so all EEG conclusions stand verbatim. The honest reading is "
        "therefore cleaner, not weaker: physiology ALONE is at chance-to-modest across subjects once "
        "the artifacts are removed, but a small, genuine contribution of physiology ON TOP of EEG "
        "emerges only after masking, making EEG+physio at the block level the best honest cross-subject "
        "result in this family (0.657). The broader lesson is methodological: a best-of-N channel "
        "selector needs an absolute quality gate, because without one a saturated sensor can masquerade "
        "as a subject-consistent, above-chance cross-subject signal.")

    try:
        d.save(str(DOC)); print("Appended section 72.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
