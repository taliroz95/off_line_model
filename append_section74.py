"""append_section74.py - Section 74: within-session detrend robustness for the new decoders. Reads the
base and _detrend result files for Stages 1/2/3. Stand-alone opening paragraph. NON-DESTRUCTIVE."""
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
S1, S1D = json.load(open(HERE / "_stage1_results.json")), json.load(open(HERE / "_stage1_detrend_results.json"))
S2, S2D = (json.load(open(HERE / "_stage2_block_results.json"))["block"],
           json.load(open(HERE / "_stage2_block_detrend_results.json"))["block"])
S3, S3D = json.load(open(HERE / "_stage3_results.json")), json.load(open(HERE / "_stage3_detrend_results.json"))


def row(label, a, b):
    return [label, f"{a:.3f}", f"{b:.3f}", f"{b - a:+.3f}"]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("74.") for p in d.paragraphs):
        raise SystemExit("Section 74 already present.")

    d.add_heading("74. Within-session detrend robustness: do the new decoders' conclusions hold once "
                  "the slow drift is removed?", level=1)
    prov.opening(d)
    prov.raw(d); prov.preprocessing(d)
    prov.windowing(d, "the block level (and the 8-second level where noted)")
    prov.features(d); prov.baseline(d)

    prov.stephead(d, 6, "This section's processing - the per-recording linear detrend")
    prov.sub(d, "6.1", "Why", "over a session the features drift slowly (time-on-task / habituation); "
             "this slow drift is label-irrelevant variance that MASKS the load contrast, so removing it "
             "should sharpen decoding if the earlier numbers were drift-limited.")
    prov.sub(d, "6.2", "The detrend", "for each recording separately, each feature is regressed on "
             "block position and the slope is subtracted while the feature's mean is kept - a "
             "first-order (linear) detrend applied before the per-recording z-norm.")
    prov.sub(d, "6.3", "Why it is safe here", "it uses block position ONLY, never the Easy/High label, "
             "so it is label-free; and because the block order E,H,H,E,E,H,H,E balances the two "
             "conditions in time, removing the slow line cannot remove the load contrast. For the "
             "cross-subject / cross-session / cross-task regimes each recording is entirely training OR "
             "entirely test, so a recording is only ever detrended with its own feature values - "
             "unsupervised and leak-free.")
    prov.sub(d, "6.4", "Caveat for the within-subject number", "the within-subject column detrends each "
             "recording using all its blocks, including the held-out test block, so that one number is "
             "a transductively OPTIMISTIC bound; the cross-regime numbers are the clean, leak-free ones.")

    prov.stephead(d, 7, "Decoding, splits & folds")
    prov.sub(d, "7.1", "What is re-run", "the three new decoders - the single-feature test, the "
             "classifier comparison (linear SVM and Extra-Trees), and the domain-adaptation ladder - "
             "are re-run identically but with the detrend switched on, and compared to their "
             "no-detrend numbers.")
    prov.sub(d, "7.2", "Regimes & metric", "block-level cross-subject LOSO (48 folds), cross-task LOTO "
             "(48), cross-session (96), and the Zhou cross-task regime; per-recording z-norm, linear "
             "SVM / Extra-Trees, balanced accuracy (chance 0.50).")

    d.add_heading("74.1  No-detrend -> detrend (block level, balanced accuracy)", level=2)
    prov.table(
        d, ["Decoder / cell", "no detrend", "detrend", "change"],
        [row("single posterior-alpha, cross-subject (all-source)",
             S3["all_tasks"]["alpha"]["block"]["overall"], S3D["all_tasks"]["alpha"]["block"]["overall"]),
         row("single low-beta, cross-subject (all-source)",
             S3["all_tasks"]["beta"]["block"]["overall"], S3D["all_tasks"]["beta"]["block"]["overall"]),
         row("single posterior-alpha, n-back only",
             S3["all_tasks"]["alpha"]["block"]["by_task"]["nback"],
             S3D["all_tasks"]["alpha"]["block"]["by_task"]["nback"]),
         row("single low-beta, n-back only",
             S3["all_tasks"]["beta"]["block"]["by_task"]["nback"],
             S3D["all_tasks"]["beta"]["block"]["by_task"]["nback"]),
         row("linear SVM, EEG, cross-subject LOSO",
             S1["block"]["eeg"]["svm"]["loso"], S1D["block"]["eeg"]["svm"]["loso"]),
         row("Extra-Trees, EEG, cross-subject LOSO",
             S1["block"]["eeg"]["extratrees"]["loso"], S1D["block"]["eeg"]["extratrees"]["loso"]),
         row("Extra-Trees, EEG, cross-task LOTO",
             S1["block"]["eeg"]["extratrees"]["loto"], S1D["block"]["eeg"]["extratrees"]["loto"]),
         row("z-norm + SVM, EEG, cross-subject LOSO",
             S2["eeg"]["loso"]["znorm"], S2D["eeg"]["loso"]["znorm"]),
         row("z-norm + SVM, EEG, cross-session",
             S2["eeg"]["cross_session"]["znorm"], S2D["eeg"]["cross_session"]["znorm"]),
         row("z-norm + SVM, EEG+physio, cross-subject LOSO",
             S2["both"]["loso"]["znorm"], S2D["both"]["loso"]["znorm"]),
         row("TJM, EEG, Zhou cross-task",
             S2["eeg"]["zhou"]["tjm"], S2D["eeg"]["zhou"]["tjm"])])
    prov.cap(d, "Table 74.1: the leak-free per-recording detrend LIFTS the cross-subject and "
             "cross-session numbers by about +0.02 to +0.04 (single alpha 0.602 -> 0.633; n-back alpha "
             "0.771 -> 0.844; z-norm EEG LOSO 0.639 -> 0.676; cross-session 0.700 -> 0.731), while "
             "cross-task is essentially unchanged. Every ordering and conclusion is preserved.")

    d.add_heading("74.2  Interpretation", level=2)
    d.add_paragraph(
        "Removing the slow within-session drift with a leak-free, label-free per-recording linear "
        "detrend was tested to check whether the new decoders' modest numbers were being held down by "
        "drift rather than by a lack of signal. They were, partly: the detrend consistently LIFTS the "
        "block-level cross-subject and cross-session accuracies by roughly two to four points - the "
        "single posterior-alpha feature rises from 0.602 to 0.633 across subjects (and, in n-back, from "
        "0.771 to 0.844), and the per-recording z-normalized EEG model rises from 0.639 to 0.676 "
        "cross-subject and 0.700 to 0.731 cross-session. This confirms that the slow drift was masking "
        "part of the tonic load signal, so the no-detrend numbers reported elsewhere are a CONSERVATIVE "
        "floor rather than an inflated ceiling. Crucially, nothing about the conclusions changes: the "
        "block level still beats the 8-second level, a single tonic feature still rivals the full model, "
        "z-normalization still wins over Transfer Joint Matching (which the detrend does not rescue), "
        "and the cross-task regime is essentially unmoved (the drift is a within-recording nuisance, "
        "not the reason tasks fail to transfer). The one number to read with care is the within-subject "
        "value, because detrending a recording with all of its own blocks - including the held-out test "
        "block - is transductively optimistic; the cross-regime numbers here are the clean, leak-free "
        "ones and are the ones that matter for generalization. In short, the detrend improves the "
        "accuracies without altering a single qualitative finding, which is exactly what a robustness "
        "check should show.")

    try:
        d.save(str(DOC)); print("Appended section 74.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
