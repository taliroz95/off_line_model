"""append_section68.py - Section 68: Extra-Trees weighted voting vs the linear SVM. Reads
_stage1_results.json, _stage1_masked_results.json, _perm_loto.json. Stand-alone opening paragraph
(no cross-references). NON-DESTRUCTIVE (guards if present)."""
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
S = json.load(open(HERE / "_stage1_results.json"))
SM = json.load(open(HERE / "_stage1_masked_results.json"))
P = json.load(open(HERE / "_perm_loto.json"))
MOD = [("eeg", "EEG (191)"), ("physio", "physio (22)"), ("both", "EEG+physio (213)")]
REG = [("within", "within-subject"), ("loso", "cross-subject LOSO"),
       ("loto", "cross-task LOTO"), ("cross_session", "cross-session")]


def cell(w, m):
    s, e = S[w][m]["svm"], S[w][m]["extratrees"]
    return {r: f"{s[r]} | {e[r]}" for r, _ in REG}


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("68.") for p in d.paragraphs):
        raise SystemExit("Section 68 already present.")

    d.add_heading("68. Extra-Trees weighted voting versus the linear SVM: does a nonlinear tree "
                  "ensemble decode cognitive load better, and in which regime?", level=1)
    prov.opening(d)
    prov.raw(d); prov.preprocessing(d)
    prov.windowing(d, "both the block level and the 8-second trial level")
    prov.features(d); prov.baseline(d)

    prov.stephead(d, 6, "This section's processing - swapping the classifier")
    prov.sub(d, "6.1", "The comparison", "the decoding model is the ONLY thing that changes; the "
             "features and the normalization are held fixed so any difference is attributable to the "
             "classifier alone.")
    prov.sub(d, "6.2", "Incumbent", "a linear Support Vector Machine (LinearSVC, C=1) - the model used "
             "throughout this study.")
    prov.sub(d, "6.3", "Challenger", "a forest of 100 EXTREMELY randomized trees (scikit-learn "
             "ExtraTreesClassifier, n_estimators=100, class_weight='balanced'), whose probabilistic "
             "per-tree votes are averaged - a high-capacity NONLINEAR ensemble (Appel et al. 2018; "
             "Geurts, Ernst & Wehenkel 2006).")
    prov.sub(d, "6.4", "Fixed normalization", "every recording is z-normed by its own mean and SD "
             "(per-recording z-norm) before either model, so the two classifiers see identical inputs.")

    prov.stephead(d, 7, "Decoding, splits & folds")
    prov.sub(d, "7.1", "Feature sets", "run separately for EEG only (191), physio only (22) and "
             "EEG+physio (213), at the block level and the 8 s trial level.")
    prov.sub(d, "7.2", "Per-fold pipeline", "a StandardScaler is fit on the TRAINING rows only and "
             "applied to the test rows; balanced accuracy is the metric (chance 0.50); whole units are "
             "always held out.")
    prov.sub(d, "7.3", "Within-subject", "StratifiedGroupKFold by block within each recording "
             "(n_splits = min(4, #Easy, #High)), 96 recordings.")
    prov.sub(d, "7.4", "Cross-subject (LOSO, ses-a)", "train the other 11 subjects of a task, test the "
             "held-out subject; 48 folds.")
    prov.sub(d, "7.5", "Cross-task (LOTO, ses-a)", "train a subject's other tasks, test the held-out "
             "task; 48 folds.")
    prov.sub(d, "7.6", "Cross-session", "train one session, test the other session of the same subject "
             "and task, both directions; 96 folds.")
    prov.sub(d, "7.7", "Permutation control", "for the cross-task result, the Easy/High labels are "
             "shuffled WITHIN each recording and the whole LOTO pipeline is re-run 49 times to build a "
             "null distribution (this preserves everything except the label-feature link).")

    d.add_heading("68.1  Block-level accuracy (linear SVM | Extra-Trees)", level=2)
    prov.table(d, ["Feature set"] + [t for _, t in REG],
               [[t] + [cell("block", m)[r] for r, _ in REG] for m, t in MOD])
    prov.cap(d, "Table 68.1: block-level balanced accuracy, each cell 'linear SVM | Extra-Trees'. "
             "Extra-Trees loses a little WITHIN-subject (it overfits a recording's ~8 blocks) but "
             "RESCUES cross-task (EEG 0.516 -> 0.620; EEG+physio 0.522 -> 0.625); the two are a tie for "
             "cross-subject and cross-session.")

    d.add_heading("68.2  Trial-level accuracy (linear SVM | Extra-Trees)", level=2)
    prov.table(d, ["Feature set"] + [t for _, t in REG],
               [[t] + [cell("trial", m)[r] for r, _ in REG] for m, t in MOD])
    prov.cap(d, "Table 68.2: 8-second trial-level balanced accuracy. The same ordering holds but every "
             "number is lower than block level (single-trial noise), and the cross-task rescue is much "
             "smaller (EEG 0.543 -> 0.559).")

    d.add_heading("68.3  The cross-task result is significant (permutation null)", level=2)
    prov.table(d, ["Feature set (block LOTO)", "real", "null mean", "null SD", "null max", "z", "p"],
               [[m.upper(), P[m]["real"], P[m]["perm_mean"], P[m]["perm_sd"], P[m]["perm_max"],
                 P[m]["z"], P[m]["p"]] for m in ("eeg", "both")])
    prov.cap(d, "Table 68.3: 49-permutation null for the Extra-Trees cross-task result. The real "
             "accuracy sits ~3.6-3.9 SD above the null and no shuffle reached it, so p = 0.02 (the "
             "resolution floor of 49 permutations). The cross-task gain is genuine label signal, not "
             "an artifact of the label-feature alignment.")

    d.add_heading("68.4  Effect of masking corrupted physio channels", level=2)
    prov.table(d, ["Cell (block, Extra-Trees)", "unmasked", "masked"],
               [["physio LOSO", SM and S["block"]["physio"]["extratrees"]["loso"],
                 SM["block"]["physio"]["extratrees"]["loso"]],
                ["EEG+physio LOSO", S["block"]["both"]["extratrees"]["loso"],
                 SM["block"]["both"]["extratrees"]["loso"]],
                ["EEG+physio cross-task", S["block"]["both"]["extratrees"]["loto"],
                 SM["block"]["both"]["extratrees"]["loto"]]])
    prov.cap(d, "Table 68.4: replacing the corrupted-channel physio features (recordings whose selected "
             "ECG/GSR channel is unusable) drops physio-alone slightly and leaves EEG+physio essentially "
             "unchanged; the cross-task Extra-Trees gain survives.")

    prov.img(d, "_fig68_extratrees.png")
    prov.cap(d, "Figure 68.1: linear SVM (blue) vs Extra-Trees (red), EEG, by regime; block level "
             "(left) and 8 s (right). Extra-Trees loses a little within-subject and matches elsewhere, "
             "but at the block level it lifts cross-task from chance (0.52) to 0.62.")
    d.add_heading("68.5  Interpretation", level=2)
    d.add_paragraph(
        "Swapping the linear SVM for a 100-tree extremely-randomized forest with weighted voting was "
        "tested because a nonlinear ensemble could, in principle, capture load structure a single "
        "linear boundary misses. The answer is regime-specific and informative. WITHIN a subject the "
        "linear SVM is slightly BETTER (block EEG 0.664 vs 0.624): with only about eight blocks per "
        "recording the trees overfit, confirming that the load signal inside one recording is "
        "low-dimensional and essentially linear. For cross-subject and cross-session transfer the two "
        "models TIE (about 0.64 block level), so the nonlinearity buys nothing there either. The one "
        "clear win is CROSS-TASK: the linear SVM sits at chance (block EEG 0.516) because each task "
        "places the load->band-power mapping at its own scale and offset, so no single linear boundary "
        "transfers across tasks; the tree ensemble recovers it to 0.620 (EEG+physio 0.625), a "
        "permutation-significant effect (p = 0.02, ~3.7 SD above the null). The reading is that the "
        "load->feature relationship is task-invariant but NONLINEAR across the task mixture - a shared "
        "MONOTONE threshold ('posterior alpha suppressed -> high load') that holds across tasks even "
        "though its absolute level differs - which trees encode as piecewise splits and a linear model "
        "cannot. This refines rather than overturns the linear-signal story: linear WITHIN a task or "
        "subject, but a nonlinear model is needed to POOL heterogeneous tasks. The effect is a "
        "block-level phenomenon (the trial-level rescue is small, 0.543 -> 0.559), consistent with "
        "block averaging being the cleaner estimate, and it survives masking the corrupted physio "
        "channels. (References: Appel, Scharinger, Gerjets & Kopp 2018 ETRA - cross-subject workload "
        "with Extra-Trees; Geurts, Ernst & Wehenkel 2006 Mach Learn - Extremely Randomized Trees.)")

    try:
        d.save(str(DOC)); print("Appended section 68.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
