"""append_section69.py - Section 69: Appel et al. 2018 baseline-similarity weighted voting. Reads
_appel_results.json. Stand-alone opening paragraph (no cross-references). NON-DESTRUCTIVE."""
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
A = json.load(open(HERE / "_appel_results.json"))
ROWS = [("block", "eeg", "block - EEG"), ("block", "physio", "block - physio"),
        ("block", "both", "block - EEG+physio"), ("trial", "eeg", "8 s - EEG"),
        ("trial", "physio", "8 s - physio"), ("trial", "both", "8 s - EEG+physio")]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("69.") for p in d.paragraphs):
        raise SystemExit("Section 69 already present.")

    d.add_heading("69. Appel's baseline-similarity weighted voting: does matching a new subject to "
                  "resting-similar source subjects improve cross-subject load decoding?", level=1)
    prov.opening(d)
    prov.raw(d); prov.preprocessing(d)
    prov.windowing(d, "both the block level and the 8-second trial level")
    prov.features(d); prov.baseline(d)

    prov.stephead(d, 6, "This section's processing - per-subject classifiers + baseline-similarity vote")
    prov.sub(d, "6.1", "The idea", "instead of one pooled model, train one classifier PER source "
             "subject and, for a new subject, weight each source classifier's vote by how similar the "
             "two subjects are at REST - so a new subject is decoded mainly by the source subjects "
             "whose resting physiology most resembles theirs (Appel, Scharinger, Gerjets & Kopp 2018).")
    prov.sub(d, "6.2", "Resting baseline vector", "for every recording the SAME features are computed "
             "on the task-free resting segment (absolute values, NOT expressed relative to rest), "
             "giving each recording an absolute resting 'fingerprint' f. This is the raw resting level, "
             "which - unlike the rest-referenced task features - still carries the between-subject "
             "differences the similarity needs; these vectors are then z-scored per feature across "
             "recordings so no single high-magnitude feature dominates the distance.")
    prov.sub(d, "6.3", "Per-subject classifiers", "for each source subject a forest of 100 extremely "
             "randomized trees (ExtraTreesClassifier, 100 trees, balanced) is trained on that subject's "
             "z-normed blocks/trials, and its Extra-Trees feature importances w are recorded.")
    prov.sub(d, "6.4", "Similarity (Appel Eq. 1)", "the similarity between a new subject and a source "
             "subject is s = 1 / sum_i [ w_i * | f_new,i - f_old,i | ] - the inverse of an "
             "importance-weighted L1 distance between their resting fingerprints, so features that "
             "matter to a source's classifier count more in that source's similarity.")
    prov.sub(d, "6.5", "Nearest-neighbour vote", "the n most-similar source subjects are kept and their "
             "classifiers' probabilities are averaged with weights equal to their normalized "
             "similarity; n is swept over 1, 3, 5 and ALL sources, and compared against a plain pooled "
             "Extra-Trees (one forest trained on all source subjects at once).")

    prov.stephead(d, 7, "Decoding, splits & folds")
    prov.sub(d, "7.1", "Regime", "cross-subject leave-one-subject-out within each task on ses-a: every "
             "subject is the held-out 'new' subject in turn while the others are the labelled sources "
             "(48 target folds across the four tasks); balanced accuracy, chance 0.50.")
    prov.sub(d, "7.2", "Feature sets & levels", "EEG only, physio only and EEG+physio, at the block "
             "level and the 8 s trial level; the resting fingerprint uses the matching feature set.")
    prov.sub(d, "7.3", "Normalization", "each recording's task features are z-normed by their own mean "
             "and SD before its classifier, exactly as for the pooled baseline, so the only new "
             "ingredient is the similarity weighting.")

    d.add_heading("69.1  Results (cross-subject LOSO balanced accuracy)", level=2)
    prov.table(d, ["Level - feature set", "pooled Extra-Trees", "Appel n=1", "n=3", "n=5", "n=all"],
               [[lab, A[w][m]["pooled_0"], A[w][m]["appel_1"], A[w][m]["appel_3"],
                 A[w][m]["appel_5"], A[w][m]["appel_all"]] for w, m, lab in ROWS])
    prov.cap(d, "Table 69.1: baseline-similarity weighted voting (n = number of most-similar source "
             "subjects kept) versus a plain pooled Extra-Trees. Best-case Appel (n=all) only ties the "
             "pooled model; crucially, using the single MOST-similar subject (n=1) is the WORST and "
             "accuracy climbs monotonically as MORE subjects are added - the opposite of what an "
             "informative similarity would produce.")

    prov.img(d, "_fig69_appel.png")
    prov.cap(d, "Figure 69.1: Appel similarity-weighted accuracy as the number of kept neighbours grows "
             "(solid) against the plain pooled Extra-Trees (dashed), for EEG/physio/EEG+physio. Using "
             "the single most-similar subject (n=1) is worst; accuracy rises to n=all, which merely "
             "matches pooling everyone - the similarity selection adds nothing.")
    d.add_heading("69.2  Interpretation", level=2)
    d.add_paragraph(
        "Appel's scheme was implemented faithfully - per-subject Extra-Trees, an absolute resting "
        "fingerprint per subject, the importance-weighted inverse-L1 similarity of their Equation 1, "
        "and a nearest-neighbour similarity-weighted vote - to test whether choosing the resting-"
        "similar source subjects improves cross-subject transfer. On this data it does NOT. Two "
        "observations make the null unambiguous. First, the best similarity configuration (keeping ALL "
        "sources, n=all) merely matches a plain pooled Extra-Trees (EEG block 0.652 vs 0.643; a tie on "
        "EEG+physio), so the machinery adds nothing over simply training on everyone. Second, and more "
        "diagnostic, the accuracy is MONOTONE in the number of neighbours in the wrong direction: "
        "keeping only the single most resting-similar subject (n=1) is the WORST (EEG block 0.549, near "
        "chance) and the score rises as more subjects are added, peaking when the similarity is "
        "effectively ignored (n=all). If the resting fingerprint identified genuinely more-transferable "
        "sources, a small, well-chosen neighbourhood would win; instead 'use everyone' wins. The "
        "reason is structural: the pipeline already z-norms every recording by its own mean and SD, "
        "which removes the between-subject offset that a resting fingerprint would otherwise exploit, "
        "so there is little transferable subject-similarity left for the vote to weight. Appel's payoff "
        "came from PUPIL baselines with no such normalization; with rest-referenced, per-recording "
        "z-normed EEG the same idea has nothing to add. This reinforces the study's recurring finding "
        "that cross-subject accuracy (~0.64-0.66 at block level) is limited by signal strength, not by "
        "the choice of classifier or transfer heuristic. (References: Appel, Scharinger, Gerjets & Kopp "
        "2018 ETRA - cross-subject workload classification using pupil-related measures; Geurts, Ernst "
        "& Wehenkel 2006 Mach Learn.)")

    try:
        d.save(str(DOC)); print("Appended section 69.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
