"""append_section71.py - Section 71: maximal-source single-feature cross-subject decoding. Reads
_stage3_results.json, _stage3_masked_results.json. Stand-alone opening paragraph. NON-DESTRUCTIVE."""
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
S = json.load(open(HERE / "_stage3_results.json"))
SM = json.load(open(HERE / "_stage3_masked_results.json"))
FEAT = [("alpha", "posterior alpha (EEG)"), ("beta", "fronto-central low-beta (EEG)"),
        ("scl", "skin-conductance level (physio)"), ("hr", "heart rate (physio)"),
        ("both", "alpha + SCL (EEG+physio)")]
TASKS = ["color", "nback", "rotation", "switch"]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("71.") for p in d.paragraphs):
        raise SystemExit("Section 71 already present.")

    d.add_heading("71. Maximal-source single-feature decoding: how far does ONE tonic feature trained "
                  "on everybody else carry cross-subject load, block versus 8-second?", level=1)
    prov.opening(d)
    prov.raw(d); prov.preprocessing(d)
    prov.windowing(d, "both the block level and the 8-second trial level")
    prov.features(d); prov.baseline(d)

    prov.stephead(d, 6, "This section's processing - one feature, maximal source")
    prov.sub(d, "6.1", "The idea", "push the cross-subject setting to its data-maximal extreme: for "
             "each target SUBJECT, train on LITERALLY EVERYTHING ELSE - all other subjects, all tasks, "
             "both sessions - and test on this subject, using a SINGLE tonic feature.")
    prov.sub(d, "6.2", "The single features", "EEG posterior alpha, and separately EEG fronto-central "
             "low-beta (the two markers that fall under load); for the physiological comparison the "
             "skin-conductance level, and separately heart rate; and an EEG+physio pair (alpha + SCL). "
             "A single band feature is EEG by nature, so the physio and both rows answer the modality "
             "comparison, not the literal one-EEG-feature idea.")
    prov.sub(d, "6.3", "Two source definitions", "'all-tasks' (the idea: every task of the other "
             "subjects, maximal data) and 'same-task' (only the other subjects' recordings of the same "
             "task as the target) as a reference for whether pooling across tasks helps or dilutes.")
    prov.sub(d, "6.4", "Normalization", "each recording's feature is z-normed by its own mean and SD "
             "(per-recording), which is label-free.")

    prov.stephead(d, 7, "Decoding, splits & folds")
    prov.sub(d, "7.1", "Model & metric", "a linear SVM on the single (or paired) z-normed feature; "
             "balanced accuracy (chance 0.50).")
    prov.sub(d, "7.2", "Split", "for each of the 12 target subjects the training set is every OTHER "
             "subject's recordings (all tasks and sessions for 'all-tasks'; the same task for "
             "'same-task'); the target's recordings are grouped BY TASK for testing.")
    prov.sub(d, "7.3", "Aggregation", "the overall number is the mean over target x task cells, and the "
             "per-task columns report each task separately.")
    prov.sub(d, "7.4", "Permutation control", "shuffling the Easy/High labels within each recording and "
             "re-running collapses the accuracy to ~0.51, confirming the numbers below are real signal.")

    d.add_heading("71.1  Maximal ('all-tasks') source (cross-subject balanced accuracy)", level=2)
    rows = []
    for fk, fl in FEAT:
        b = S["all_tasks"][fk]["block"]; tr = S["all_tasks"][fk]["trial"]
        bt = b["by_task"]
        rows.append([fl, b["overall"], tr["overall"]] + [bt[t] for t in TASKS])
    prov.table(d, ["Feature", "block", "8-sec", "color", "n-back", "rotation", "switch"], rows)
    prov.cap(d, "Table 71.1: single-feature cross-subject accuracy, maximal (all-tasks) source; last "
             "four columns are per-task at block level. Block beats 8 s for every EEG feature; "
             "fronto-central low-beta is the strongest single feature (block 0.638); the signal lives "
             "in n-back (0.77-0.79); the physiological single features are ~chance.")

    d.add_heading("71.2  Does pooling across tasks help? (all-tasks vs same-task source, block level)",
                  level=2)
    prov.table(d, ["Feature", "all-tasks source", "same-task source"],
               [[fl, S["all_tasks"][fk]["block"]["overall"], S["same_task"][fk]["block"]["overall"]]
                for fk, fl in FEAT])
    prov.cap(d, "Table 71.2: training on every other subject's EVERY task (maximal data) gives the SAME "
             "accuracy as training only on their matching task (alpha 0.602 = 0.602; low-beta 0.638 = "
             "0.638) - a single tonic feature is already saturated by same-task data, so the extra "
             "cross-task source is redundant, not harmful.")

    d.add_heading("71.3  Honest physiological numbers (masking corrupted channels)", level=2)
    prov.table(d, ["Feature (block, all-tasks)", "unmasked", "masked"],
               [["skin-conductance level", S["all_tasks"]["scl"]["block"]["overall"],
                 SM["all_tasks"]["scl"]["block"]["overall"]],
                ["heart rate", S["all_tasks"]["hr"]["block"]["overall"],
                 SM["all_tasks"]["hr"]["block"]["overall"]],
                ["alpha + SCL", S["all_tasks"]["both"]["block"]["overall"],
                 SM["all_tasks"]["both"]["block"]["overall"]]])
    prov.cap(d, "Table 71.3: blanking the corrupted-channel physio features pushes the single physio "
             "features to chance or below (SCL 0.520 -> 0.474), while alpha+SCL is unchanged because it "
             "is carried by alpha - so no single physiological feature transfers across subjects.")

    prov.img(d, "_fig71_maxsource.png")
    prov.cap(d, "Figure 71.1: LEFT - each single feature at the block vs 8 s level (block wins for the "
             "EEG features; physio at chance). RIGHT - the EEG single features per task (block): the "
             "cross-subject signal lives in n-back (0.77-0.86) and is weak elsewhere.")
    d.add_heading("71.4  Interpretation", level=2)
    d.add_paragraph(
        "Taking one tonic feature to the data-maximal cross-subject extreme sharpens three points that "
        "run through the whole study. First, the BLOCK level beats the 8-second level for every EEG "
        "feature (posterior alpha 0.602 vs 0.559; low-beta 0.638 vs 0.562), because averaging a block's "
        "trials removes single-trial noise from a signal that is a sustained level, not a fast event - "
        "so the block-vs-window question has a clear answer here, block. Second, ONE feature carries "
        "essentially all of the transferable signal: fronto-central low-beta alone reaches 0.638 "
        "cross-subject (edging posterior alpha's 0.602), it lives almost entirely in n-back "
        "(0.77-0.79) with the other tasks weak, and adding the skin-conductance level to alpha changes "
        "nothing (alpha+SCL 0.601 = alpha). The physiological single features are at chance across "
        "subjects and fall further once the corrupted channels are masked, so no single autonomic "
        "feature transfers. Third, and perhaps most telling for the generalization question, training "
        "on EVERY other subject's EVERY task (the maximal source) gives EXACTLY the same accuracy as "
        "training only on their matching task (0.602 = 0.602 for alpha; 0.638 = 0.638 for low-beta): a "
        "single tonic band-power feature saturates on same-task data, and piling on more cross-task "
        "data neither helps nor hurts. Together these say the cross-subject ceiling (~0.60-0.64 for one "
        "feature, ~0.64-0.66 for the full model) is set by how strong and how shared the tonic signal "
        "is, not by how much source data or how many features are thrown at it.")

    try:
        d.save(str(DOC)); print("Appended section 71.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
