"""append_section32_methods.py

Appends section 32E (in-depth methods for the four generalization regimes) to
analysis_summary.docx: how train/test sets are built, the exact normalization
pipeline, the trial-vs-block definitions, and the fold arithmetic for every value
in the section-32 tables.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import docx
from docx.shared import Pt

DOC = Path(r"C:\Users\USER\PycharmProjects\off_line_model\analysis_summary.docx")


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("32E.") for p in d.paragraphs):
        raise SystemExit("Section 32E already present.")

    def bullet(t):
        d.add_paragraph(t, style="List Bullet")

    def lead(t):
        p = d.add_paragraph()
        r = p.add_run(t); r.bold = True
        return p

    def table(headers, rows):
        t = d.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
        for i, h in enumerate(headers):
            t.rows[0].cells[i].text = h
        for row in rows:
            c = t.add_row().cells
            for i, v in enumerate(row):
                c[i].text = str(v)
        return t

    d.add_heading("32E. Methods in depth - how each generalization is tested", level=2)
    d.add_paragraph(
        "This subsection documents exactly how the train and test sets are built for each of the four "
        "regimes in section 32, the normalization applied, what data lands in every fold, and why each table "
        "has the fold/recording count that it does. All four regimes share one classification pipeline and "
        "differ only in how recordings are split into train vs test.",
        style="Normal",
    )

    # ---- shared pipeline ----
    lead("1. The shared classification pipeline (identical for all four regimes).")
    d.add_paragraph(
        "Each feature vector is one trial (an 8 s post-stimulus window) or one block (see part 2). The feature "
        "set is 'both': the EEG CSV (per-channel theta/alpha/beta power for 62 channels = 186 columns, plus 5 "
        "workload features = 191) concatenated with the physio CSV (13 ECG/respiration/GSR columns), i.e. ~204 "
        "feature columns per row, all already resting-baseline-corrected at extraction (EEG in dB = "
        "10*log10(trial/rest); physio = trial - rest). Meta columns (subject, session, task, label, block, "
        "condition, y) are never used as features. Given a TRAIN matrix and a TEST matrix, the function "
        "_prepare does, in order:",
        style="Normal",
    )
    bullet("Drop NaN/inf columns: any feature column that is non-finite anywhere in the TRAIN matrix is "
           "removed from BOTH train and test (a feature is only kept if it is clean across the whole training set).")
    bullet("Drop low-variance columns: any feature whose standard deviation over the TRAIN rows is < 0.01 "
           "(LOWVAR_THRESHOLD) is removed from both - constants carry no information and would break scaling.")
    bullet("Impute test-only NaNs: any remaining non-finite value in a TEST cell is replaced by that column's "
           "TRAIN mean (train has no NaNs left after step 1). Test values never influence which columns are kept.")
    bullet("Standardize (z-score): a StandardScaler is FIT ON TRAIN only (per-column mean and SD from the "
           "training rows) and then applied to both train and test. The test set is therefore scaled with the "
           "TRAINING statistics - test data never sees its own mean/SD, so there is no normalization leakage.")
    bullet("Classify: a linear SVM (C=1) and an RBF SVM (C=1, gamma='scale') are trained on the scaled train "
           "rows and predict the scaled test rows. Score = balanced accuracy = mean of the two per-class "
           "recalls = (sensitivity + specificity)/2, robust to Easy/High imbalance; chance = 0.50.")
    d.add_paragraph(
        "Crucially there is NO separate per-subject z-norm step. The only normalization is this train-fit "
        "StandardScaler. We can omit per-subject normalization because every feature was already expressed "
        "relative to that recording's OWN resting baseline at extraction, which removes the per-person and "
        "per-day offset at the source. This is also why cross-session does not collapse to chance: the dominant "
        "day-to-day difference (re-gelled electrodes, different skin conductance baseline) is divided/subtracted "
        "out before the model ever sees the data. The labels y in {0=Easy, 1=High} come from the per-block "
        "design order [E,H,H,E,E,H,H,E]; all trials in a block share their block's label.",
        style="Normal",
    )

    # ---- trial vs block ----
    lead("2. What the 'Trial' and 'Block' columns mean.")
    d.add_paragraph(
        "These are two ways of forming the rows that are classified - they change WHAT a single example is, not "
        "the train/test split:",
        style="Normal",
    )
    bullet("TRIAL level: one row = one 8 s post-stimulus trial window, with its ~204-dim feature vector and the "
           "label of the block it belongs to. A recording contributes as many rows as it has real trials "
           "(color 128, n-back 320, rotation 96, switch 320). This is the noisy, single-trial read.")
    bullet("BLOCK level: all trials of a block are collapsed into ONE row by taking the MEAN of each feature "
           "across that block's trials (groupby block -> column-wise mean); the block's label is the shared "
           "Easy/High of its trials. A recording contributes one row per block (8 blocks; 6 for the early "
           "color protocol of subjects 001-003). Averaging cancels single-trial noise, so block-level accuracy "
           "is the cleaner estimate of Easy-vs-High separability and is usually higher than trial level.")
    d.add_paragraph(
        "In sections 32B/32C/32D the 'Linear'/'RBF' numbers are reported once per Level (trial and block) - the "
        "SAME folds and the same train/test recordings, only the row representation differs. Section 32A "
        "(within-subject) is reported as a single block-grouped trial-CV number (see part 3), so in the "
        "overview table its trial and block entries are identical.",
        style="Normal",
    )

    # ---- fold arithmetic summary ----
    lead("3. Fold arithmetic at a glance.")
    table(["Regime", "Recordings used", "Unit held out (TEST)", "TRAIN", "# folds", "Arithmetic"],
          [["Within-subject (32A)", "each of 96 recordings, separately",
            "whole block(s) of that recording", "the other blocks of the same recording",
            "4 (or 3) per recording", "StratifiedGroupKFold, n_splits=min(4, #Easy blocks, #Hard blocks)"],
           ["Cross-subject LOSO (32B)", "48 ses-a recordings (12 subj x 4 tasks)",
            "one subject (within a task)", "the other 11 subjects, same task", "48",
            "4 tasks x 12 held-out subjects"],
           ["Cross-task LOTO (32C)", "48 ses-a recordings",
            "one task (within a subject)", "the other 3 tasks, same subject", "48",
            "12 subjects x 4 held-out tasks"],
           ["Cross-session (32D)", "all 96 recordings (both sessions)",
            "one session (within a subject x task)", "the other session, same subject & task", "96",
            "12 subjects x 4 tasks x 2 directions"]])

    # ---- per regime detail ----
    lead("4A. Within-subject block-CV (section 32A) - which data per fold, and why n=24 / 96.")
    d.add_paragraph(
        "Runs on ONE recording at a time (a single subject x session x task). Inside a recording, "
        "StratifiedGroupKFold splits with the BLOCK index as the grouping variable and the Easy/High label as "
        "the stratifier, with n_splits = min(4, #Easy blocks, #High blocks). For a standard 8-block recording "
        "(4 Easy + 4 High) this is 4 folds: each fold puts 2 whole blocks (1 Easy + 1 High) in TEST and the "
        "other 6 blocks in TRAIN; because the split is by whole block, no trial in a test block shares its "
        "block with any training trial (leak-free). Early-protocol color recordings (subjects 001-003, 6 "
        "blocks = 3 Easy + 3 High) clamp to 3 folds. The recording's score is the mean balanced accuracy over "
        "its internal folds, giving ONE number per recording. Table 32A then groups those per-recording numbers "
        "by task: each task has 24 recordings (12 subjects x 2 sessions), so n=24 per task and TOTAL n=96 "
        "(= 12 x 2 x 4). The 'n' here counts RECORDINGS, not CV folds.",
        style="Normal",
    )

    lead("4B. Cross-subject LOSO (section 32B) - which data per fold, and why 48 / 12.")
    d.add_paragraph(
        "Uses ses-a recordings only, keyed by (subject, task) = 48 recordings (12 subjects x 4 tasks). The loop "
        "is per TASK: for a given task, one subject's recording is the TEST set and the recordings of all other "
        "subjects for that SAME task are pooled into the TRAIN set; this repeats with each subject held out "
        "once. So per task there are 12 folds (one per held-out subject), and 4 tasks x 12 = 48 folds total - "
        "the value in both rows of the 32B Level table (trial and block use the same 48 folds). In a single "
        "trial-level fold, TRAIN = every trial of the 11 training subjects for that task (e.g. n-back: 11 x 320 "
        "= 3520 trials) and TEST = the held-out subject's 320 trials; at block level the same recordings "
        "contribute 11 x 8 = 88 block-mean rows for TRAIN and 8 for TEST. The StandardScaler is fit on the 11 "
        "training subjects and applied to the held-out subject - the test person is scaled by the group's "
        "statistics. The per-task sub-table reports the mean of the 12 folds within each task (4 rows of 12 "
        "folds = 48).",
        style="Normal",
    )

    lead("4C. Cross-task LOTO (section 32C) - which data per fold, and why 48 / 12.")
    d.add_paragraph(
        "Same ses-a index (48 recordings). The loop is per SUBJECT: for a given subject, one task is the TEST "
        "recording and that same subject's other 3 tasks are pooled into TRAIN; this repeats with each of the 4 "
        "tasks held out once. So per subject there are 4 folds and 12 subjects x 4 = 48 folds total (the 32C "
        "Level table). A trial-level fold trains on the subject's 3 remaining task recordings (all their trials "
        "pooled) and tests on the held-out task's trials; block level uses the corresponding block-mean rows. "
        "Because train and test are the SAME person but DIFFERENT tasks, the model must bridge a change in the "
        "sensory/motor content of the task - the hardest transfer. The per-held-task sub-table groups the 48 "
        "folds by which task was held out: each task is held out once per subject = 12 folds (4 tasks x 12 = 48).",
        style="Normal",
    )

    lead("4D. Cross-session (section 32D, NEW) - which data per fold, and why 96 / 24 / 48.")
    d.add_paragraph(
        "Uses ALL 96 recordings keyed by (subject, task, session). For every (subject, task) pair that exists "
        "in BOTH sessions (12 x 4 = 48 pairs), the model is trained on ONE session's single recording and "
        "tested on the OTHER session's single recording, in BOTH directions (ses-a->ses-b and ses-b->ses-a). "
        "That is 48 pairs x 2 directions = 96 folds (the 32D Level table). This is the strictest one-recording "
        "-> one-recording transfer: subject and task are held fixed, so the only thing that changes between "
        "train and test is the recording DAY (a different session, re-gelled electrodes, a fresh resting "
        "baseline). A trial-level fold trains on one recording's trials and tests on the paired recording's "
        "trials; block level uses their 8 block-means each. The StandardScaler is fit on the training session "
        "and applied to the test session. The per-task sub-table groups the 96 folds by task: each task has 12 "
        "subjects x 2 directions = 24 folds (4 x 24 = 96). The per-direction sub-table groups by direction: "
        "each of ses-a->ses-b and ses-b->ses-a has 12 subjects x 4 tasks = 48 folds (2 x 48 = 96).",
        style="Normal",
    )

    lead("5. Why these numbers are honest (points a PI may probe).")
    bullet("Leak-free by construction: within-subject holds out whole blocks (block-grouped CV); LOSO/LOTO/"
           "cross-session hold out an entire subject / task / session, so no trial in test shares a "
           "recording with train. The per-block label means a random trial split WOULD leak (neighbouring "
           "trials share a block and a label) - hence the block grouping.")
    bullet("No normalization leakage: every column-selection and scaling statistic is computed on TRAIN only; "
           "the test set is only transformed, never fit.")
    bullet("LOSO and LOTO are restricted to ses-a so that 'across subjects' and 'across tasks' are measured "
           "within a single session (session is not an extra confound); cross-session is the regime that "
           "deliberately varies the session while holding subject and task fixed.")
    bullet("Balanced accuracy (not raw accuracy) is reported because Easy/High block counts are equal by design "
           "but per-fold class sizes can differ; chance is 0.50 throughout.")
    bullet("The effective feature count varies slightly fold-to-fold because the NaN/low-variance column drop "
           "is recomputed on each fold's training set; this is intentional and identical across all four regimes.")

    d.save(str(DOC))
    print("Appended section 32E (methods in depth) to", DOC.name)


if __name__ == "__main__":
    main()
