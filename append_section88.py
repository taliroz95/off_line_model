# -*- coding: utf-8 -*-
"""append_section88.py  -  section 88: the pairwise transfer matrix dissected into interpretable
sub-matrices (cross-session / cross-subject / cross-task / within-recording), with the no-clip
chance-centred colour scale and the two colour conventions documented. Deep stand-alone provenance
paragraph + per-slice descriptions with the actual per-task means + embedded figures. NON-DESTRUCTIVE."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
SUB = HERE / "_pairwise_submatrices_10072026"
DOC = HERE / "analysis_summary.docx"
TASKS = ["colour", "n-back", "rotation", "switch"]
# per-task slice means (w8 full), computed from the pairwise matrix
MEANS = {"colour": [0.619, 0.521, 0.511, 0.498, 0.508], "n-back": [0.659, 0.604, 0.602, 0.518, 0.520],
         "rotation": [0.486, 0.523, 0.522, 0.507, 0.500], "switch": [0.602, 0.528, 0.515, 0.516, 0.510]}


def h1(d, t): d.add_paragraph(t, style="Heading 1")
def h2(d, t): d.add_paragraph(t, style="Heading 2")
def body(d, t): d.add_paragraph(t)


def boldp(d, t):
    p = d.add_paragraph(); p.add_run(t).bold = True


def cap(d, t):
    p = d.add_paragraph(); r = p.add_run(t); r.italic = True; r.font.size = Pt(9)


def img(d, name, w=6.9):
    p = SUB / name
    if p.exists():
        d.add_picture(str(p), width=Inches(w))


def table(d, header, rows):
    t = d.add_table(rows=len(rows) + 1, cols=len(header)); t.style = "Light Grid Accent 1"
    for j, c in enumerate(header):
        r = t.cell(0, j).paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(8)
    for i, row in enumerate(rows, 1):
        for j, c in enumerate(row):
            r = t.cell(i, j).paragraphs[0].add_run(str(c)); r.font.size = Pt(8)
            if j == 0:
                r.bold = True


def main():
    d = Document(str(DOC))
    d.add_page_break()
    h1(d, "88. The pairwise transfer matrix dissected - cross-session, cross-subject, cross-task and "
          "within-recording sub-matrices")

    boldp(d, "Which steps lead me to the results that are shown in this section:")
    boldp(d, "Step 1 - Raw files")
    body(d, "1.1  BIDS EDF recordings, 12 subjects (001-013, no 006) x 2 sessions (a, b) x 4 tasks (colour, "
            "nback, rotation, switch) = 96 recordings at 1200 Hz, each with 64 EEG channels, two ECG, two "
            "GSR and one Respiration channel; Easy vs High load is fixed per block.")
    boldp(d, "Step 2 - Preprocessing (preprocessing_10072026.py -> batch_preprocessed_data_10072026)")
    body(d, "2.1  EEG band-passed 0.5-40 Hz (MNE) and ICA-cleaned of eye/heart components (the eye components "
            "kept as EOG channels); physiology left unfiltered for neurokit2; R-peaks by neurokit2 (Kubios). "
            "GSR/ECG channel selection uses the corrected metric-based detector (GSR by amplitude band + "
            "onset-trimmed smoothness -> GSR1 in all 96; ECG by isoelectric-baseline R-peak SNR -> the cleaner "
            "lead), so every FIF carries the correct physio channel.")
    boldp(d, "Step 3 - Genuine single-window features (window_sweep_extract_10072026.py)")
    body(d, "3.1  Blocks tiled with non-overlapping 8 s windows (one point on the window-size sweep); per "
            "window 191 EEG (band power dB vs rest + workload) and 22 physiology features, GSR rescaled on "
            "task and baseline where a gain error existed, sub-003b corrupt GSR blanked.")
    boldp(d, "Step 4 - Real-time causal decoding (window_sweep_decode_10072026.py)")
    body(d, "4.1  Linear SVM, balanced accuracy; each test window z-scored with a running mean/variance over "
            "ONLY preceding windows (no peeking); training recordings use full offline z-scores.")
    boldp(d, "Step 5 - The 96x96 pairwise matrix")
    body(d, "5.1  Every ordered pair of DIFFERENT recordings is used as (train, test): train on one whole "
            "recording, test on one other. This gives a 96x96 matrix of single-recording -> single-recording "
            "balanced accuracies (rows = TRAIN, columns = TEST; the diagonal is undefined and left blank).")
    boldp(d, "Step 6 - Slicing the matrix (this section)")
    body(d, "6.1  The matrix is carved into interpretable SUB-matrices by the (task, session, subject) "
            "relationship between the train and test recording, WITHOUT any averaging - every cell remains one "
            "recording -> recording accuracy, with recordings tick-labelled by subject+session. The slices are: "
            "cross-session (train and test from different sessions), cross-subject (different subjects; for "
            "session a only, session b only, and both), cross-task (train task X -> test task Y, viewed by "
            "training task and by test task, each for session a / b / both, all subject pairs), and "
            "within-recording (the block-CV accuracy of each recording on its own).")

    h2(d, "88.1  Colour scale and conventions (applies to every pairwise figure)")
    body(d, "The single-recording pairwise accuracies span a wide range (about 0.16 to 0.86 - small train and "
            "test sets make individual pairs noisy). To avoid hiding real values, the colour scale COVERS THE "
            "FULL RANGE with no clipping (0.15 to 0.90) and is DIVERGING, CENTRED ON CHANCE (0.50 = white). Two "
            "colour conventions are provided as separate figure sets: the decoding convention (BLUE = above "
            "chance, RED = below chance; folder _pairwise_submatrices_10072026 and the un-suffixed big-matrix "
            "PNGs), and the fMRI convention (RED = above chance, BLUE = below chance; folder "
            "_pairwise_submatrices_10072026_redhigh and the *_redhigh big-matrix PNGs). The two are identical "
            "except for the colour direction. The figures embedded below use the decoding (blue-high) "
            "convention.")
    table(d, ["task", "within-recording", "cross-session", "cross-subject", "cross-task (as train)",
              "cross-task (as test)"],
          [[t] + [f"{v:.3f}" for v in MEANS[t]] for t in TASKS])
    cap(d, "Table 88.1: mean balanced accuracy of each slice, per task (w8, full feature set; chance 0.50). "
           "n-back transfers best at EVERY level; rotation is the weakest within-recording; cross-task is at "
           "chance for all tasks.")

    h2(d, "88.2  Cross-session (train and test from different sessions)")
    img(d, "1_crosssession_bytask.png")
    cap(d, "Figure 88.1: per task, the 24x24 matrix (session a block then session b block on each axis) "
           "showing ONLY the two cross-session quadrants (train-a -> test-b and train-b -> test-a); the "
           "within-session quadrants are blank. The diagonal of each cross-session quadrant is the same "
           "subject across days.")
    body(d, "n-back is the only task with clearly above-chance cross-session transfer (mean 0.604) - the "
            "n-back panel is broadly blue, with some subjects (e.g. sub-02b as trainer) transferring strongly "
            "to session a. Colour, rotation and switch hover at chance (0.52-0.53), i.e. a load model learned "
            "on one day barely transfers to the other day for those tasks.")

    h2(d, "88.3  Cross-subject (different subjects)")
    img(d, "2_crosssubject_both_bytask.png")
    cap(d, "Figure 88.2: per task, the both-sessions 24x24 matrix showing only DIFFERENT-subject cells "
           "(same-subject cells blank). Companion figures 2_crosssubject_sesA/sesB give the same restricted "
           "to within session a and within session b (12x12 each).")
    body(d, "Again n-back stands out (mean cross-subject 0.602) while the other tasks sit near chance "
            "(0.51-0.52). The strongest teachers and the most decodable test recordings are almost all "
            "n-back recordings, matching the full-matrix reading in the previous section.")

    h2(d, "88.4  Cross-task (train one task, test another)")
    img(d, "3_crosstask_TRAINtask_both.png")
    cap(d, "Figure 88.3: cross-task transfer viewed BY TRAINING TASK (both sessions, all subject pairs): each "
           "panel fixes the training task (rows) and puts the three other tasks (columns, in separated blocks) "
           "as the test. Companion figures give the BY-TEST-TASK view and the session a / b splits.")
    body(d, "Cross-task transfer is at chance for every task pairing (per-task means 0.50-0.52), regardless of "
            "which task trains or tests and regardless of session. A cognitive-load model does not carry from "
            "one task to another here - the load code is largely task-specific at 8 s, consistent with the "
            "near-chance LOTO and cross-subject-and-cross-task numbers reported earlier.")

    h2(d, "88.5  Within-recording block-CV")
    img(d, "4_within_recording_bars.png", 7.2)
    cap(d, "Figure 88.4: within-recording block-CV balanced accuracy, one bar per recording, grouped and "
           "coloured by task (chance 0.50). This is the block-CV analogue of the (blank) matrix diagonal - "
           "each recording classified against itself with whole blocks held out.")
    body(d, "Within a single recording the load blocks are most separable for n-back (mean 0.659), then "
            "colour (0.619) and switch (0.602); rotation is the exception, averaging below chance (0.486), "
            "i.e. Easy vs High rotation blocks are barely separable even within one recording. The ordering "
            "matches every transfer slice above: the task with the cleanest within-recording signal (n-back) "
            "is also the one that transfers across sessions and subjects.")

    try:
        d.save(str(DOC))
        print("appended section 88 to", DOC.name)
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
