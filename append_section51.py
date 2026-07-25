"""append_section51.py

Section 51: 96x96 recording-level pairwise transfer matrices (train on one recording, test on
another), for EEG / physio / both, without and with per-recording drift correction. Opens with
the numbered provenance paragraph; embeds the 2x3 matrix figure + the structure table.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import docx
from docx.shared import Inches, Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("51.") for p in d.paragraphs):
        raise SystemExit("Section 51 already present.")

    def bold(t):
        p = d.add_paragraph(); p.add_run(t).bold = True

    def normal(t):
        d.add_paragraph(t, style="Normal")

    def stephead(n, title):
        p = d.add_paragraph(); p.add_run(f"Step {n} - {title}").bold = True

    def sub(num, title, text):
        p = d.add_paragraph()
        p.add_run(f"{num}  ").bold = True
        if title:
            p.add_run(f"{title}: ").bold = True
        p.add_run(text)
        p.paragraph_format.left_indent = Pt(20)

    def table(headers, rows):
        t = d.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
        for i, h in enumerate(headers):
            t.rows[0].cells[i].text = h
        for row in rows:
            c = t.add_row().cells
            for i, v in enumerate(row):
                c[i].text = str(v)
        return t

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)

    d.add_heading("51. Recording-to-recording transfer matrices (96 x 96), with and without drift "
                  "correction", level=1)
    bold("Which steps lead me to the results that are shown in this section:")
    stephead(1, "Data & feature sets")
    sub("1.1", "Recordings", "all 96 recordings (12 subjects x 2 sessions x 4 tasks).")
    sub("1.2", "Feature sets", "three: EEG (191), physio (22; the section-50 MASKED set), and both. "
        "Each baseline-corrected as before.")
    stephead(2, "The matrix")
    sub("2.1", "Definition", "cell (row i, column j) = the BALANCED accuracy of an Easy/High classifier "
        "TRAINED on all trials of recording i and TESTED on all trials of recording j. Off-diagonal cells "
        "are leak-free by construction (i and j are different recordings); the diagonal (train=test) is "
        "the self-fit (a near-1.0 overfit reference shown dark - the monochromatic equivalent of the red "
        "diagonal in the reference/Sveta plot).")
    sub("2.2", "Level", "trial-level (each recording's ~96-344 trials), so a single recording is enough "
        "to fit and to test on.")
    stephead(3, "Per-pair pipeline")
    sub("3.1", "Train", "on recording i: drop features that are NaN or near-constant on i, z-score with a "
        "StandardScaler fit on i, fit a linear SVM (C=1).")
    sub("3.2", "Test", "restrict recording j to the surviving features, impute any NaN with the training "
        "means, apply the training scaler, predict, score balanced accuracy.")
    stephead(4, "Drift correction (the 'with' matrices)")
    sub("4.1", "Per-recording detrend", "each recording is detrended by its OWN per-feature linear trend "
        "against block position (1-8), keeping the mean - the label-free section-37 detrend - applied to "
        "BOTH the training and the test recording before the pipeline above. (Each recording uses its own "
        "trend; nothing about the labels or the other recording is used, so it stays leak-free.)")
    stephead(5, "Plot")
    sub("5.1", "Layout", "SIX separate big figures (one per feature set x drift condition), single-hue "
        "Blues (vmin 0.40, vmax 1.00 as in the reference plot), with EVERY recording labelled on both "
        "axes; recordings ordered by subject, then session, then task. Scripts: build_transfer_matrices.py "
        "-> _transfer_<set>_<drift>.png + .npz.")

    d.add_heading("51.1  The matrices (six big monochromatic plots)", level=2)
    normal("Mono-colour (Blues) heatmaps, every recording labelled on both axes (model = TRAIN on the "
           "row recording; data = TEST on the column recording); darker = higher balanced accuracy; "
           "chance = 0.50; the dark diagonal is the trivial self-fit (overfit) reference. Open each figure "
           "at full size to read the individual recording labels.")
    figs = [("eeg", "nodrift", "EEG, no drift correction"),
            ("eeg", "drift", "EEG, WITH drift correction"),
            ("physio", "nodrift", "physio (masked), no drift correction"),
            ("physio", "drift", "physio (masked), WITH drift correction"),
            ("both", "nodrift", "both, no drift correction"),
            ("both", "drift", "both, WITH drift correction")]
    for fs, tag, lab in figs:
        png = HERE / f"_transfer_{fs}_{tag}.png"
        if png.exists():
            d.add_picture(str(png), width=Inches(6.9))
            cap(f"Figure 51.1: {lab}. Rows = TRAIN recording, columns = TEST recording; balanced "
                f"accuracy (Blues, 0.40-1.00); dark diagonal = self-fit.")

    d.add_heading("51.2  Structure (mean balanced accuracy by relationship)", level=2)
    table(["Feature set", "Drift corr.", "all off-diag", "same subject", "diff subject", "same task",
           "diff task"],
          [["EEG", "no", "0.507", "0.516", "0.507", "0.515", "0.505"],
           ["EEG", "with", "0.508", "0.517", "0.507", "0.515", "0.505"],
           ["physio (masked)", "no", "0.501", "0.512", "0.500", "0.511", "0.498"],
           ["physio (masked)", "with", "0.501", "0.512", "0.500", "0.511", "0.498"],
           ["both", "no", "0.506", "0.513", "0.505", "0.520", "0.502"],
           ["both", "with", "0.507", "0.513", "0.506", "0.520", "0.502"]])

    d.add_heading("51.3  Interpretation", level=2)
    normal("Two things stand out. (1) Single-recording -> single-recording transfer is weak - the whole "
           "OFF-DIAGONAL matrix sits near chance (mean ~0.50-0.51; the dark diagonal is just the trivial "
           "train=test self-fit) - because a model trained on ONE small recording "
           "(8 blocks) is a noisy, near-overfit estimate that barely generalises. (2) Within that, there "
           "is faint but consistent STRUCTURE: training transfers slightly better to the SAME subject's "
           "other recordings (~0.516 vs 0.507 for EEG) and to the SAME task in other subjects/sessions "
           "(~0.515-0.520 vs ~0.502-0.505), echoing the within-subject and within-task consistency seen "
           "in the pooled analyses (sections 32-42). Same-session adds nothing.")
    normal("Crucially, the per-recording drift correction makes essentially NO difference here (every "
           "cell-average moves by <= 0.001). This is not a contradiction of section 37, where detrending "
           "helped: there the gain came from (a) within-subject BLOCK-CV, where the drift directly "
           "scatters same-condition blocks of the SAME recording, and (b) POOLED cross-subject training, "
           "where removing each training subject's drift made the pooled subjects more comparable. In "
           "this matrix neither applies - training and testing are SEPARATE single recordings, so the "
           "within-recording drift is just a per-recording offset/slope that the train-fit scaler and the "
           "separate-recording split already absorb. In other words, the within-session drift is not what "
           "limits single-recording transfer; the limits are the small training size and the genuine "
           "subject- and task-specific differences in the load signature. Drift correction is worth doing "
           "where it bites (within-subject block-CV, pooled cross-subject), not for single->single "
           "transfer.")

    try:
        d.save(str(DOC))
        print("Appended section 51 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
