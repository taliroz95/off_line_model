"""append_section47.py

Section 47: per-trial feature drift by subject (ses-a) - scatter of every baseline-corrected
feature except the single-channel EEG powers, coloured by subject, with per-subject block-mean
drift lines and Easy/High block shading. Opens with the numbered provenance paragraph; embeds
the four per-task figures from drift_dots_plot.py.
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
FIGS = [("color", "color"), ("nback", "n-back"), ("rotation", "rotation"), ("switch", "switch")]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("47.") for p in d.paragraphs):
        raise SystemExit("Section 47 already present.")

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

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)

    d.add_heading("47. Per-trial feature drift by subject (ses-a): inter-subject offsets and "
                  "drift shapes", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source", "the section-42 preprocessed recordings; this section uses ses-a only "
        "(12 subjects 001-013 no 006), 4 tasks.")
    sub("1.2", "Labels", "Easy/High fixed per block; block order E,H,H,E,E,H,H,E (the first three "
        "subjects' color task is 6 blocks E,H,H,E,E,H).")

    stephead(2, "Preprocessing  (preprocessing_25062026.py)")
    sub("2.1", "Pipeline", "standard_1020 montage, drop A1/A2, EEG 0.5-40 Hz (MNE), task-block "
        "extraction, pyprep bad-channel interpolation, average reference, FastICA removal of cardiac/"
        "ocular/muscle ICs; the blink/eye ICs are kept as EOG channels; physiology cleaned by neurokit2.")

    stephead(3, "Windowing / segmentation")
    sub("3.1", "Trials", "the 8 s window after each real-trial stimulus, labelled Easy/High by block; "
        "EEG downsampled 1200 -> 300 Hz for the spectral features.")

    stephead(4, "Feature extraction - which features are plotted")
    sub("4.1", "Plotted (27)", "the 5 workload EEG aggregates (frontal theta, posterior alpha, "
        "fronto-central low-beta, theta/alpha ratio, engagement index) and the 22 neurokit2 physio "
        "features (ECG/HRV, respiration, GSR/SCR, and the kept-EOG ocular features).")
    sub("4.2", "Excluded", "the 186 SINGLE-CHANNEL EEG powers (theta/alpha/beta per channel) are NOT "
        "shown - one panel each would be unreadable; the workload aggregates summarise them by region.")

    stephead(5, "Baseline correction")
    sub("5.1", "Express vs rest", "every value is the trial feature referenced to that session's own "
        "rest (powers in dB, ratios/index/physio by subtraction), so 0 on the y-axis = the resting level.")

    stephead(6, "This section's processing - the visualization")
    sub("6.1", "One dot per trial", "for each task and each feature, every trial's baseline-corrected "
        "value is plotted at its trial index within the recording (x-axis), coloured by SUBJECT.")
    sub("6.2", "Drift shape", "each subject's per-block mean is drawn as a connected line over the dots, "
        "so the within-session drift SHAPE (and how non-linear it is) is visible per subject.")
    sub("6.3", "Block shading", "the background is shaded by the Easy/High block structure, so one can "
        "see whether a feature's drift tracks the blocks/condition.")

    stephead(7, "Plot")
    sub("7.1", "Layout", "one figure per task (4 figures), 27 panels each (5 workload EEG + 22 physio). "
        "Script: drift_dots_plot.py -> _drift_dots_<task>.png.")

    d.add_heading("47.1  What to look for", level=2)
    normal("Three things this view makes visible that the summary statistics (sections 37, 42-45) only "
           "imply: (1) INTER-SUBJECT OFFSETS - for many features the subjects occupy clearly different "
           "vertical bands even after baseline correction, i.e. people sit at different levels; (2) the "
           "WITHIN-SESSION DRIFT - the per-subject block-mean lines slope/curve over the session rather "
           "than staying flat; (3) the INTER-SUBJECT DIFFERENCE IN DRIFT SHAPE - the lines are not "
           "parallel, so the drift is not a single shared trend but varies in size and shape from person "
           "to person. Together these are exactly why pooled cross-subject decoding is hard and why "
           "per-subject normalization (baseline correction) and within-session detrending (section 37) "
           "help. The block shading shows that, for most features, the drift is a slow time trend that "
           "does not simply flip with each Easy/High block - consistent with the section-23/37 finding "
           "that the early-session drift is largely time-on-task, not a pure load contrast.")

    for task, tlabel in FIGS:
        png = HERE / f"_drift_dots_{task}.png"
        if png.exists():
            d.add_heading(f"47.{2 + FIGS.index((task, tlabel))}  {tlabel}", level=2)
            d.add_picture(str(png), width=Inches(6.9))
            cap(f"Figure 47.{2 + FIGS.index((task, tlabel))}: {tlabel} task, ses-a. Each panel = one "
                f"feature; one dot per trial coloured by subject (12 subjects); line = that subject's "
                f"per-block means (drift shape); background shaded by Easy/High blocks; y = baseline-"
                f"corrected value (0 = rest). Single-channel EEG powers excluded.")

    try:
        d.save(str(DOC))
        print("Appended section 47 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
