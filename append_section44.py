"""append_section44.py

Section 44: subjects-average aperiodic (1/f) EEG spectra, one panel per task x condition.
Opens with the mandatory numbered "which steps lead me to the results" provenance paragraph.
Slopes are read from the values printed by aperiodic_1f_plot.py (computed first).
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

# log-log slopes (2-40 Hz) printed by aperiodic_1f_plot.py
SLOPES = {
    ("color", "Easy"): -1.252, ("color", "High"): -1.281,
    ("nback", "Easy"): -1.262, ("nback", "High"): -1.291,
    ("rotation", "Easy"): -1.338, ("rotation", "High"): -1.323,
    ("switch", "Easy"): -1.286, ("switch", "High"): -1.319,
}


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("44.") for p in d.paragraphs):
        raise SystemExit("Section 44 already present.")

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

    d.add_heading("44. Subjects-average aperiodic (1/f) EEG spectra by task and condition", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source", "the same 96 BIDS recordings (12 subjects 001-013 no 006 x 2 sessions x 4 "
        "tasks), 1200 Hz, 64 EEG + ECG/GSR/Resp.")
    sub("1.2", "Labels", "Easy/High load fixed per block; block order E,H,H,E,E,H,H,E (color of the "
        "first three subjects is 6 blocks E,H,H,E,E,H).")

    stephead(2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Pipeline", "the section-42 pipeline: standard_1020 montage, drop A1/A2, EEG band-pass "
        "0.5-40 Hz (MNE), task-block extraction, pyprep bad-channel interpolation, average reference, "
        "FastICA removal of cardiac/ocular/muscle components. 62 clean EEG channels per recording.")
    sub("2.2", "Channels used", "this analysis uses only the 62 EEG channels (the kept EOG channels are "
        "ignored here).")

    stephead(3, "Windowing / segmentation")
    sub("3.1", "Trials", "locate 'stimulus' annotations, skip training stimuli, take the 8 s window after "
        "each real-trial stimulus, labelled Easy or High by its block.")
    sub("3.2", "Downsample", "EEG is downsampled 1200 -> 300 Hz (the 1/f range of interest is <= 40 Hz, "
        "far under the 150 Hz Nyquist). Only full-length 8 s windows are used (so every window has the "
        "same length for a fair spectral average).")

    stephead(4, "Spectral estimation (the 1/f spectrum)")
    sub("4.1", "Welch PSD per window", "for each 8 s window, a Welch power spectral density (Hamming "
        "window, 2 s sub-segments, 50% overlap) over 2-40 Hz, computed per channel and then AVERAGED "
        "across the 62 EEG channels -> one whole-head spectrum per window.")
    sub("4.2", "Per recording", "average the per-window spectra within each condition -> an Easy spectrum "
        "and a High spectrum per recording.")

    stephead(5, "Pooling and NORMALIZATION (the key step for a fair 1/f average)")
    sub("5.1", "Pool sessions", "for each subject, pool both sessions of a task (window-weighted) -> one "
        "Easy and one High spectrum per subject per task.")
    sub("5.2", "Per-subject common-scale normalization", "divide BOTH the Easy and the High spectrum of a "
        "subject by a SINGLE scalar - the mean broadband (2-40 Hz) power across that subject's two "
        "conditions. This removes between-subject amplitude differences (skull/impedance), so a few "
        "high-amplitude subjects cannot dominate the group average, WHILE preserving the within-subject "
        "Easy-vs-High contrast (both conditions share the same divisor). The panels therefore show "
        "spectral SHAPE, comparable across subjects, tasks and conditions.")

    stephead(6, "Group average")
    sub("6.1", "Geometric mean", "combine the 12 subjects by the GEOMETRIC mean (the mean of log10 power) "
        "- the appropriate average for multiplicative 1/f spectra - and shade +/-1 SEM computed in log "
        "space.")

    stephead(7, "Plot")
    sub("7.1", "Layout", "4 tasks (rows) x 2 conditions (columns) = 8 panels, log-log axes, shared "
        "limits. The grey band marks the alpha range (8-13 Hz).")
    sub("7.2", "Aperiodic slope", "each panel is annotated with a simple log-log straight-line slope over "
        "2-40 Hz (descriptive only - it is NOT a peak-removed aperiodic exponent, so it still includes "
        "the alpha/beta bumps).")
    sub("7.3", "Script", "aperiodic_1f_plot.py -> _aperiodic_1f.png.")

    d.add_heading("44.1  The spectra", level=2)
    normal("Every panel shows the expected scale-free 1/f decay with a clear alpha peak (~10 Hz) riding "
           "on the aperiodic background, plus a smaller beta shoulder. Because of the normalization the "
           "vertical axis is normalized power (arbitrary units); panels are directly comparable in shape.")
    if (HERE / "_aperiodic_1f.png").exists():
        d.add_picture(str(HERE / "_aperiodic_1f.png"), width=Inches(6.3))
        cap("Figure 44.1: subjects-average (n=12) aperiodic 1/f EEG spectrum per task x condition. "
            "Per-subject common-scale normalized, geometric mean across subjects, shaded +/-1 SEM; grey "
            "band = alpha 8-13 Hz. Blue = Easy, orange = High.")

    d.add_heading("44.2  Aperiodic slope by task and condition", level=2)
    normal("Simple log-log slope over 2-40 Hz (more negative = steeper 1/f). Values are in the typical "
           "broadband-EEG aperiodic range.")
    rows = []
    for task, tlabel in [("color", "color"), ("nback", "n-back"),
                         ("rotation", "rotation"), ("switch", "switch")]:
        e = SLOPES[(task, "Easy")]; h = SLOPES[(task, "High")]
        rows.append([tlabel, f"{e:+.3f}", f"{h:+.3f}", f"{h - e:+.3f}"])
    table(["Task", "Easy slope", "High slope", "High - Easy"], rows)

    d.add_heading("44.3  Interpretation", level=2)
    normal("The shapes are textbook: a 1/f aperiodic background (slope around -1.25 to -1.34) with an "
           "alpha peak near 10 Hz in every task and condition, confirming the preprocessing leaves a "
           "clean, physiological broadband spectrum. The Easy-vs-High differences are small and only "
           "partly consistent: in three of the four tasks (color, n-back, switch) the High-load slope is "
           "slightly STEEPER (more negative) than Easy, by about 0.03; rotation is the exception (Easy "
           "slightly steeper). A steeper aperiodic slope under higher load would be in line with reports "
           "that the 1/f exponent tracks cortical state / excitation-inhibition balance, but here the "
           "effect is tiny and not in the same direction for every task.")
    normal("Two honest caveats. (1) These are SIMPLE log-log slopes that still contain the alpha and beta "
           "peaks, so they conflate the true aperiodic exponent with oscillatory power; a peak-removed "
           "fit (e.g. FOOOF / specparam) would be needed to claim an aperiodic-exponent effect. (2) The "
           "normalization deliberately removes absolute amplitude, so these panels are about spectral "
           "SHAPE, not the overall power difference between conditions (the posterior-alpha amplitude "
           "effect that drives the decoding lives partly in that removed amplitude and is examined "
           "elsewhere, sections 13/36). Net: a clean, well-normalized 1/f view that is consistent with - "
           "but does not by itself establish - a load effect on the aperiodic slope.")

    try:
        d.save(str(DOC))
        print("Appended section 44 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
