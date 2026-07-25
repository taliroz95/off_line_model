"""append_section50.py

Section 50: physiological channel-quality audit (is the ECG/GSR channel selector good?) +
per-recording corrupted-channel masking + its effect on decoding. Opens with the numbered
provenance paragraph.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import docx
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("50.") for p in d.paragraphs):
        raise SystemExit("Section 50 already present.")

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

    d.add_heading("50. Physiological channel quality: selector audit and corrupted-recording masking",
                  level=1)
    bold("Which steps lead me to the results that are shown in this section:")
    stephead(1, "Motivation")
    sub("1.1", "Question", "section 49 found subjects whose ECG/GSR features are corrupted; this section "
        "asks whether the channel-quality SELECTOR is at fault, detects the corrupted recordings across "
        "BOTH sessions, masks them, and measures the effect on decoding.")
    stephead(2, "Selector audit")
    sub("2.1", "What the selector does", "preprocessing keeps the better of the two ECG (and two GSR) "
        "channels per recording: ECG by the mean neurokit2 ecg_quality (template match); GSR by a score "
        "= number of phasic SCRs + tanh(std).")
    sub("2.2", "Test", "for outlier subjects (sub-001, sub-007) vs a good subject (sub-002), the quality "
        "of BOTH raw channels was recomputed and compared with the one the selector kept.")
    stephead(3, "Per-recording detection & masking")
    sub("3.1", "Detection", "for each of the 96 recordings, the within-recording standard deviation of a "
        "marker feature (GSR: gsr_mean_SCL; ECG: ecg_std_HR) is robust-z-scored (MAD) across recordings; "
        "|z|>5 flags that modality as corrupted in that recording.")
    sub("3.2", "Masking", "the flagged modality's features are set to NaN in a non-destructive copy "
        "(features_physio_25062026_masked); the leak-free per-fold NaN filter then drops them. Scripts: "
        "mask_bad_physio.py (+ the diagnostic in this section's text).")
    stephead(4, "Re-decode")
    sub("4.1", "Compare", "physio-only and both re-run (four regimes, block-level linear) on the unmasked "
        "vs masked physiology; EEG is unchanged.")

    # 50.1 audit
    d.add_heading("50.1  Is the channel selector 'not good'? It picks the right channel, but has two gaps",
                  level=2)
    normal("The selector is NOT choosing the wrong channel - it consistently keeps the cleaner one - but "
           "two real weaknesses let bad recordings through. Channel qualities (ses-a n-back):")
    table(["Subject", "GSR1 qual/std", "GSR2 qual/std", "kept", "ECG1/ECG2 qual", "kept"],
          [["sub-002 (good)", "10 / 9e-7", "148 / 2e-9", "GSR2", "0.93 / 0.95", "ECG2"],
           ["sub-001", "15 / 2.6e-7", "86 / 2e-9", "GSR2", "0.87 / 0.91", "ECG2"],
           ["sub-007", "14 / 2e-7", "89 / 5e-10", "GSR2", "0.77 / 0.79", "ECG2"]])
    sub("Gap 1", "No absolute quality gate", "the selector always keeps the better of two and never asks "
        "whether even the best is usable. sub-007's ECG is 0.79 vs a good 0.95 - clearly degraded - yet "
        "nothing flags it. Re-running the selector cannot help: the OTHER channel is worse.")
    sub("Gap 2", "The GSR metric is crude", "it is essentially the SCR count, and it returns 86-148 "
        "'SCRs' per 120 s (~40-75/min) for everyone - physiologically impossible (real spontaneous SCR "
        "rate is ~1-20/min); it is counting ripples/transients as SCRs and has NO penalty for large "
        "transient excursions - exactly the artifact that corrupts the kept channel (a clean baseline, "
        "std ~2e-9 like the good subject, but rare spikes, range ~3.5e-7). The ranking works, but the "
        "absolute scores are meaningless. The ECG metric (template match) is more principled but also "
        "has no absolute gate.")
    normal("Recommended selector improvements (future preprocessing): add an absolute quality threshold "
           "per modality (below it -> mark the modality unusable); and replace the GSR score with one "
           "that penalises implausible SCR rate and large transient excursions instead of rewarding peak "
           "count. These need a re-preprocess to change channel choices, but per the evidence that would "
           "not recover these subjects, so the practical fix is masking (below), not re-selection.")

    # 50.2 masking
    d.add_heading("50.2  Corrupted recordings detected and masked (both sessions)", level=2)
    normal("The per-recording detector flags, and independently REDISCOVERS the previously documented "
           "sub-004 ses-b GSR corruption (all four of its ses-b tasks, z up to ~22,000) - validating the "
           "method. The corruption is recording-specific, not whole-subject.")
    table(["Modality", "Masked recordings", "n"],
          [["GSR", "colors_01a, switch_01a, switch_07a, nback_02b, colors_04b, nback_04b, rotation_04b, "
            "switch_04b", "8"],
           ["ECG", "rotation_01b, switch_01b, rotation_07a, rotation_07b, switch_07a, switch_07b", "6"]])

    # 50.3 effect
    d.add_heading("50.3  Effect of masking on decoding (block-level linear)", level=2)
    table(["Feature set", "Mask", "within", "LOSO", "LOTO", "x-session"],
          [["physio", "unmasked", "0.558", "0.539", "0.513", "0.532"],
           ["physio", "masked", "0.554", "0.505", "0.508", "0.534"],
           ["both", "unmasked", "0.549", "0.576", "0.530", "0.551"],
           ["both", "masked", "0.549", "0.584", "0.533", "0.548"]])

    d.add_heading("50.4  Interpretation", level=2)
    normal("Masking the corrupted channels does two clean things. (1) physio-only cross-subject LOSO "
           "falls to ~chance (0.539 -> 0.505): part of the apparent physiological cross-subject 'signal' "
           "was the corrupted-channel artifacts, not physiology - so masking makes the physio result more "
           "honest, consistent with the section-33/42 finding that physiology is near chance. (2) the "
           "combined model's cross-subject LOSO IMPROVES (0.576 -> 0.584) and cross-task slightly "
           "(0.530 -> 0.533), because the noisy corrupted features no longer dilute the EEG-led model; "
           "within-subject and cross-session are unchanged. So the masking is justified: it removes "
           "artifactual signal and a source of noise, at no cost. The masked features live in "
           "features_physio_25062026_masked (non-destructive); sections 42-49 used the unmasked set and "
           "stand as their record. Bottom line on the original question: the selector is not picking the "
           "wrong channel, but it lacks a quality gate and the GSR metric is crude - and the corrupted "
           "recordings are best handled by masking, which is now done.")

    try:
        d.save(str(DOC))
        print("Appended section 50 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
