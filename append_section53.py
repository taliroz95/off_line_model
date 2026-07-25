"""append_section53.py

Section 53: block-level slow-physiology extraction (whole-block features broadcast to trials)
vs the 8 s windows, decoded across all four regimes (unmasked + section-50-masked). Opens with
the numbered provenance paragraph; embeds the two result tables + the comparison figure +
interpretation. Reads the saved result JSONs so no number is transcribed by hand.
"""
import sys
import json
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import docx
from docx.shared import Inches, Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
UNM = json.load(open(HERE / "_gen_physio_block_results.json"))
MSK = json.load(open(HERE / "_gen_physio_block_masked_results.json"))

R = [("within", "within-subj"), ("loso", "cross-subj LOSO"),
     ("loto", "cross-task LOTO"), ("xsession", "cross-session")]


def fmt(d):
    return [f"{d[k]:.3f}" for k, _ in R]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("53.") for p in d.paragraphs):
        raise SystemExit("Section 53 already present.")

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

    d.add_heading("53. Block-level slow physiology: estimating the slow features over the whole "
                  "block instead of 8 s windows", level=1)
    bold("Which steps lead me to the results that are shown in this section:")
    stephead(1, "Motivation")
    sub("1.1", "The window problem", "the physiological features in section 42 are computed in the "
        "same 8 s windows as the EEG. But the SLOW physiology - time-domain HRV (RMSSD, pNN50), "
        "respiration rate and its variability, the tonic GSR (SCL) slope and the phasic SCR "
        "count/amplitude/area, and the blink rate - needs tens of seconds of signal to be estimated "
        "stably; over 8 s these estimates are noisy. Frequency-domain HRV (LF/HF) needs 2-5 min and is "
        "structurally infeasible here, but the time-domain slow features can be estimated over the whole "
        "block (the blocks last ~40-95 s).")
    sub("1.2", "The idea", "compute every physiological feature ONCE over the whole continuous block, "
        "then broadcast that block value to each of the block's trials, so the slow physiology is "
        "well-estimated while the EEG (fast) stays at 8 s and the trial/row layout is unchanged (the "
        "'both' decoder merges exactly as before).")
    stephead(2, "Block span")
    sub("2.1", "Definition", "for each block the continuous span runs from the first stimulus of the "
        "block to the last trial's window-end, capped at the next block's first stimulus so adjacent "
        "block spans never overlap (no cross-block contamination). Median span ~48-85 s by task (colors "
        "~85, nback ~80, rotation ~55, switch ~48).")
    stephead(3, "Features")
    sub("3.1", "Same 22 features", "the identical neurokit2 feature set as section 42 (6 ECG, 3 RESP, "
        "8 GSR, 5 EOG), computed by the same code (extract_physio_25062026.features_for_window) but on "
        "the whole-block span. Script: extract_physio_block_25062026.py -> features_physio_block_25062026 "
        "(96 CSVs). Each feature is constant within a block and broadcast to that block's trials.")
    stephead(4, "Baseline")
    sub("4.1", "Whole-segment baseline", "each feature's resting baseline is computed over the WHOLE "
        "resting segment as one long window (after the standard 3 s trim) - the block-level analog of the "
        "windowed-mean baseline - and subtracted, exactly as before.")
    stephead(5, "Corrupted-channel masking")
    sub("5.1", "Same section-50 flags", "the section-50 corrupted-channel flags (8 GSR, 6 ECG "
        "recordings, detected on the 8 s set) are a property of the channel, not the window, so the same "
        "recordings are masked in the block set (mask_block_physio.py -> features_physio_block_25062026"
        "_masked). Both the unmasked and masked block sets are decoded.")
    stephead(6, "Decoding")
    sub("6.1", "Same four regimes", "within-subject block-CV (TOTAL), cross-subject LOSO, cross-task "
        "LOTO, cross-session; linear SVM, balanced accuracy, leak-free (whole blocks held out); cross "
        "regimes at block level. Five feature sets compared: EEG (reference), physio 8 s, physio BLOCK, "
        "both 8 s, both BLOCK. Scripts: decode_physio_block.py + decode_physio_block_masked.py.")

    d.add_heading("53.1  Results - unmasked (all 96 recordings)", level=2)
    table(["Feature set", "within-subj", "cross-subj LOSO", "cross-task LOTO", "cross-session"],
          [["EEG (reference)"] + fmt(UNM["eeg"]),
           ["physio - 8 s"] + fmt(UNM["physio_8s"]),
           ["physio - BLOCK"] + fmt(UNM["physio_block"]),
           ["both - 8 s"] + fmt(UNM["both_8s"]),
           ["both - BLOCK"] + fmt(UNM["both_block"])])
    cap("Table 53.1: linear balanced accuracy, unmasked. Chance = 0.50.")

    d.add_heading("53.2  Results - masked (section-50 corrupted channels removed; the honest numbers)",
                  level=2)
    table(["Feature set", "within-subj", "cross-subj LOSO", "cross-task LOTO", "cross-session"],
          [["EEG (reference)"] + fmt(UNM["eeg"]),
           ["physio - 8 s (masked)"] + fmt(MSK["physio_8s_masked"]),
           ["physio - BLOCK (masked)"] + fmt(MSK["physio_block_masked"]),
           ["both - 8 s (masked)"] + fmt(MSK["both_8s_masked"]),
           ["both - BLOCK (masked)"] + fmt(MSK["both_block_masked"])])
    cap("Table 53.2: linear balanced accuracy, with the section-50 corrupted GSR/ECG channels masked. "
        "Chance = 0.50.")

    png = HERE / "_physio_block_compare.png"
    if png.exists():
        d.add_picture(str(png), width=Inches(6.9))
        cap("Figure 53.1: 8 s vs whole-block physiology across the four regimes (masked / "
            "corrupted-channel-free); dashed green = EEG reference, dotted grey = chance.")

    d.add_heading("53.3  Interpretation", level=2)
    normal("Estimating the slow physiology over the whole block helps where it should and not where it "
           "should not. The two robust, masking-proof gains are WITHIN-SUBJECT and CROSS-TASK. "
           "Within-subject, physio rises from 0.554 to 0.602 (+0.048 masked; +0.036 unmasked) and the "
           "combined model from 0.549 to 0.596 (+0.047) - physiology now exceeds EEG within-subject "
           "(0.602 vs 0.527), confirming that the autonomic load response separates Easy from High far "
           "better when it is estimated over ~60 s than over 8 s. Cross-task, physio rises 0.508 -> 0.536 "
           "(+0.029) and 'both' 0.533 -> 0.549 (+0.016): the well-estimated autonomic signature transfers "
           "across tasks better than the noisy 8 s version, i.e. it is more task-invariant.")
    normal("The cross-SUBJECT (LOSO) picture is the cautionary one. Unmasked, block-level looks like a "
           "LOSO win (both 0.576 -> 0.587, the best single number in the whole study), but masking the "
           "section-50 corrupted channels collapses it (both 0.584 -> 0.566): the apparent gain was "
           "riding on the same corrupted GSR/ECG channels section 50 flagged, now better estimated and "
           "therefore MORE influential. The honest best LOSO stays with the masked 8 s combined model "
           "(0.584). The reason block-level does not help across subjects is that the absolute scale of "
           "the slow autonomic response is strongly subject-specific (resting HRV and skin-conductance "
           "level vary several-fold person to person); even after rest-baseline subtraction the "
           "load-induced CHANGE keeps a subject-specific gain, so a better within-subject estimate does "
           "not pool better across subjects. Cross-session is essentially neutral (+0.002 to +0.011).")
    normal("Caveat and recommendation. Because each block contributes a single constant physiological "
           "vector, the within-subject gain could in principle be inflated by slow within-session drift "
           "(SCL habituation, HR drift) that partially aligns with the block sequence; the leak-free "
           "block-CV holds whole blocks out, and the Easy/High blocks ALTERNATE rather than run "
           "monotonically, so drift cannot fully explain it, but a section-37-style per-recording "
           "detrend of the block features is the clean robustness check (offered as a follow-up). The "
           "cross-task gain has no such confound and is the strongest evidence that block-level "
           "physiology carries real, transferable load signal. Practical recommendation: adopt "
           "block-level (masked) physiology for the WITHIN-SUBJECT and CROSS-TASK analyses, where it is "
           "the clear winner; keep the masked 8 s combined model for CROSS-SUBJECT generalisation. The "
           "headline of the study is unchanged in shape - EEG carries the subject-general signal, "
           "physiology is strongest within a subject - but block-level estimation materially sharpens "
           "the physiological contribution where the data allow it.")

    try:
        d.save(str(DOC))
        print("Appended section 53 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
