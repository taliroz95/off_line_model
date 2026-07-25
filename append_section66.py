"""append_section66.py
Section 66: TARGET-locked n-back ERP - the classic P3b load reduction that the all-stimulus average
masks. Fully self-contained, explicit opening paragraph (NO cross-references). Embeds
_erp_target_nback.png. NON-DESTRUCTIVE (appends; guards if present).
"""
import sys
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
from docx.shared import Pt, Inches

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
# from erp_target_nback.py (24 n-back recordings, both sessions; Wilcoxon across 12 subjects):
STATS = [
    ("TARGET (match)", "P3b 300-500 ms", "+3.60", "+2.64", "-0.96", "0.016", "10/12 reduced"),
    ("TARGET (match)", "late 500-800 ms", "+1.79", "+2.00", "+0.21", "0.470", "8/12 up (ns)"),
    ("non-target", "P3b 300-500 ms", "+1.02", "+2.09", "+1.07", "<0.001", "12/12 up"),
    ("non-target", "late 500-800 ms", "+0.85", "+1.95", "+1.10", "<0.001", "12/12 up"),
]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("66.") for p in d.paragraphs):
        raise SystemExit("Section 66 already present.")

    def bold(t): p = d.add_paragraph(); p.add_run(t).bold = True
    def normal(t): d.add_paragraph(t, style="Normal")
    def stephead(n, t): p = d.add_paragraph(); p.add_run(f"Step {n} - {t}").bold = True
    def sub(num, title, text):
        p = d.add_paragraph(); p.add_run(f"{num}  ").bold = True
        if title: p.add_run(f"{title}: ").bold = True
        p.add_run(text); p.paragraph_format.left_indent = Pt(20)
    def table(h, rows):
        t = d.add_table(rows=1, cols=len(h)); t.style = "Light Grid Accent 1"
        for i, x in enumerate(h): t.rows[0].cells[i].text = x
        for r in rows:
            c = t.add_row().cells
            for i, v in enumerate(r): c[i].text = str(v)
    def cap(s): p = d.add_paragraph(s); p.runs[0].font.size = Pt(9); p.runs[0].italic = True
    def img(name, w=6.6):
        fp = HERE / name
        if fp.exists(): d.add_picture(str(fp), width=Inches(w))

    d.add_heading("66. Target-locked n-back ERP: the classic P3b load reduction that the all-stimulus "
                  "average hides", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "EEG", "BIDS-format EEG recordings at 1200 Hz (64 EEG, 10-20 layout); the 24 n-back "
        "recordings (12 subjects x 2 sessions).")
    sub("1.2", "Behaviour", "the matching behavioural log per n-back recording (Subjects/'results only'/"
        "{a,b}/subj_0XX{a,b}_nback_*.xlsx), which records for EVERY trial: the block, the condition "
        "(back_0 = 0-back = Easy, back_2 = 2-back = High), whether a response was required "
        "(correct_response = 'keypress' for a MATCH/TARGET, 'no_keypress' for a non-target), the "
        "response, reaction time, accuracy, and the phase (TRAIN vs TEST).")
    sub("1.3", "Labels", "Easy/High load is the n-back level; the new label here is TARGET vs "
        "NON-TARGET (a target is a match that requires a keypress).")

    stephead(2, "Preprocessing  (batch_preprocessed_data_25062026)")
    sub("2.1", "EEG cleaning", "standard_1020 montage, drop A1/A2 (62 EEG); zero-phase FIR (Hamming) "
        "0.5-40 Hz; pyprep bad-channel interpolation; average reference; FastICA removal of "
        "cardiac/ocular/muscle components (ocular removal is essential for a clean posterior ERP).")

    stephead(3, "Windowing / segmentation + behaviour alignment")
    sub("3.1", "Epoch", "EEG downsampled 1200 -> 300 Hz; a stimulus-locked epoch from -200 to +800 ms "
        "is cut at each TEST-block stimulus (inside the ~2 s inter-stimulus interval).")
    sub("3.2", "Aligning behaviour to EEG", "the behavioural TEST-phase trials (phase == 'TEST') are "
        "taken in order and aligned one-to-one with the EEG test stimuli (both are the same test-trial "
        "sequence); each EEG epoch thereby inherits its trial's condition (Easy/High) and its "
        "TARGET/non-target flag. Practice/training trials are excluded.")

    stephead(4, "Feature extraction - the region ERP")
    sub("4.1", "Region", "epochs are averaged over the CENTRO-PARIETAL region (Pz/CPz/CP1/CP2/P1/P2), "
        "the scalp site of the P300/P3b - the classic amplitude-graded index of "
        "stimulus-evaluation/resource allocation, which in oddball and n-back tasks is a TARGET-locked "
        "component (Polich 2007; Kok 2001; Watter et al. 2001).")

    stephead(5, "Baseline / normalization")
    sub("5.1", "Pre-stimulus baseline", "each epoch is baseline-corrected by subtracting its own -200 "
        "-> 0 ms pre-stimulus mean.")

    stephead(6, "This section's processing - target x load")
    sub("6.1", "Four averages", "for each subject the epochs are averaged in the 2x2 of "
        "TARGET/non-target x Easy/High, giving four centro-parietal ERPs per subject (each averaged "
        "over ~30 target or ~130 non-target trials per condition per recording, pooled across the two "
        "sessions).")
    sub("6.2", "Group + SEM", "the group waveform is the mean across the 12 subjects with a shaded +/-1 "
        "BETWEEN-SUBJECT SEM.")

    stephead(7, "Statistics")
    sub("7.1", "Windowed Wilcoxon", "each subject's mean amplitude is taken in a P3b window (300-500 "
        "ms) and a late window (500-800 ms), and High-minus-Easy is tested with a Wilcoxon signed-rank "
        "across the 12 subjects, SEPARATELY for target and non-target trials.")

    d.add_heading("66.1  The waveforms", level=2)
    img("_erp_target_nback.png")
    cap("Figure 66.1: centro-parietal ERP, Easy vs High, for TARGET (match, left) and NON-target "
        "(right) n-back trials; shaded 300-500 ms = P3b window; ribbons = +/-1 between-subject SEM. "
        "Left: the target P3b PEAK is clearly taller for Easy than High. Right: non-targets are more "
        "positive for High throughout.")

    d.add_heading("66.2  Windowed amplitude, Easy vs High (uV; Wilcoxon across 12 subjects)", level=2)
    table(["Trial type", "Window", "Easy", "High", "High-Easy", "Wilcoxon p", "direction"],
          [list(r) for r in STATS])
    cap("Table 66.2: the DISSOCIATION. On TARGET trials the P3b is SIGNIFICANTLY SMALLER under High "
        "load (-0.96 uV, p=0.016, 10/12 subjects reduced) - the classic P300 load effect. On NON-target "
        "trials High is significantly MORE positive in both windows (+1.07/+1.10 uV, p<0.001, 12/12) - "
        "the sustained positivity.")

    d.add_heading("66.3  Interpretation", level=2)
    normal(
        "Separating targets from non-targets reveals a clean DOUBLE DISSOCIATION that an all-stimulus "
        "average necessarily hides. On TARGET (match) trials the centro-parietal P3b is SIGNIFICANTLY "
        "REDUCED under high load (Easy +3.60 -> High +2.64 uV, -0.96 uV, p=0.016, 10 of 12 subjects) - "
        "this is exactly the textbook target-P3b workload effect: as the 2-back match consumes more "
        "working-memory resources for stimulus evaluation, the evoked P3b shrinks (Polich 2007; Kok "
        "2001; Watter et al. 2001). On NON-target trials the opposite holds - High is MORE positive "
        "than Easy across the whole window (+1.07 to +1.10 uV, p<0.001, all 12 subjects) - because in "
        "2-back even a non-match must be held and compared against the buffer, whereas a 0-back "
        "non-target is trivial, so non-targets are more deeply processed under load. Because "
        "non-targets outnumber targets roughly four to one, an ERP that averages ALL stimuli is "
        "dominated by the non-target sustained positivity and shows a NET High-greater-than-Easy shift "
        "with no P3b reduction - which is why the target-P3b workload effect is invisible until targets "
        "are isolated (the user's hypothesis, confirmed). The scientific consequence is important: the "
        "cognitive-load signal is NOT purely tonic. It has BOTH a genuine PHASIC, stimulus-evoked "
        "marker - the target-P3b reduction, a discrete evoked-component change locked to the match - "
        "AND a tonic/sustained component (the non-target and late positivity). These coexist and were "
        "confounded in the grand average. This refines the study's picture: single-trial band-power "
        "DECODING is carried by the tonic level (which is why aggregating trials and blocks helps), but "
        "the neurophysiology also contains a classic phasic P3b workload effect that is specific to "
        "target trials and to the n-back task (where a 'target' is well defined; rotation and switch "
        "have no oddball target). A natural extension is to decode load from the SINGLE-TRIAL "
        "target-P3b amplitude, and to re-preprocess at 0.1 Hz to render the sustained component "
        "faithfully. (References: Polich 2007 Clin Neurophysiol; Kok 2001 Psychophysiology; Watter, "
        "Geffen & Geffen 2001 Psychophysiology - the n-back P3b and memory load.)")

    try:
        d.save(str(DOC)); print("Appended section 66.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
