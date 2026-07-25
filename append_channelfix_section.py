"""append_channelfix_section.py  -  append section 80 (GSR/ECG channel-selection correction) to
analysis_summary.docx via python-docx. Stand-alone provenance paragraph (no cross-references), the
finding, a results table, the corrected-scripts list, and the chosen-vs-discarded plots. NON-DESTRUCTIVE
(appends; catches PermissionError if the doc is open in Word)."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"


def h1(d, t): d.add_paragraph(t, style="Heading 1")
def h2(d, t): d.add_paragraph(t, style="Heading 2")


def bold(d, t):
    p = d.add_paragraph(); r = p.add_run(t); r.bold = True; return p


def body(d, t): d.add_paragraph(t)


def cap(d, t):
    p = d.add_paragraph(); r = p.add_run(t); r.italic = True; r.font.size = Pt(9); return p


def img(d, path, width=6.6):
    if Path(path).exists():
        d.add_picture(str(path), width=Inches(width))


def main():
    d = Document(str(DOC))
    d.add_page_break()
    h1(d, "80. GSR/ECG channel-selection correction (preprocessing_10072026)")

    # ---- stand-alone provenance paragraph (restates everything; no cross-references) ----
    bold(d, "Which steps lead me to the results that are shown in this section:")
    bold(d, "Step 1 - Raw files")
    body(d, "1.1  Multimodal recordings in BIDS EDF form (Subjects/bids_edf/sub-0XX/ses-Y/eeg/"
            "*_task-*_eeg.edf), 12 subjects (001-013, no 006) x 2 sessions (a,b) x 4 tasks "
            "(color, nback, rotation, switch) = 96 recordings, sampled at 1200 Hz. Each carries 64 EEG "
            "channels (incl. A1/A2), two ECG channels (ECG1, ECG2), two GSR/EDA channels (GSR1, GSR2) "
            "and one Respiration channel. (Four extra raw recordings exist for sub-006 ses-a only; "
            "sub-006 is excluded from the 96-recording analysis set.)")
    bold(d, "Step 2 - Preprocessing (preprocessing_10072026.py -> batch_preprocessed_data_10072026)")
    body(d, "2.1  This is an exact copy of the previous preprocessing script (preprocessing_25062026.py) "
            "in which the ONLY change is the GSR/ECG good-channel SELECTION (Step 3-4 below). Everything "
            "else is unchanged: channel typing from the BIDS channels.tsv, A1/A2 dropped, EEG band-passed "
            "0.5-40 Hz (MNE FIR) while all physiology (ECG/GSR/Respiration) is left UNFILTERED so "
            "neurokit2 cleans it at feature extraction; ICA removes blink/eye components from EEG but the "
            "top VEOG/HEOG components are KEPT as EOG_vertical/EOG_horizontal channels; ECG R-peaks are "
            "detected with neurokit2 (Kubios-corrected). The channel-selection metrics are INLINED in the "
            "script, so it is standalone.")
    bold(d, "Step 3 - Channel-quality metrics computed per raw recording (this section)")
    body(d, "3.1  GSR: each of GSR1 and GSR2 is scored by its onset-trimmed 5-second-lag "
            "AUTOCORRELATION (drop the first 45 s of electrode-settling / orienting response, then use up "
            "to 3 minutes, decimated to ~20 Hz), GATED by a physiological amplitude band. Real skin "
            "conductance is 1-20 microsiemens (1e-6..2e-5 S) and slow/smooth. A channel below 5e-9 S is at "
            "the ADC floor (dead), and a non-smooth channel (autocorrelation < 0.20) is oscillatory; both "
            "score minus-infinity and are never kept.")
    body(d, "3.2  ECG: each of ECG1 and ECG2 is scored by its ISOELECTRIC-baseline R-peak SNR = median "
            "R-peak height divided by the median standard deviation of the mid-diastole segment (35-60% of "
            "each R-R interval) BETWEEN beats. This resting-baseline noise is not contaminated by T-wave / "
            "R-wave amplitude (unlike a whole-signal MAD), so it ranks the genuinely cleaner lead; it "
            "requires at least 5 beats and a plausible median heart rate (40-180 bpm).")
    bold(d, "Step 4 - Selection and integrity classification")
    body(d, "4.1  GSR: keep the higher-scoring channel; a recording is GSR-CORRUPT only if BOTH channels "
            "are unusable (dead or oscillatory). A channel that is smooth but out of the amplitude band is "
            "a recoverable multiplicative GAIN error ('rescale'): keep it and rescale by (that subject's "
            "own median in-band range) / (this range).")
    body(d, "4.2  ECG: keep ECG1 unless ECG2 is decisively (>10%) cleaner by isoelectric SNR, so a "
            "dead-even tie resolves to ECG1.")
    bold(d, "Step 5 - Diagnostic plots")
    body(d, "5.1  For every raw recording a chosen-vs-discarded figure shows GSR1 vs GSR2 over a 2-minute "
            "window and ECG1 vs ECG2 over a 2-second neurokit-cleaned window, with the y-axis IDENTICAL "
            "within each modality so the discarded channel's amplitude is directly comparable.")

    # ---- finding ----
    h2(d, "80.1  Why the change was needed")
    body(d, "The previous selector scored GSR by the number of phasic SCR peaks plus tanh(std), which "
            "REWARDS noise, and scored ECG by neurokit's quality index, which SATURATES because both leads "
            "detect the same beats. As a result the preprocessed FIFs kept the WRONG physio channel: GSR2 "
            "in 92 of 96 recordings (only 4 had GSR1) and ECG2 in 72 of 96. GSR2 is a dead/floating "
            "channel with a robust range around 1e-9 S (about 1000x smaller than the real GSR1 at ~1.5e-6 "
            "S) - i.e. the features_physio set and the window-sweep physio were built from a noise channel "
            "for most recordings.")

    h2(d, "80.2  Corrected channel decisions (96-recording analysis set)")
    rows = [("Outcome", "Count", "Recordings / notes"),
            ("GSR1 selected", "96/96", "real GSR chosen everywhere (e.g. switch_01a, previously GSR2)"),
            ("GSR corrupt (masked)", "4", "sub-003 ses-b x4 - 'no battery', oscillatory on both channels"),
            ("GSR rescale (salvaged)", "7", "sub-004b x4 down (~x1.1e-4, real SCRs at ~2e-2 S); "
                                            "sub-012a x3 up (x3.1/x17/x6.3, real low-amplitude GSR ~1e-8 S)"),
            ("ECG1 selected", "92/96", "cleaner lead by isoelectric SNR; ECG2 only for sub-002 ses-a"),
            ("ECG corrupt", "0", "every recording yields a plausible HR on at least one lead")]
    t = d.add_table(rows=len(rows), cols=3); t.style = "Light Grid Accent 1"
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            cell = t.cell(i, j).paragraphs[0]; run = cell.add_run(c)
            if i == 0:
                run.bold = True
            run.font.size = Pt(9)
    cap(d, "Table 80.1: channel-selection outcomes under the corrected metric-based detector. Audit in "
           "_channel_audit_v2.json; mask in _channel_corrupt_mask_v2.json; rescale gains in "
           "_channel_gsr_rescale_v2.json.")

    h2(d, "80.3  Examples (chosen vs discarded; identical y-axis within modality)")
    img(d, HERE / "_chosen_vs_discarded" / "switch_01a.png")
    cap(d, "Figure 80.1: switch_01a. GSR1 (chosen) is real skin conductance; GSR2 (discarded) is a flat "
           "line on the shared axis - it is ~1000x smaller oscillatory noise. ECG1 (chosen) has crisp QRS "
           "(isoelectric SNR 15.1) vs ECG2 (3.0). The previous selector had wrongly kept GSR2 here.")
    img(d, HERE / "_chosen_vs_discarded" / "colors_04b.png")
    cap(d, "Figure 80.2: colors_04b (sub-004 ses-b). GSR1 has a textbook SCR shape but at an impossible "
           "~2e-2 S amplitude - a gain error, salvaged by down-scaling ('rescale'), not discarded.")
    img(d, HERE / "_chosen_vs_discarded" / "colors_12a.png")
    cap(d, "Figure 80.3: colors_12a (sub-012 ses-a). GSR1 is REAL low-amplitude GSR (~1e-8 S; thousands "
           "of distinct sample levels, autocorrelation 0.95 - not ADC-floor noise), salvaged by "
           "up-scaling ('rescale').")

    h2(d, "80.4  Current pipeline scripts (updated)")
    body(d, "The current preprocessing script is preprocessing_10072026.py (this section), which "
            "SUPERSEDES preprocessing_25062026.py. The four main pipeline scripts are now:")
    for line in [
        "preprocessing_10072026.py -> batch_preprocessed_data_10072026 (corrected GSR/ECG selection; "
        "standalone; all other steps identical to preprocessing_25062026.py).",
        "extract_eeg_25062026.py (MNE psd_array_welch) -> 191 EEG features (unchanged; EEG unaffected).",
        "extract_physio_25062026.py (neurokit2) -> 22 physio features; to be RE-RUN on "
        "batch_preprocessed_data_10072026 so physio comes from GSR1 and the correct ECG lead, applying "
        "the 7 rescale gains and blanking the 4 corrupt recordings' GSR columns.",
        "generalization_25062026.py (+ report) -> model train/test across the 4 regimes."]:
        p = d.add_paragraph(line); p.style = d.styles["List Bullet"]

    try:
        d.save(str(DOC))
        print("Saved section 80 to", DOC)
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
