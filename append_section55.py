"""append_section55.py

Section 55: data-provenance audit - g.tec HDF5 -> BIDS conversion fidelity AND verification that the
current pipeline reads the BIDS triggers + channels correctly. Documents exactly what was inspected and
the all-clear result (signal r=1.0, triggers exact, channels correct; only a benign trailing zero-pad).
"""
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import docx
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("55.") for p in d.paragraphs):
        raise SystemExit("Section 55 already present.")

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
        for r in rows:
            c = t.add_row().cells
            for i, v in enumerate(r):
                c[i].text = str(v)
        return t

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)

    d.add_heading("55. Data-provenance audit: g.tec HDF5 -> BIDS conversion + current-pipeline reading",
                  level=1)
    bold("Which steps lead me to the results that are shown in this section:")
    stephead(1, "Scope")
    sub("1.1", "Source files", "the raw g.tec HDF5 recordings still available on disk: subjects 001-009 "
        "(006 = session a only) = 68 HDF5 files in Subjects/gtec. Each is compared to its converted BIDS "
        "run in Subjects/bids_edf (EDF + channels.tsv + events.tsv + eeg.json).")
    sub("1.2", "Why", "to rule out any error in reading the data or triggers, or in the HDF5->BIDS "
        "conversion, and to confirm the CURRENT pipeline reads the BIDS triggers and channels correctly.")
    stephead(2, "HDF5 structure decoded")
    sub("2.1", "Signal", "RawData/Samples = (n_samples, 69) float32 at 1200 Hz (64 EEG + ECG1/ECG2 + "
        "GSR1/GSR2 + Respiration); channel names + sample rate in the AcquisitionTaskDescription XML.")
    sub("2.2", "Triggers", "AsynchronData/Time (sample index), TypeID (hardware trigger line), Value "
        "(=1, raising edge); the line->name map is in AsynchronSignalTypes.")
    stephead(3, "Checks run (audit_bids_conversion.py, audit_bids_conversion2.py, audit_current_reading.py)")
    sub("3.1", "Structural", "sampling rate (HDF5 XML vs eeg.json vs EDF), channel count + names + order, "
        "and total sample count.")
    sub("3.2", "Signal fidelity", "Pearson correlation between each HDF5 channel column and the matching "
        "EDF channel (by name; by channel POSITION for the four sub-004 ses-b files whose XML channel "
        "names are blank).")
    sub("3.3", "Triggers", "HDF5 Time vs events.tsv 'sample' and TypeID vs 'value' (exact array "
        "equality); onset == sample / sfreq; value->trial_type 1:1 within each file; and the EDF "
        "annotation onsets recovered by MNE vs events.tsv samples.")
    sub("3.4", "Current reading", "channel typing via preprocessing_25062026.load_multimodal_raw, and "
        "the preprocessed-FIF stimulus annotations + the extractor's get_stimulus_samples/"
        "select_test_stimuli on a spread of recordings.")

    d.add_heading("55.1  Conversion fidelity (68 HDF5 vs BIDS) - results", level=2)
    table(["Aspect", "Result"],
          [["Sampling rate", "1200 Hz in HDF5 XML, eeg.json, and EDF for all 68 files (agree)"],
           ["Channels", "69 in the fixed g.tec order (64 EEG + 2 ECG + 2 GSR + 1 Resp); channels.tsv "
            "names == EDF channel names; types correct"],
           ["Signal fidelity", "Pearson r = 1.0000 for EVERY channel of EVERY file (full-length corr = "
            "1.000000; sub-004 ses-b verified by channel position, min r = 1.0000)"],
           ["Triggers - position", "HDF5 AsynchronData/Time == events.tsv 'sample' EXACTLY (0 mismatches, "
            "all 68 files)"],
           ["Triggers - type", "HDF5 TypeID == events.tsv 'value' EXACTLY (0 mismatches)"],
           ["Onsets", "events.tsv onset == sample/sfreq; EDF annotation onsets == events.tsv samples "
            "(maxdiff = 0)"],
           ["value -> trial_type", "1:1 within every one of the 100 events files (0 violations); "
            "vocabulary = {block, fixation, keypress, relaxation, stimulus}"],
           ["Sample count", "EDF has +16..+1184 trailing samples vs HDF5 = benign EDF record zero-padding "
            "(tail std ~1e-19, 0 triggers in the pad, MNE marks it BAD_ACQ_SKIP)"]])
    cap("Table 55.1: the HDF5 -> BIDS conversion is faithful. The only EDF/HDF5 difference is trailing "
        "zero-padding that completes the last EDF data record; it carries no signal and no triggers and "
        "is auto-excluded (BAD_ACQ_SKIP).")

    d.add_heading("55.2  Current pipeline reads triggers + channels correctly", level=2)
    table(["Check", "Result"],
          [["Channel typing (load_multimodal_raw)", "eeg=64, ecg=2, gsr=2, resp=1 for every file"],
           ["EDF annotations vs events.tsv", "the 5 event labels match exactly (counts + onsets); the "
            "single extra annotation is BAD_ACQ_SKIP (the trailing pad)"],
           ["Preprocessed-FIF stimulus annotations", "= n_blocks x trials_per_block for every probed "
            "recording; 'relaxation' correctly absent from the task FIF (baseline saved separately)"],
           ["Extractor stimulus selection", "get_stimulus_samples + select_test_stimuli yields EXACTLY "
            "n_blocks x trials_per_block test stimuli for every probed file (e.g. nback 320, rotation 96, "
            "color 120/128)"]])
    cap("Table 55.2: the trigger and channel reading chain (HDF5 -> events.tsv -> EDF annotations -> "
        "preprocessed-FIF annotations -> extractor windows) is correct end to end.")

    d.add_heading("55.3  Minor, non-impacting observations", level=2)
    normal("(1) eeg.json reports MiscChannelCount = 2 although there are three misc channels (GSR1, GSR2, "
           "Respiration); this is cosmetic - the pipeline reads channel types from channels.tsv, which is "
           "correct. (2) channels.tsv lists units as 'a.u.'; the numeric values are preserved exactly "
           "(r = 1.0), so this is only a label. (3) The four sub-004 ses-b HDF5 files have empty "
           "ChannelName XML tags (a different g.tec software build); the conversion correctly used the "
           "fixed hardware channel order, and the signal matches by position. (4) switch_007a is a long "
           "raw recording (~32.5 min) in the HDF5 itself; it converts faithfully and the analysis "
           "extracts task blocks via the markers, so the extra idle time is irrelevant.")
    normal("Conclusion: there is NO error in the HDF5 -> BIDS conversion and NO error in how the current "
           "scripts read the data, channels, or triggers. Signal is bit-faithful (r = 1.0), every "
           "trigger position and type is preserved exactly, channels are correct, and the only difference "
           "(trailing EDF zero-padding) is automatically excluded and carries no events. Note this "
           "verification covers subjects 001-009, the recordings for which the raw HDF5 are still on "
           "disk; subjects 010-013 have BIDS but no local HDF5 to compare against.")

    try:
        d.save(str(DOC))
        print("Appended section 55 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
