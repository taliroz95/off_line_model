"""append_section54.py

Section 54: meticulous pipeline audit triggered by the worry that physio outperforms EEG and that
within-subject accuracy is near chance. Documents EXACTLY what was inspected (every script, line by
line) and what the control experiments found: no code/leakage bug (all permutation nulls ~0.50), the
near-chance and physio>EEG appearances are a within-session DRIFT-MASKING confound, and the honest
leak-free drift-corrected within-subject is ~0.61-0.63 with EEG ~ physio. Reads _audit_results.json.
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
A = json.load(open(HERE / "_audit_results.json"))
C = A["controls"]
DI = A["data_integrity"]


def row3(key):
    d = C[key]
    return [f"{d['eeg']:.3f}", f"{d['p8']:.3f}", f"{d['pblk']:.3f}"]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("54.") for p in d.paragraphs):
        raise SystemExit("Section 54 already present.")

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

    d.add_heading("54. Meticulous pipeline audit: why physio appears to beat EEG and why within-subject "
                  "looks near chance", level=1)
    bold("Which steps lead me to the results that are shown in this section:")
    stephead(1, "Trigger")
    sub("1.1", "The concern", "two results looked wrong: (a) physiology appeared to OUTPERFORM EEG "
        "(within-subject EEG 0.527 vs physio 8 s 0.558 vs physio block 0.594), which is implausible, and "
        "(b) accuracies looked near chance even WITHIN subject. The whole pipeline was therefore audited "
        "line by line and then probed with control experiments.")
    stephead(2, "Scripts inspected line by line")
    sub("2.1", "Preprocessing", "preprocessing_25062026.py - channel typing, montage, A1/A2 drop, the "
        "neurokit2 ECG/GSR channel-quality selection, EEG 0.5-40 Hz filter (physiology left raw), "
        "resting-baseline cropping, task-block extraction (paired block markers / sub-001 fixation "
        "override) with +/-2 s pad and interval merge, bad-channel detection + interpolation, average "
        "reference, ICA fit + cardiac/ocular/muscle IC removal, and the kept-EOG re-attachment.")
    sub("2.2", "EEG features", "extract_eeg_25062026.py - 300 Hz downsample, 8 s windows per stimulus "
        "(capped at boundaries), MNE Welch band powers, the 5 canonical workload features, and the dB "
        "baseline correction.")
    sub("2.3", "Physio features", "extract_physio_25062026.py and extract_physio_block_25062026.py - "
        "the whole-recording neurokit2 processing, the per-window vs per-block slicing, the block-span "
        "definition + broadcast, and the subtraction baseline.")
    sub("2.4", "Decoders / engine", "within_subject_blockcv.py (block-grouped StratifiedGroupKFold, the "
        "_prepare NaN/low-variance prune + StandardScaler), generalization_25062026.py, the section-50 "
        "masking, and the section-53 block decoders.")
    stephead(3, "Part A - data integrity checks (audit_controls.py)")
    sub("3.1", "What was checked", "for all 96 recordings: EEG-vs-physio agreement of the (block, y, "
        "condition) columns; count of all-NaN feature columns; that the block-broadcast physio is truly "
        "constant within a block; and the per-recording class balance.")
    stephead(4, "Part B - control experiments (audit_controls.py + audit_controls2.py)")
    sub("4.1", "Permutation null", "shuffle the block->label assignment WITHIN each recording (keeping "
        "the per-class block counts) and re-run the exact within-subject block-CV. A correct, leak-free "
        "pipeline must score ~0.50 here.")
    sub("4.2", "Block-position-only", "use a single feature = the block index (1-8). Measures how much a "
        "pure time/order signal alone can decode under this CV.")
    sub("4.3", "Drift detrend, two ways", "remove each feature's linear trend vs block position "
        "(section-37 style) either GLOBALLY (slope fit on the whole recording, i.e. including the "
        "test-fold blocks) or LEAK-FREE (slope fit on the TRAINING blocks only, applied to train and "
        "test). Each run with REAL and with PERMUTED labels.")

    d.add_heading("54.1  Part A - data integrity (all clean)", level=2)
    table(["Check", "Result"],
          [["EEG-vs-physio (block, y) mismatches over 96 recs", str(DI["alignment_mismatches_eeg_vs_physio"])],
           ["all-NaN EEG feature columns (of 191)", f"mean {DI['eeg_allnan_cols_mean_of_191']}, max {DI['eeg_allnan_cols_max']}"],
           ["all-NaN physio feature columns (of 22)", f"mean {DI['physio_allnan_cols_mean_of_22']}, max {DI['physio_allnan_cols_max']}"],
           ["block-broadcast constant within block", DI["block_broadcast_constant_within_block"]],
           ["class balance (example)", DI["classes_balanced_example"]]])
    cap("Table 54.1: No label/window/alignment bug. EEG and physio share identical block and label "
        "columns; no EEG feature is all-NaN; the block-level physio is correctly constant within block.")

    d.add_heading("54.2  Part B - control experiments (within-subject block-CV, linear, balanced acc)",
                  level=2)
    table(["Condition", "EEG", "physio 8 s", "physio block"],
          [["RAW (no detrend)"] + row3("raw"),
           ["RAW - permutation null"] + row3("raw_perm_null"),
           ["LEAK-FREE detrend (honest)"] + row3("leakfree_detrend"),
           ["LEAK-FREE - permutation null"] + row3("leakfree_detrend_perm_null"),
           ["GLOBAL detrend (transductive)"] + row3("global_detrend"),
           ["GLOBAL - permutation null"] + row3("global_detrend_perm_null")])
    cap(f"Table 54.2: Block-position-only (single time feature) = {C['position_only']:.3f} (<= chance). "
        "All permutation nulls ~0.50, in every condition.")

    png = HERE / "_audit_drift_controls.png"
    if png.exists():
        d.add_picture(str(png), width=Inches(6.9))
        cap("Figure 54.1: within-subject block-CV under raw / leak-free-detrend / global-detrend; black "
            "marks = permutation nulls (all ~0.50). Drift masks the load signal; once removed leak-free, "
            "EEG ~ physio.")

    d.add_heading("54.3  What I found", level=2)
    normal("(1) There is NO code, labelling, windowing or leakage bug. Across all 96 recordings the EEG "
           "and physio feature files carry identical block and label columns (0 mismatches), no EEG "
           "feature column is all-NaN, the block-level physio is correctly constant within each block, "
           "and the classes are balanced. Decisively, the permutation null - reshuffling which blocks are "
           "Easy/High within a recording and re-running the identical cross-validation - sits at ~0.50 in "
           "EVERY condition (raw 0.496/0.501/0.497; leak-free-detrend 0.501/0.505/0.504; global-detrend "
           "0.499/0.495/0.493). If any step leaked the label or the metric were biased, the null would "
           "exceed 0.50. It does not. A single block-position feature decodes at <= chance, so the signal "
           "is not a trivial time index.")
    normal("(2) The 'physiology beats EEG' appearance is a WITHIN-SESSION DRIFT artefact, not physiology "
           "genuinely out-decoding EEG. Slow autonomic and electrophysiological signals drift smoothly "
           "across the ~8 blocks of a session; this drift is large, label-irrelevant variance that "
           "swamps the smaller block-to-block load fluctuation and therefore MASKS the load signal. It "
           "masks EEG MORE than physio: removing the drift (leak-free) lifts EEG by +0.084 (0.527 -> "
           "0.611) but physio block by only +0.039 (0.594 -> 0.633). Once the drift is properly removed, "
           "EEG (0.611) and physio (8 s 0.634, block 0.633) are essentially TIED - the dramatic ordering "
           "in the raw numbers collapses. The raw physio>EEG gap was differential drift contamination.")
    normal("(3) 'Near chance even within subject' is the same drift contamination. The honest, leak-free "
           "drift-corrected within-subject decoding is ~0.61-0.63, not the ~0.53 that the uncorrected "
           "features give. The uncorrected within-subject numbers under-report the true load signal "
           "because the drift dominates the feature variance.")
    normal("(4) A genuine methodological catch about the detrend itself. The GLOBAL (whole-recording) "
           "section-37 detrend - the version used in section 37 and in the section-51 transfer matrices - "
           "is transductively OPTIMISTIC: it fits each feature's drift slope using ALL of the recording's "
           "blocks, including the held-out test blocks' own feature values. This is not a LABEL leak (its "
           "permutation null is still ~0.50), but it inflates the accuracy (EEG 0.755, physio block "
           "0.810) relative to the strictly leak-free per-fold detrend (EEG 0.611, physio block 0.633), "
           "which fits the slope on the TRAINING blocks only. The leak-free per-fold detrend is the "
           "correct protocol for reporting; the global detrend should be read as an upper bound.")
    normal("Bottom line: the pipeline is sound (permutation-clean, alignment-clean). The two worrying "
           "appearances are both explained by within-session drift - it masks the load signal (hence "
           "near-chance) and it masks EEG more than physio (hence the spurious physio>EEG ordering). "
           "After a leak-free per-fold drift correction the honest within-subject result is ~0.61-0.63 "
           "with EEG and physiology comparable. Recommendation: adopt the LEAK-FREE per-fold detrend as "
           "the standard within-subject (and pooled cross-subject) preprocessing, report it as the "
           "headline within-subject number, and treat the global-detrend and the raw numbers as the "
           "optimistic and pessimistic bounds respectively.")

    try:
        d.save(str(DOC))
        print("Appended section 54 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
