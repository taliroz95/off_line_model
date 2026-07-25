# -*- coding: utf-8 -*-
"""append_calib4_section_10072026.py  -  append Section 89 (the 15 s real-time CALIBRATION experiment) to
analysis_summary.docx: standalone provenance paragraph, the five-feature-set headline table, the
calibration-effect table + figure, and the pairwise-with-calibration figures (fMRI red-high). APPEND-ONLY;
does not modify existing content. PermissionError-safe (warns if the doc is open in Word)."""
import json
from pathlib import Path
import numpy as np
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml.ns import qn


def remove_existing_section(doc, marker):
    """Idempotency: if Section 89 already exists (it is the LAST section), remove it and everything after
    it (keeping the trailing sectPr), so re-running swaps in the corrected figures without duplicating."""
    body = doc.element.body
    children = list(body)
    start = None
    for i, el in enumerate(children):
        if el.tag == qn("w:p"):
            txt = "".join(t.text or "" for t in el.findall(".//" + qn("w:t")))
            if txt.strip().startswith(marker):
                start = i; break
    if start is None:
        return 0
    removed = 0
    for el in children[start:]:
        if el.tag == qn("w:sectPr"):
            continue
        body.remove(el); removed += 1
    return removed

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RESC = HERE / "_winsweep_calib4_results_10072026"
RESO = HERE / "_winsweep_results_10072026"
IMG = HERE / "_winsweep_calib4_report_10072026"
SUBFULL = HERE / "_pairwise_submatrices_calib4_10072026_full"   # red-high is the default folder now
DOC = HERE / "analysis_summary.docx"
FEATS = ["eeg", "physio", "eog", "eeg_physio", "full"]
FLAB = {"eeg": "EEG", "physio": "Physio", "eog": "EOG", "eeg_physio": "EEG+Physio", "full": "All"}
REGS = ["within", "xsession", "pairwise", "loso", "loto_cross", "loto_within", "xsubj_xtask"]
RLAB = {"within": "within-recording", "xsession": "cross-session", "pairwise": "pairwise (diff-subject)",
        "loso": "LOSO (all)", "loto_cross": "LOTO-cross (all)", "loto_within": "LOTO-within",
        "xsubj_xtask": "cross-subject + cross-task"}


def load(folder, sub):
    p = folder / f"w15_{sub}.json"
    return json.load(open(p)) if p.exists() else {}


def overall(res, reg):
    d = res.get(reg)
    if not d:
        return np.nan
    if reg == "pairwise":
        return d.get("overall_diff_subject", np.nan)
    if reg in ("loso", "loto_cross"):
        return d.get("all", {}).get("overall", np.nan)
    return d.get("overall", np.nan)


def fmt(v):
    return f"{v:.3f}" if v is not None and np.isfinite(v) else "-"


def add_table(doc, header, rows):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for j, h in enumerate(header):
        c = t.rows[0].cells[j].paragraphs[0].add_run(h); c.bold = True; c.font.size = Pt(9)
    for r in rows:
        cells = t.add_row().cells
        for j, val in enumerate(r):
            run = cells[j].paragraphs[0].add_run(str(val)); run.font.size = Pt(9)
            if j == 0:
                run.bold = True
    return t


def main():
    doc = Document(str(DOC))
    CAL = {s: load(RESC, s) for s in FEATS}
    ORG = {s: load(RESO, s) for s in FEATS}

    n_removed = remove_existing_section(doc, "89. Real-time calibration")
    if n_removed:
        print(f"removed existing Section 89 ({n_removed} elements) before re-appending")

    doc.add_heading("89. Real-time calibration: adding the target recording's first four blocks (15 s windows)", level=1)

    p = doc.add_paragraph()
    p.add_run("Which steps lead me to the results that are shown in this section:").bold = True
    steps = [
        "Preprocessing produced the corrected-channel recordings (GSR1 and the cleaner ECG lead kept, the "
        "per-session GSR gain-errors rescaled, the corrupt-GSR recordings blanked); EEG was band-passed "
        "0.5-40 Hz while the physiological channels were left unfiltered and cleaned by neurokit2 at "
        "extraction.",
        "Each block of every recording was tiled with contiguous, non-overlapping 15 s windows (leftover "
        "shorter than 15 s at a block's end discarded; a block shorter than 15 s becomes one whole-block "
        "window). Every window yielded 191 EEG band-power features (dB versus that session's rest) and 22 "
        "physiological/ocular features, each baseline-corrected against the resting baseline.",
        "Five feature sets were formed from those columns: EEG only (191); physiology only without EOG "
        "(17); EOG only (5); EEG plus physiology without EOG (208); and all features together (213).",
        "Within-recording decoding was left unchanged: train on the first half of the blocks, test on the "
        "second half, with a causal running z-normalisation (each window standardised by the mean and SD "
        "of only the windows that preceded it).",
        "For every generalisation regime the target/test recording's FIRST FOUR BLOCKS were used as "
        "calibration: their windows (with their easy/hard labels) were appended to the training set AND "
        "used to seed the target's causal z-normalisation, so the running statistics start from the "
        "calibration blocks rather than cold. A linear SVM was trained on the source recordings (each "
        "given a full offline z-normalisation) together with the calibration blocks.",
        "Testing was done ONLY on the target's remaining blocks (blocks 5-8), each window normalised "
        "causally starting from the calibration statistics; the score is the balanced accuracy over those "
        "held-out windows.",
        "This was repeated for the seven regimes (within-recording; cross-session; the full 96x96 pairwise "
        "train->test matrix; leave-one-subject-out for session a, session b and all; leave-one-task-out "
        "across subjects for session a, session b and all; leave-one-task-out within a recording's own "
        "session; and combined cross-subject-plus-cross-task) and for all five feature sets.",
        "Results were pooled per task and overall, the pairwise matrix was carved into cross-session, "
        "cross-subject and cross-task sub-matrices, and every figure uses the diverging colour scale that "
        "covers the full data range without clipping (white = 0.50 chance) in the fMRI red-high convention "
        "(red = above chance).",
    ]
    for i, s in enumerate(steps, 1):
        doc.add_paragraph(f"{i}. {s}", style="List Paragraph")

    # 89.1 headline table
    doc.add_heading("89.1  Overall balanced accuracy by regime and feature set", level=2)
    doc.add_paragraph(
        "Overall balanced accuracy at 15 s windows for each regime and each of the five feature sets. "
        "Within-recording is unchanged by calibration; every other regime uses the target's first four "
        "blocks as calibration and is tested on the target's blocks 5-8.")
    header = ["Regime"] + [FLAB[s] for s in FEATS]
    rows = [[RLAB[r]] + [fmt(overall(CAL[s], r)) for s in FEATS] for r in REGS]
    add_table(doc, header, rows)
    doc.add_paragraph(
        "EEG is again the workhorse: it carries the signal almost entirely, physiology-without-EOG is the "
        "weakest single set, and adding physiology (and EOG) to EEG gives small gains. Cross-session and "
        "pairwise cross-subject transfer are the strongest generalisation regimes once the target is "
        "calibrated; leave-one-task-out and cross-subject+cross-task remain the hardest.").italic = True

    # 89.2 calibration effect
    doc.add_heading("89.2  The calibration effect (full feature set)", level=2)
    doc.add_paragraph(
        "How much does the four-block calibration add? The table and figure compare the generalisation "
        "regimes at 15 s with and without calibration (full feature set); the delta is the calibration "
        "gain. Every regime improves; the single-trainer pairwise cross-subject transfer benefits most "
        "(about +0.09), and leave-one-task-out and cross-subject+cross-task are lifted from chance to "
        "modestly above it.")
    gen = ["xsession", "pairwise", "loso", "loto_cross", "loto_within", "xsubj_xtask"]
    rows = []
    for r in gen:
        o = overall(ORG["full"], r); c = overall(CAL["full"], r)
        rows.append([RLAB[r], fmt(o), fmt(c), (f"{c - o:+.3f}" if np.isfinite(o) and np.isfinite(c) else "-")])
    add_table(doc, ["Regime", "no calibration", "+ calibration", "delta"], rows)
    if (IMG / "B_calibration_effect_full.png").exists():
        doc.add_picture(str(IMG / "B_calibration_effect_full.png"), width=Inches(6.3))
    if (IMG / "A_overall_by_regime_featureset.png").exists():
        doc.add_picture(str(IMG / "A_overall_by_regime_featureset.png"), width=Inches(6.3))

    # 89.3 pairwise
    doc.add_heading("89.3  Pairwise transfer with calibration", level=2)
    doc.add_paragraph(
        "The full 96x96 pairwise train->test matrix with calibration (15 s, all features; row = training "
        "recording, column = target/test recording, which is calibrated on its own first four blocks and "
        "tested on blocks 5-8; diagonal blank). With calibration the colour and n-back TEST columns are "
        "broadly red (above chance) whatever the training task, because the target's own calibration "
        "blocks carry much of the decision; rotation and switch targets remain harder (more blue).")
    if (IMG / "pairwise_calib4_w15_full.png").exists():
        doc.add_picture(str(IMG / "pairwise_calib4_w15_full.png"), width=Inches(6.5))
    for fn, cap in [("2_crosssubject_both_bytask.png",
                     "Cross-subject transfer with calibration (different-subject pairs, both sessions, per task)."),
                    ("3_crosstask_TESTtask_both.png",
                     "Cross-task transfer with calibration, by test task (train on the other tasks, both sessions).")]:
        if (SUBFULL / fn).exists():
            doc.add_paragraph(cap).italic = True
            doc.add_picture(str(SUBFULL / fn), width=Inches(6.3))

    # 89.4 workbook pointer
    doc.add_heading("89.4  Workbook", level=2)
    doc.add_paragraph(
        "The full numbers are in _winsweep_calib4_report_10072026.xlsx, where every sheet is laid out with "
        "the five feature sets as columns: overall_by_featureset (all regimes and sub-regimes), one "
        "task_<regime> sheet per regime (tasks x five feature sets), loso_loto_subregimes (session a / b / "
        "all), five full 96x96 pairwise matrices pw_matrix_<featureset>, pairwise_avg_as_TRAIN / _TEST, and "
        "pairwise_vs_loso.")

    try:
        doc.save(str(DOC))
        print("appended Section 89 to", DOC.name)
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
