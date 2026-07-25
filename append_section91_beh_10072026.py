# -*- coding: utf-8 -*-
"""append_section91_beh_10072026.py  -  append a NEW Section 91 (behavioural success rates + EEG-vs-
behaviour correlation) to analysis_summary.docx. Standalone provenance paragraph, the four per-task
balanced-success tables, and the correlation table + scatter figure. APPEND-ONLY; idempotent-remove
targets ONLY its own Section 91 (never touches earlier sections). PermissionError-safe."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml.ns import qn

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
CSV = HERE / "_beh_success_rates.csv"
FIG = HERE / "_beh_eeg_corr.png"
TASKS = [("colors", "Colour"), ("nback", "N-back"), ("rotation", "Rotation"), ("switch", "Switch")]


def remove_existing_section(doc, marker):
    body = doc.element.body
    start = None
    for i, el in enumerate(list(body)):
        if el.tag == qn("w:p"):
            txt = "".join(t.text or "" for t in el.findall(".//" + qn("w:t")))
            if txt.strip().startswith(marker):
                start = i; break
    if start is None:
        return 0
    removed = 0
    for el in list(body)[start:]:
        if el.tag == qn("w:sectPr"):
            continue
        body.remove(el); removed += 1
    return removed


def add_table(doc, header, rows):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for j, h in enumerate(header):
        r = t.rows[0].cells[j].paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(8.5)
    for row in rows:
        cells = t.add_row().cells
        for j, v in enumerate(row):
            run = cells[j].paragraphs[0].add_run(str(v)); run.font.size = Pt(8.5)
            if j == 0:
                run.bold = True
    return t


def pct(v):
    return f"{v*100:.1f}" if v == v else "-"


def main():
    df = pd.read_csv(CSV)
    df["rec"] = df["subject"].map(lambda s: f"{int(s):02d}") + df["session"]
    df["gap"] = df["easy_bal"] - df["high_bal"]
    df["eeg"] = df["eeg_w8_within_acc"]

    doc = Document(str(DOC))
    n = remove_existing_section(doc, "91. Behaviour")
    if n:
        print(f"removed existing Section 91 ({n} elements) before re-appending")

    doc.add_heading("91. Behaviour: balanced success rates per condition, and their link to EEG decodability", level=1)

    p = doc.add_paragraph()
    p.add_run("Which steps lead me to the results that are shown in this section:").bold = True
    steps = [
        "For every recording the within-recording EEG-only decode accuracy was taken from the causal, "
        "no-calibration analysis at 8 s windows: a linear SVM is trained on the first half of the "
        "recording's blocks and tested on the second half, with each test window z-scored causally (running "
        "mean/SD over only the preceding windows); the score is balanced accuracy over the test windows.",
        "Each recording's behavioural log (one spreadsheet per recording; TEST phase only) was scanned for "
        "all four tasks. Every trial's load condition was read from the task's condition field and mapped to "
        "Easy/High: colour n_1 or n_2 (Easy) vs n_4 (High); n-back 0-back (Easy) vs 2-back (High); rotation "
        "30 degrees (Easy) vs 120 degrees (High); switch predictable (Easy) vs unpredictable (High). This "
        "mapping matches the Easy,High,High,Easy,Easy,High,High,Easy block order used for the neural labels.",
        "Success was scored as BALANCED accuracy = the mean recall over the trial's correct-answer classes "
        "(sensitivity and specificity averaged), computed separately for Easy and for High. This corrects "
        "the go/no-go n-back task, where targets are a minority so plain proportion-correct is inflated by "
        "withholding; the two-alternative tasks (colour, rotation, switch) are about 50/50, so their balanced "
        "value equals the plain value.",
        "Per recording the behavioural LOAD COST was computed as Easy minus High balanced success (positive "
        "= performance dropped under high load).",
        "Across recordings the EEG within-recording accuracy was correlated with the behavioural load cost, "
        "per task (n = 24 recordings) and pooled (n = 96), with both Pearson and Spearman coefficients.",
        "The results are reported below as the per-task balanced-success tables and the correlation table "
        "plus the scatter figure.",
    ]
    for i, s in enumerate(steps, 1):
        doc.add_paragraph(f"{i}. {s}", style="List Paragraph")

    # 91.1 balanced success tables
    doc.add_heading("91.1  Balanced behavioural success rate per condition, per recording", level=2)
    doc.add_paragraph(
        "Balanced success (%) for the Easy and High blocks of each task, alongside the within-recording "
        "EEG decode accuracy. Success is balanced accuracy (sensitivity + specificity)/2 over the correct "
        "answer classes. For n-back the plain proportion-correct overstated the High (2-back) condition "
        "because targets are a minority; the balanced value is the honest one (e.g. subjects 01a/01b fall to "
        "~52% balanced from ~74% plain - they largely failed to detect targets and simply withheld). "
        "Colour, rotation and switch are two-alternative tasks, so their balanced value equals plain. Both "
        "balanced and plain values, and the EEG accuracy, are in _beh_success_rates.csv.")
    for task, disp in TASKS:
        t = df[df["task"] == task].sort_values("rec")
        rows = [[r["rec"], f"{r['eeg']:.3f}" if r["eeg"] == r["eeg"] else "-",
                 pct(r["easy_bal"]), pct(r["high_bal"])] for _, r in t.iterrows()]
        em, hm, am = t["easy_bal"].mean(), t["high_bal"].mean(), t["eeg"].mean()
        rows.append(["MEAN", f"{am:.3f}", pct(em), pct(hm)])
        doc.add_paragraph().add_run(disp).bold = True
        add_table(doc, ["Recording", "EEG within acc", "Easy success %", "High success %"], rows)

    # 91.2 correlation
    doc.add_heading("91.2  EEG decodability vs behavioural load cost", level=2)
    doc.add_paragraph(
        "Across recordings, is a stronger behavioural load effect (a larger Easy minus High success gap) "
        "associated with more decodable load in the EEG? The table gives the per-task and pooled Pearson and "
        "Spearman correlations between the EEG within-recording accuracy and the behavioural load cost; the "
        "scatter figure shows each recording (one point) with the per-task and pooled regression lines.")
    crows = []
    for task, disp in TASKS + [("__pool__", "Pooled (all 96)")]:
        d = (df if task == "__pool__" else df[df["task"] == task]).dropna(subset=["eeg", "gap"])
        pr, pp = pearsonr(d["eeg"], d["gap"]); sr, sp = spearmanr(d["eeg"], d["gap"])
        crows.append([disp, len(d), f"{pr:+.3f}", f"{pp:.3f}", f"{sr:+.3f}", f"{sp:.3f}"])
    add_table(doc, ["Task", "n", "Pearson r", "p", "Spearman rho", "p"], crows)
    if FIG.exists():
        doc.add_picture(str(FIG), width=Inches(6.5))
    doc.add_paragraph(
        "Reading: only the switch task shows a real positive relationship (r about 0.43, p about 0.035, "
        "Spearman agreeing) - recordings where High was behaviourally harder than Easy tend to decode load "
        "better. Colour and rotation are essentially null; n-back shows a weak negative Pearson but a "
        "Spearman near zero (driven by a few recordings), so no reliable trend. The pooled correlation is "
        "only weakly positive (Spearman p about 0.03, Pearson non-significant) and is partly an artefact of "
        "pooling tasks with different baselines.").italic = True
    doc.add_paragraph(
        "Caveats: with four tasks tested twice, the switch result would not survive multiple-comparison "
        "correction (Bonferroni alpha about 0.0125) - it is suggestive, not established; n = 24 per task is "
        "modestly powered (reliable only for r >= ~0.5); the behavioural gap has a restricted range "
        "(ceiling on Easy, especially n-back and switch), which attenuates correlations; and the "
        "within-recording EEG accuracy is itself noisy (a single first-half/second-half split). A "
        "properly-powered test would pool all 96 recordings in a linear mixed model with task as a random "
        "effect.").italic = True

    try:
        doc.save(str(DOC))
        print("appended Section 91 to", DOC.name)
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
