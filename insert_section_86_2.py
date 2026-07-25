# -*- coding: utf-8 -*-
"""Insert subsection 86.2 (same-session cross-subject pairwise transfer) into analysis_summary.docx,
placed after 86.1 and before section 87. Adds a per-task table (both-any / both-ses-a / both-ses-b) at
8 s (full set) plus a data-driven interpretation. NON-DESTRUCTIVE (in-place insert; PermissionError-safe)."""
import json
from pathlib import Path
import numpy as np
from docx import Document
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RES = HERE / "_winsweep_results_10072026"
DOC = HERE / "analysis_summary.docx"
TASKS = ["color", "nback", "rotation", "switch"]


def R(s, sub):
    p = RES / f"{s}_{sub}.json"
    return json.load(open(p)) if p.exists() else {}


def f3(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) and x == x else "-"


def main():
    d = Document(str(DOC))
    if any(p.text.strip().startswith("86.2") for p in d.paragraphs):
        print("86.2 already present - nothing to do"); return
    anchor = next((p for p in d.paragraphs if p.text.startswith("87. Guide to the Excel workbook")), None)
    if anchor is None:
        print("anchor (section 87) not found"); return

    def ins(text, style=None, bold=False, italic=False, size=None):
        p = anchor.insert_paragraph_before(text, style=style) if style else anchor.insert_paragraph_before(text)
        if p.runs and (bold or italic or size):
            r = p.runs[0]; r.bold = bold; r.italic = italic
            if size:
                r.font.size = Pt(size)
        return p

    ins("86.2  Same-session cross-subject pairwise transfer (both recordings from one session)",
        style="Heading 2")
    ins("This restricts the 96x96 cross-subject pairwise transfer to pairs whose TRAIN and TEST recordings "
        "are BOTH from session a, or BOTH from session b, and compares them to the all-sessions same-task "
        "mean. It asks whether cross-subject load decoding is easier within a single day/session than across "
        "the pooled set - a check on session/day heterogeneity. Chance is 0.50; full feature set; 8 s windows.")

    pw = R("w8", "full").get("pairwise", {})
    header = ["task", "both any session", "both ses-a", "both ses-b"]
    keys = ["per_task_bothsame", "per_task_both_ses_a", "per_task_both_ses_b"]
    rows = [[t] + [f3(pw.get(k, {}).get(t, np.nan)) for k in keys] for t in TASKS]
    means = ["MEAN"] + [f3(np.nanmean([pw.get(k, {}).get(t, np.nan) for t in TASKS])) for k in keys]
    tbl = d.add_table(rows=len(rows) + 2, cols=len(header)); tbl.style = "Light Grid Accent 1"
    for j, c in enumerate(header):
        r = tbl.cell(0, j).paragraphs[0].add_run(c); r.bold = True; r.font.size = Pt(8)
    for i, row in enumerate(rows + [means], 1):
        for j, c in enumerate(row):
            r = tbl.cell(i, j).paragraphs[0].add_run(str(c)); r.font.size = Pt(8)
            if j == 0 or i == len(rows) + 1:
                r.bold = True
    anchor._p.addprevious(tbl._tbl)                       # move the table to just before section 87

    ins("Table 86.2: same-task cross-subject pairwise balanced accuracy at 8 s (full set), restricted to "
        "pairs from the same session (chance 0.50).", italic=True, size=9)
    ins("Restricting to same-session pairs does NOT systematically make cross-subject transfer easier: the "
        "task means are close (0.545 for both-ses-a, 0.531 for both-ses-b, 0.538 for any session). The one "
        "clear exception is n-back, where within-session-a transfer (0.649) markedly exceeds within-session-b "
        "(0.567) - cross-subject n-back load decoding is stronger on the FIRST session. This echoes the "
        "within-session drift / reset finding elsewhere in this document (the load signal is cleaner and more "
        "engaged early, and dampens on the repeat session). For colour, rotation and switch the same-session "
        "restriction leaves accuracy at chance, so there is no general same-day advantage - only the "
        "task with the strongest load signal (n-back) shows a session effect.")

    try:
        d.save(str(DOC))
        print("inserted section 86.2")
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
