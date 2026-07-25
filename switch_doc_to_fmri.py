# -*- coding: utf-8 -*-
"""Switch the pairwise figures embedded in analysis_summary.docx from the decoding (blue-high) colour
convention to the fMRI (red-high) convention: replace each embedded blue-high PNG blob with its
_redhigh counterpart (matched by the blue-high bytes), and flip the two colour sentences in the text.
NON-DESTRUCTIVE (in-place blob/text edits; PermissionError-safe)."""
from pathlib import Path
from docx import Document

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
SUB = HERE / "_pairwise_submatrices_10072026"
SUBR = HERE / "_pairwise_submatrices_10072026_redhigh"
BIG = HERE / "_winsweep_report_10072026"
DOC = HERE / "analysis_summary.docx"

# (current blue-high file, red-high replacement) pairs whose blobs are embedded in the doc
PAIRS = [
    (SUB / "1_crosssession_bytask.png",           SUBR / "1_crosssession_bytask.png"),
    (SUB / "2_crosssubject_both_bytask.png",       SUBR / "2_crosssubject_both_bytask.png"),
    (SUB / "3_crosstask_TRAINtask_both.png",       SUBR / "3_crosstask_TRAINtask_both.png"),
    (BIG / "pairwise_w8_full.png",                 BIG / "pairwise_w8_full_redhigh.png"),
    (BIG / "pairwise_w8_eeg.png",                  BIG / "pairwise_w8_eeg_redhigh.png"),
]

TEXT = [
    ("The figures embedded below use the decoding (blue-high) convention.",
     "The figures embedded below use the fMRI convention (RED = above chance, BLUE = below chance); the "
     "decoding (blue-high) set lives in the un-suffixed folders."),
    ("n-back panel is broadly blue", "n-back panel is broadly red"),
]


def main():
    d = Document(str(DOC))
    old_new = []
    for blue, red in PAIRS:
        if blue.exists() and red.exists():
            old_new.append((blue.read_bytes(), red.read_bytes()))
    replaced = 0
    for part in d.part.package.iter_parts():
        blob = getattr(part, "_blob", None)
        if blob is None:
            continue
        for old, new in old_new:
            if blob == old:
                part._blob = new; replaced += 1
    tedits = 0
    for p in d.paragraphs:
        for old, new in TEXT:
            if old in p.text and p.runs:
                # single-run paragraphs (as added by python-docx add_paragraph)
                joined = "".join(r.text for r in p.runs)
                if old in joined:
                    p.runs[0].text = joined.replace(old, new)
                    for r in p.runs[1:]:
                        r.text = ""
                    tedits += 1
    try:
        d.save(str(DOC))
        print(f"replaced {replaced} embedded image blobs -> fMRI red-high; {tedits} colour sentences flipped")
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
