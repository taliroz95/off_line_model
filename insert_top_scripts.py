"""Insert a 'Current pipeline scripts' list at the TOP of analysis_summary.docx (right after the title,
before 'Navigation & Index'), so the four most up-to-date main pipeline scripts are stated up front and
can be maintained there. NON-DESTRUCTIVE (inserts paragraphs; catches PermissionError if open in Word).
Idempotent: does nothing if the block is already present."""
from pathlib import Path
from docx import Document

DOC = Path(r"C:\Users\USER\PycharmProjects\off_line_model\analysis_summary.docx")
HEADING = "Current pipeline scripts (most up-to-date - maintain this list):"
BULLETS = [
    "preprocessing_10072026.py  ->  batch_preprocessed_data_10072026   "
    "(raw EDF -> preprocessed FIFs; corrected GSR1 + cleaner-ECG channel selection)",
    "extract_eeg_10072026.py  ->  features_eeg_10072026   (191 EEG features, MNE)",
    "extract_physio_10072026.py  ->  features_physio_10072026   "
    "(22 physio features, neurokit2; from GSR1 + the correct ECG lead; rescale + corrupt-mask applied)",
    "generalization_10072026.py   (reads features_eeg_10072026 + features_physio_10072026; "
    "model train/test across the 4 generalization regimes)",
]


def main():
    d = Document(str(DOC))
    if any(p.text.strip().startswith("Current pipeline scripts") for p in d.paragraphs):
        print("block already present - nothing to do")
        return
    target = d.paragraphs[1]                       # 'Navigation & Index' (insert above it)
    h = target.insert_paragraph_before(HEADING)
    h.runs[0].bold = True
    for b in BULLETS:
        target.insert_paragraph_before(b, style="List Bullet")
    target.insert_paragraph_before("")             # spacer
    try:
        d.save(str(DOC))
        print("inserted top scripts block + saved")
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
