"""Update the section-80.4 'current pipeline scripts' list in analysis_summary.docx so all FOUR main
scripts show their 2026-07-10 standalone copies (not just preprocessing). NON-DESTRUCTIVE (in-place text
edits of the existing bullet paragraphs; catches PermissionError if the doc is open in Word)."""
from pathlib import Path
from docx import Document

DOC = Path(r"C:\Users\USER\PycharmProjects\off_line_model\analysis_summary.docx")

REPL = {
    "The current preprocessing script is preprocessing_10072026.py":
        "All four main pipeline scripts now have 2026-07-10 copies (superseding the 25062026 versions); "
        "each is STANDALONE (imports no other project script) and reads from the corrected-channel "
        "folders. In run order:",
    "extract_eeg_25062026.py (MNE psd_array_welch)":
        "extract_eeg_10072026.py (standalone; MNE psd_array_welch): reads batch_preprocessed_data_10072026 "
        "-> features_eeg_10072026 (191 EEG features; EEG is unaffected by the channel-selection fix).",
    "extract_physio_25062026.py (neurokit2)":
        "extract_physio_10072026.py (standalone; neurokit2): reads batch_preprocessed_data_10072026 -> "
        "features_physio_10072026 (22 physio features from GSR1 + the correct ECG lead), applying the 7 "
        "sub-004b/sub-012a rescale gains at the signal level and blanking the 4 sub-003b corrupt GSR columns.",
    "generalization_25062026.py (+ report)":
        "generalization_10072026.py (standalone; the leak-free block-CV engine is INLINED, no cross-script "
        "import): reads features_eeg_10072026 + features_physio_10072026 -> the 4 generalization regimes.",
}


def set_text(p, s):
    for r in p.runs:
        r.text = ""
    (p.runs[0].add_text if False else None)
    if p.runs:
        p.runs[0].text = s
    else:
        p.add_run(s)


def main():
    d = Document(str(DOC))
    hits = 0
    for p in d.paragraphs:
        for key, new in REPL.items():
            if p.text.strip().startswith(key):
                set_text(p, new)
                hits += 1
                break
    print(f"updated {hits} paragraphs")
    try:
        d.save(str(DOC))
        print("saved", DOC.name)
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
