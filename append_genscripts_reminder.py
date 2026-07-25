"""append_genscripts_reminder.py

Appends a short 'current generalization scripts' reminder paragraph to the end
of analysis_summary.docx (after section 27). Run once.
"""
from pathlib import Path
import docx

DOC = Path(r"C:\Users\USER\PycharmProjects\off_line_model\analysis_summary.docx")
d = docx.Document(str(DOC))

MARK = "Reminder - current generalization scripts"
if any(MARK in p.text for p in d.paragraphs):
    raise SystemExit("Reminder already present - not appending again.")

d.add_paragraph(MARK + " (as of 2026-06-22).", style="Normal")
d.add_paragraph(
    "generalization_rest_decoding.py - the current load decoder: within-subject leak-free block-CV + "
    "cross-subject leave-one-subject-out (LOSO) + cross-task leave-one-task-out (LOTO), on the "
    "resting-baseline-corrected rest features. CAVEAT: it currently sets PHYSIO_DIR = features_physio_rest "
    "(the plain copy); to decode on the newest Kubios-ECG + windowed-baseline (section 27) data, set "
    "PHYSIO_DIR = features_physio_rest_ecgclean. EEG_DIR already points at features_eeg_rest.",
    style="List Bullet",
)
d.add_paragraph(
    "cross_session_drift_restref.py (section 26) and neural_behavioral_coupling.py (section 23) - already "
    "read the correct rest folders (features_eeg_rest + features_physio_rest_ecgclean).",
    style="List Bullet",
)
d.add_paragraph(
    "All canonical rest folders now hold the section-27 windowed-baseline features, so these scripts use "
    "the corrected features automatically; the pre-fix extraction is preserved as features_eeg_rest_prewindowfix "
    "and features_physio_rest_ecgclean_prewindowfix.",
    style="List Bullet",
)
d.add_paragraph(
    "SUPERSEDED for the rest pipeline: generalization_across_subjects_loso.py, generalization_across_tasks_loto.py, "
    "generalization_across_sessions.py, and block_level_generalization.py read the ORIGINAL features_eeg / "
    "features_physio (8 subjects, no baseline correction).",
    style="List Bullet",
)

d.save(str(DOC))
print("Appended generalization-scripts reminder to", DOC.name)
