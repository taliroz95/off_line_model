"""append_section67_3.py - subsection 67.3: the domain-adaptation ladder extended to the PER-TRIAL
(8 s) level and to the physio / EEG+physio feature sets. Reads _da_ladder_trial_results.json. Appends
after 67.2 (67 is the last section). NON-DESTRUCTIVE (guards if 67.3 present)."""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import prov

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.load(open(HERE / "_da_ladder_trial_results.json"))


def f(v):
    return f"{v:.3f}" if isinstance(v, (int, float)) else "-"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("67.3") for p in d.paragraphs):
        raise SystemExit("Section 67.3 already present.")
    d.add_heading("67.3  Per-trial and multimodal domain adaptation", level=2)
    d.add_paragraph(
        "The same four-rung ladder (no adaptation / per-recording z-norm / CORAL / Optimal Transport) "
        "is repeated here at the PER-TRIAL level - every 8-second window is its own sample, with no "
        "block averaging - and for three feature sets: EEG only (191 features), physio only (22 "
        "features: ECG, respiration, GSR, ocular), and EEG+physio combined (213). Everything else is "
        "identical to the block-level test above: the adaptation uses only the target's UNLABELED "
        "features (transductive, label-free), a linear SVM is trained on the adapted source, and the "
        "metric is balanced accuracy (chance 0.50) for the two cold-start regimes - cross-subject "
        "(train the other 11 subjects of a task, test the held-out subject) and cross-session (train "
        "one session, test the other of the same subject and task).", style="Normal")
    rows = []
    for fs in ("eeg", "both", "physio"):
        for reg, lab in (("loso", "cross-subject (LOSO)"), ("cross_session", "cross-session")):
            o = R[fs][reg]
            rows.append([fs, lab, f(o["none"]), f(o["znorm"]), f(o["coral"]), f(o["ot"])])
    prov.table(d, ["Feature set", "Regime", "none", "z-norm", "CORAL", "OT (Sinkhorn)"], rows)
    prov.cap(d, "Table 67.3: per-trial cold-start balanced accuracy. As at the block level, z-norm and "
             "OT lift the ~0.52-0.55 baseline, OT never beats z-norm, and CORAL stays near baseline. "
             "Per-trial gains are SMALLER than block level (single-trial noise); EEG+physio edges EEG "
             "only at cross-session (z-norm 0.607); physio alone is the weakest (~chance to 0.58).")
    d.add_paragraph(
        "The per-trial picture confirms the block-level one exactly. First-moment z-normalization is "
        "again the effective lever and Optimal Transport adds nothing over it (a tie or below), so the "
        "between-subject / between-session shift is a location/scale shift even at single-trial "
        "resolution. The gains are smaller than at the block level because averaging a block's trials "
        "removes noise that a single 8 s window still carries, which is the same reason block-level "
        "decoding is the cleaner estimate throughout this study. Adding physiology to EEG helps only "
        "marginally and only at cross-session (z-norm 0.607 vs 0.583 for EEG alone); physio alone is "
        "the weakest set, consistent with the autonomic signal being too slow to read from an 8 s "
        "window.", style="Normal")
    try:
        d.save(str(DOC)); print("Appended section 67.3.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
