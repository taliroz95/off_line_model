"""append_section48.py

Section 48: per-feature, per-block drift figures (companion to section 47, organized by
feature instead of task, block-resolution instead of trial dots). Opens with the numbered
provenance paragraph; embeds all 27 figures from drift_blocks_plot.py, grouped by modality.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import docx
from docx.shared import Inches, Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"

GROUPS = [
    ("48.1  Workload EEG aggregates", ["workload_frontal_theta_power", "workload_posterior_alpha_power",
        "workload_low_beta_power", "workload_theta_alpha_ratio", "workload_engagement_index"], ""),
    ("48.2  ECG / heart-rate variability", ["ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR",
        "ecg_HRV_RMSSD", "ecg_HRV_pNN50"], ""),
    ("48.3  Respiration", ["resp_rate_per_min", "resp_respiration_amplitude", "resp_rate_std"], ""),
    ("48.4  GSR / electrodermal", ["gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL", "gsr_SCR_count",
        "gsr_mean_SCR_amplitude", "gsr_mean_SCR_latency", "gsr_SCR_area", "gsr_SCR_area_AUC"],
        "Note: the conductance-magnitude GSR features (mean/std/slope SCL, SCR amplitude/area/AUC) are in "
        "Siemens (~micro-Siemens or smaller), so their baseline-corrected values are numerically tiny and, "
        "with a few large excursions stretching the auto-scaled axis, can appear to sit near 0; "
        "gsr_SCR_count (a count) and gsr_mean_SCR_latency (seconds) are in normal-sized units. This is a "
        "display-scale effect; the decoder z-scores every feature."),
    ("48.5  Ocular / EOG", ["eog_blink_count", "eog_blink_rate", "eog_blink_mean_amplitude",
        "eog_heog_std", "eog_heog_range"], ""),
]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("48.") for p in d.paragraphs):
        raise SystemExit("Section 48 already present.")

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

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)

    d.add_heading("48. Per-feature drift at block resolution: each feature across the four tasks "
                  "(ses-a)", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files & preprocessing")
    sub("1.1", "Source", "the section-42 preprocessed recordings, ses-a only (12 subjects); standard "
        "pipeline (MNE EEG, neurokit2 physiology, kept-EOG channels).")
    sub("1.2", "Labels", "Easy/High fixed per block; order E,H,H,E,E,H,H,E (color of the first three "
        "subjects is 6 blocks E,H,H,E,E,H - which align with the first 6 shaded blocks here).")

    stephead(2, "Windowing & features (same 27 as section 47)")
    sub("2.1", "Features", "the 5 workload EEG aggregates + 22 physio features; the 186 single-channel "
        "EEG powers are excluded.")
    sub("2.2", "Baseline correction", "each value is referenced to that session's rest (powers in dB, "
        "ratios/index/physio by subtraction); 0 on the y-axis = the resting level.")

    stephead(3, "This section's processing - per-block, per-feature")
    sub("3.1", "Per-block means", "for each task and each subject, the baseline-corrected feature is "
        "averaged within each block (1-8) - one value per block per subject. The per-trial dots of "
        "section 47 are not shown here; this isolates the block-level drift shape.")
    sub("3.2", "Organization", "unlike section 47 (one figure per task, 27 feature panels), here there "
        "is ONE FIGURE PER FEATURE with 4 subplots (color / n-back / rotation / switch), so each "
        "feature's drift can be compared directly across the four tasks.")
    sub("3.3", "Drawing", "in each subplot, x = block, and each subject is a coloured line of its "
        "per-block means; Easy/High blocks are shaded. Script: drift_blocks_plot.py -> "
        "_drift_blocks_<feature>.png.")

    stephead(4, "What to look for")
    sub("4.1", "Reading the figures", "the vertical spread of the lines = inter-subject offset; the "
        "slope/curvature of each line = that subject's within-session drift; non-parallel lines = the "
        "drift shape differs across subjects; comparing the four subplots = whether a feature drifts "
        "similarly or differently across tasks.")

    for title, feats, note in GROUPS:
        d.add_heading(title, level=2)
        if note:
            normal(note)
        for feat in feats:
            png = HERE / f"_drift_blocks_{feat}.png"
            if png.exists():
                d.add_picture(str(png), width=Inches(6.0))
                cap(f"Figure 48: {feat} - per-block means by subject (ses-a), per task. "
                    f"Line = drift shape; shading = Easy/High blocks; y = baseline-corrected (0 = rest).")

    try:
        d.save(str(DOC))
        print("Appended section 48 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
