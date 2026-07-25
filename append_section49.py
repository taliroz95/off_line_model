"""append_section49.py

Section 49: outlier-subject detection, the outlier-removed drift figures, the feature-dropping
mechanism we have, and a recommendation. Opens with the numbered provenance paragraph; embeds
the 27 cleaned figures from drift_blocks_clean_plot.py grouped by modality.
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
    ("49.2a  Workload EEG aggregates", ["workload_frontal_theta_power", "workload_posterior_alpha_power",
        "workload_low_beta_power", "workload_theta_alpha_ratio", "workload_engagement_index"]),
    ("49.2b  ECG / heart-rate variability", ["ecg_mean_RR", "ecg_std_RR", "ecg_mean_HR", "ecg_std_HR",
        "ecg_HRV_RMSSD", "ecg_HRV_pNN50"]),
    ("49.2c  Respiration", ["resp_rate_per_min", "resp_respiration_amplitude", "resp_rate_std"]),
    ("49.2d  GSR / electrodermal", ["gsr_mean_SCL", "gsr_std_SCL", "gsr_slope_SCL", "gsr_SCR_count",
        "gsr_mean_SCR_amplitude", "gsr_mean_SCR_latency", "gsr_SCR_area", "gsr_SCR_area_AUC"]),
    ("49.2e  Ocular / EOG", ["eog_blink_count", "eog_blink_rate", "eog_blink_mean_amplitude",
        "eog_heog_std", "eog_heog_range"]),
]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("49.") for p in d.paragraphs):
        raise SystemExit("Section 49 already present.")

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
        for row in rows:
            c = t.add_row().cells
            for i, v in enumerate(row):
                c[i].text = str(v)
        return t

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)

    d.add_heading("49. Outlier subjects: detection, removal, and feature-quality handling", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files & features (same as sections 47-48)")
    sub("1.1", "Source", "ses-a, 12 subjects; the 5 workload EEG aggregates + 22 physio features, "
        "baseline-corrected; single-channel EEG powers excluded.")

    stephead(2, "Outlier detection")
    sub("2.1", "Per-subject summary", "for each feature, each subject's pooled (across the four tasks) "
        "ses-a values are summarised by their median (level) and standard deviation (spread).")
    sub("2.2", "Robust test", "across the 12 subjects, a MODIFIED z-score (0.6745*(x-median)/MAD; "
        "Iglewicz-Hoaglin) is computed on the level and on the spread; a subject is flagged for that "
        "feature if |z| > 3.5 on either - the standard robust-outlier criterion, insensitive to the "
        "outliers themselves.")

    stephead(3, "Removal & re-plot")
    sub("3.1", "Per-feature removal", "in each feature's figure, the subjects flagged for THAT feature "
        "are dropped, so the remaining subjects' drift shapes are not squashed by an extreme subject.")
    sub("3.2", "Plots", "otherwise identical to section 48 (one figure per feature, 4 task subplots, "
        "per-block means by subject, Easy/High shading; legend fixed). Scripts: drift_blocks_clean_plot.py "
        "-> _drift_blocks_clean_<feature>.png; detection logic also in that script.")

    # ---- 49.1 who & why ----
    d.add_heading("49.1  Which subjects are outliers, and why", level=2)
    bold("Severe - corrupted channels (recommend dropping; see 49.4).")
    table(["Subject", "Modality", "Flagged", "Worst evidence", "Likely cause"],
          [["sub-001", "GSR", "7 of 8 feats", "gsr_std_SCL spread z=+34000; conductance SD ~1e-7 S, "
            "~1000x the normal ~1e-10", "corrupted / noisy GSR electrode (poor contact, motion or "
            "partial disconnection)"],
           ["sub-007", "GSR", "8 of 8 feats", "similar (~1000x normal across all SCL/SCR features)",
            "corrupted / noisy GSR electrode"],
           ["sub-007", "ECG", "4 of 6 feats", "ecg_std_HR SD 9.2 bpm; ecg_HRV_RMSSD SD 87 ms "
            "(spread z +9 to +11)", "noisy ECG channel -> R-peak detection errors (missed / extra / "
            "ectopic beats inflate RR, HR and HRV variability)"]])
    normal("Why these are 'corrupted' and not just variable: the GSR features for sub-001/007 are roughly "
           "a THOUSAND times their physiological range (skin conductance and its changes are micro-"
           "Siemens or smaller; these swing by ~1e-7 S), and the ECG features for sub-007 imply a heart "
           "rate that jumps by ~9 bpm trial-to-trial, which the body does not do - it is the R-peak "
           "detector tracking noise. These are signal-quality/hardware faults (the same failure mode as "
           "the previously documented sub-004 ses-b GSR corruption), not physiology. Note the neurokit2 "
           "channel selector already kept the better of the two ECG/GSR channels per recording, so for "
           "these subjects BOTH channels were poor.")
    bold("Mild - elevated variability, NOT corruption (keep).")
    normal("sub-003 and sub-008 GSR (flagged in a few features but with z ~5-30, orders of magnitude "
           "below sub-001/007), sub-002 and sub-008 ECG (low HRV_RMSSD, level z ~-6 - plausibly genuine "
           "low HRV), sub-013 respiration (resp_rate_std z=-14, likely a weak/flat respiration trace - "
           "respiration is the weakest modality throughout), and several EEG-workload spread outliers "
           "(sub-003/005/008/009/011/012 in the ratio/engagement/aggregate features, z 3.5-18) are all "
           "within physiological range and reflect real between-subject variability; they are removed "
           "from the individual panels for readability but should NOT be dropped from the analysis.")

    # ---- 49.2 figures ----
    d.add_heading("49.2  Outlier-removed drift figures (companion to section 48)", level=2)
    normal("Same as the section-48 figures (one per feature, 4 tasks, per-block means by subject, "
           "Easy/High shading) but with each feature's flagged subjects removed and the legend fixed. "
           "With the extreme subjects gone the remaining subjects' offsets and drift shapes become "
           "readable (e.g. the GSR conductance features no longer collapse to 0).")
    for title, feats in GROUPS:
        d.add_heading(title, level=3)
        for feat in feats:
            png = HERE / f"_drift_blocks_clean_{feat}.png"
            if png.exists():
                d.add_picture(str(png), width=Inches(6.0))
                cap(f"Figure 49: {feat} (outliers removed) - per-block means by subject (ses-a), per task.")

    # ---- 49.3 method ----
    d.add_heading("49.3  Do we have a method to drop bad features? Yes - and its limits", level=2)
    normal("There are two existing mechanisms, both operating on whole feature COLUMNS, leak-free:")
    sub("a", "Automatic per-fold pruning (within_subject_blockcv._prepare)", "before every SVM fit, on "
        "the TRAINING data of that fold only, two filters drop columns: (1) any feature that is NaN on "
        "any training row, and (2) any feature whose standard deviation on the training rows is below "
        "0.01 (near-constant / low-variance). The held-out data is then restricted to the surviving "
        "columns. This runs in within-subject, LOSO, LOTO and cross-session.")
    sub("b", "Explicit feature selection (section 38)", "optionally, none / workload-5 / mRMR-20 / LASSO "
        "feature selection, nested and leak-free; tested in section 38 and found ~neutral for accuracy.")
    bold("The limitation that matters here.")
    normal("Both methods drop a feature for EVERYONE (a whole column), not for a single subject, and they "
           "are triggered by NaN or by low variance. The corrupted features above are the opposite: they "
           "are large, HIGH-variance, FINITE numbers. So the automatic filters do NOT catch them - those "
           "features are currently kept and, because a ~1000x value inflates the per-fold StandardScaler's "
           "standard deviation, they can compress every other subject's values toward zero for that "
           "feature in any fold that includes the corrupted subject in training. There is currently no "
           "per-subject x feature masking.")

    # ---- 49.4 recommendation ----
    d.add_heading("49.4  Recommendation: should these features be dropped for these subjects?", level=2)
    normal("Yes for the severe cases, no for the mild ones:")
    sub("1", "Drop (mask) the corrupted channels", "set the affected subject x modality features to NaN "
        "so the existing NaN filter removes them cleanly: sub-001 GSR (all 8 GSR features), sub-007 GSR "
        "(all 8), and sub-007 ECG (the 6 ECG/HRV features). These carry no physiological information and, "
        "as large finite outliers, actively distort the scaler. This is the same handling already applied "
        "by exclusion to the sub-004 ses-b GSR.")
    sub("2", "Keep the mild cases", "do NOT drop sub-003/008 GSR, sub-002/008 ECG, sub-013 respiration, "
        "or the EEG-workload variability subjects - they are within normal range and dropping them would "
        "discard real data.")
    sub("3", "Expected impact", "small for decoding: physiology is already near chance and EEG carries "
        "the signal (sections 33, 42), so masking three corrupted physio channels mainly cleans up the "
        "physio-only and 'both' folds and the physiological visualizations - it will not move the EEG "
        "result. But it is the correct, defensible handling.")
    sub("4", "How to implement (on request)", "a small per-subject-x-modality exclusion list applied at "
        "the end of feature extraction (or as a post-process that NaNs those columns for those labels); "
        "the leak-free per-fold NaN filter then removes them automatically. Not done yet - say the word "
        "and I will add it and re-run the affected decode.")

    try:
        d.save(str(DOC))
        print("Appended section 49 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
