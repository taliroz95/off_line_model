"""append_section46.py

Section 46: EEG feature refinement - canonical low-beta region (fronto-central) and the
canonical Pope (1995) engagement index (fixed central-parietal sites), plus the log audit.
The theta/alpha ratio is kept LINEAR (a brief log variant was reverted). Opens with the
mandatory numbered provenance paragraph. Refined decode numbers read from _gen42_results.json;
the pre-refinement section-42 numbers are stated for the before/after.
"""
import sys
import json
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import docx
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.loads((HERE / "_gen42_results.json").read_text(encoding="utf-8"))

# pre-refinement NEW block-level linear (section 42, after duplicate removal)
PRE = {
    "eeg":  {"within": 0.529, "loso": 0.551, "loto": 0.527, "xsession": 0.556},
    "both": {"within": 0.550, "loso": 0.579, "loto": 0.530, "xsession": 0.549},
}


def refined(fs, reg):
    r = R[f"NEW_{fs}"]
    return r["within_block_cv_linear"] if reg == "within" else r[f"{reg}_block"]["lin"]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("46.") for p in d.paragraphs):
        raise SystemExit("Section 46 already present.")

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

    d.add_heading("46. EEG feature refinement: canonical low-beta region, canonical Pope engagement "
                  "index, and the log audit", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files & preprocessing")
    sub("1.1", "Source", "the same 96 section-42 preprocessed recordings "
        "(batch_preprocessed_data_25062026): 62 clean EEG channels, EEG 0.5-40 Hz (MNE), ICA-cleaned, "
        "average-referenced; 12 subjects x 2 sessions x 4 tasks.")
    sub("1.2", "Labels", "Easy/High fixed per block (E,H,H,E,E,H,H,E).")

    stephead(2, "Windowing / spectral settings (unchanged)")
    sub("2.1", "Windows", "8 s window after each real-trial stimulus; EEG downsampled 1200 -> 300 Hz.")
    sub("2.2", "Band powers", "per channel, theta 4-8 / alpha 8-13 / beta 13-30 Hz via MNE Welch; the "
        "workload band powers use the 2 s-segment Welch config (section 4).")

    stephead(3, "What this section changes - EEG feature definitions (extract_eeg_25062026.py)")
    sub("3.1", "low-beta region -> FRONTO-CENTRAL", "workload_low_beta_power is now the mean low-beta "
        "(13-20 Hz) over FC1/FCz/FC2/C1/Cz/C2 instead of all channels (global). The region was chosen by "
        "data + literature in section 45.6: global was the weakest, non-significant option; fronto-central "
        "is the literature-standard SMA/engagement beta site, is midline (no lateral hand-motor sites), "
        "and a midline-vs-lateral check showed the effect is not motor-driven.")
    sub("3.2", "engagement index -> CANONICAL POPE SITES", "the Pope et al. (1995) engagement index "
        "beta/(alpha+theta) is now computed over the canonical FIXED central-parietal electrodes "
        "Cz/Pz/P3/P4/POz - the SAME sites for all three bands - instead of a global whole-head average. "
        "It is kept LINEAR (the denominator is a sum, so a log does not factor through). (An earlier "
        "region-mixed attempt - each band from a different region - was reverted as non-canonical.)")
    sub("3.3", "theta/alpha ratio -> kept LINEAR", "workload_theta_alpha_ratio is the LINEAR ratio of "
        "the LINEAR regional powers, frontal_theta / posterior_alpha (then baseline-subtracted). A ratio "
        "is not a power, and one never divides decibels, so it is NOT log-transformed. (A brief log "
        "variant was reverted; this returns the feature to its section-42 definition exactly.)")
    sub("3.4", "Log audit", "all band-POWER features ARE log: at baseline correction every '*_power' "
        "feature is expressed as 10*log10(trial/rest) dB. So 189 of 191 features are log power - the 186 "
        "per-channel powers plus the three workload powers (frontal theta, posterior alpha, fronto-central "
        "low-beta). The remaining 2 (theta/alpha ratio, engagement index) are LINEAR by design: they are "
        "dimensionless ratios/indices, computed from the linear powers (you average channels linearly, "
        "then either divide -> linear ratio/index, or apply 10*log10 vs rest -> dB power). No raw-linear "
        "power leaks in as a feature, and nothing that should be log was left linear.")
    sub("3.5", "Areas confirmed", "every EEG aggregate now uses its proper channels: theta -> "
        "frontal-midline Fz/FCz/Cz; alpha -> posterior Pz/P3/P4/POz/Oz/O1/O2; low-beta -> fronto-central "
        "FC1/FCz/FC2/C1/Cz/C2; engagement index -> canonical Pope central-parietal Cz/Pz/P3/P4/POz.")

    stephead(4, "Scope of the change (verified)")
    sub("4.1", "Only 2 of 191 features change vs section 42", "a one-recording check confirmed that, "
        "relative to the section-42 features, only workload_low_beta_power (now fronto-central) and "
        "workload_engagement_index (now Pope sites) change; the theta/alpha ratio returns to its exact "
        "section-42 value, and all 186 per-channel powers plus the frontal-theta and posterior-alpha "
        "workload powers are byte-identical. The validated per-channel decoding is preserved.")
    sub("4.2", "Re-extracted + re-decoded", "all 96 EEG feature CSVs were re-extracted (features_eeg_"
        "25062026) and the four regimes re-run for eeg / physio / both (physio is untouched).")

    stephead(5, "Baseline & decoding (unchanged)")
    sub("5.1", "Baseline", "each feature is referenced to that session's rest (powers in dB; ratio/index "
        "by subtraction).")
    sub("5.2", "Decoding", "the same leak-free pipeline as section 42 (block-level linear SVM, balanced "
        "accuracy, whole blocks held out); within / cross-subject LOSO / cross-task LOTO / cross-session.")

    # ---- 46.1 effect on decoding ----
    d.add_heading("46.1  Effect on decoding (refined vs section-42 features)", level=2)
    normal("Block-level linear balanced accuracy. 'Section 42' = the pre-refinement features; 'refined' = "
           "after this section's changes. Physiology is unchanged, so only EEG and both are shown.")
    rows = []
    for fs, fslabel in [("eeg", "EEG"), ("both", "both")]:
        for reg, rlabel in [("within", "within (block-CV)"), ("loso", "cross-subject LOSO"),
                            ("loto", "cross-task LOTO"), ("xsession", "cross-session")]:
            pre = PRE[fs][reg]; ref = refined(fs, reg)
            rows.append([fslabel, rlabel, f"{pre:.3f}", f"{ref:.3f}", f"{ref - pre:+.3f}"])
    table(["Feature set", "Regime", "Section 42", "Refined", "Δ"], rows)

    # ---- 46.2 interpretation ----
    d.add_heading("46.2  Interpretation", level=2)
    normal("The refinement is about correctness and interpretability, not accuracy: every change is at the "
           "noise level (|Δ| <= 0.003 across all regimes), because only 2 of 191 EEG features changed and "
           "the per-channel block - which carries most of the decodable signal (sections 38-40) - is "
           "untouched. So redefining low-beta as fronto-central and the engagement index over the "
           "canonical Pope central-parietal sites does NOT cost (or buy) decoding accuracy, but it makes "
           "the workload features mean what they are supposed to: each band is measured over its proper "
           "region (closing the section-45.6 open item, where the global low-beta was the weakest, "
           "non-significant choice), and the engagement index follows the standard Pope (1995) montage "
           "rather than a non-canonical global or region-mixed average.")
    normal("Log status (for the record): 189 of 191 features are log power (dB vs rest) - all per-channel "
           "powers and the three workload powers; the theta/alpha ratio and the engagement index are "
           "linear dimensionless quantities, which is correct (a ratio/index is not a raw power, and one "
           "does not divide decibels).")
    normal("Scope note: this updates the canonical EEG feature files (features_eeg_25062026) and the "
           "section-42 results JSON to the refined definitions. Sections 42-45 were computed on the "
           "pre-refinement EEG features and are left as their original record; this section supersedes "
           "the two changed workload-feature definitions and reports the (negligible) effect. Physiology "
           "(sections 42-43) and all per-channel EEG features are unaffected.")

    try:
        d.save(str(DOC))
        print("Appended section 46 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
