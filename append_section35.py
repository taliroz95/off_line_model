"""append_section35.py

Section 35: inspection of a colleague's (Sveta's) MATLAB pipeline and why it yields
much higher accuracy with EEG than with physio features. Adds a feature-count
comparison plot + tables + explanation to analysis_summary.docx.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import docx
from docx.shared import Inches, Pt

DOC = Path(r"C:\Users\USER\PycharmProjects\off_line_model\analysis_summary.docx")
PNG = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_sveta_featurecount.png")


def make_plot():
    cats = ["EEG\n(49 feat x 62 ch)", "Physio\n(ECG 12 + GSR 13 + RESP 13)"]
    vals = [3038, 38]
    fig, ax = plt.subplots(figsize=(6.2, 4))
    bars = ax.bar(cats, vals, color=["#1F3B73", "#C0392B"], edgecolor="black", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("number of features fed to the model (log scale)")
    ax.set_title("Feature-count asymmetry in the colleague's pipeline\nEEG has ~80x more features than physio",
                 fontsize=10)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.1, str(v), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(str(PNG), dpi=150); plt.close(fig)


def main():
    make_plot()
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("35.") for p in d.paragraphs):
        raise SystemExit("Section 35 already present.")

    def lead(t):
        p = d.add_paragraph(); r = p.add_run(t); r.bold = True

    def bullet(t):
        d.add_paragraph(t, style="List Bullet")

    def table(headers, rows):
        t = d.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
        for i, h in enumerate(headers):
            t.rows[0].cells[i].text = h
        for row in rows:
            c = t.add_row().cells
            for i, v in enumerate(row):
                c[i].text = str(v)
        return t

    d.add_heading("35. Why a colleague's pipeline gets much higher accuracy from EEG than physio", level=1)
    d.add_paragraph(
        "A colleague (Sveta) analyses the same CogLoad data with a MATLAB pipeline (colors_train_a.m + "
        "support_fun/) and reports that EEG features decode Easy-vs-High load far better than physiological "
        "features. We inspected her code to explain the gap. Short answer: the direction is the SAME as our own "
        "result (EEG carries the load signal, physio is weak - section 33), and the LARGE size of her EEG "
        "advantage is driven mainly by a big feature-count and channel-count asymmetry, not by a methodological "
        "error - her cross-validation is leak-free.",
        style="Normal",
    )

    lead("What her pipeline does (per subject, per task).")
    bullet("Outer evaluation = block-pair hold-out: each iteration holds out ONE Easy block + ONE Hard block "
           "as test and trains on the remaining blocks (extract_by_blockpair); numIter = min(#Easy, #Hard) "
           "blocks. This is BLOCK-GROUPED and therefore leak-free, like our own block-CV.")
    bullet("Normalization: z-score fit on the outer-train only (zscore_train / zscore_apply) - no leakage.")
    bullet("Model selection: nested 5-fold inner CV (nested_select_models) over linear-SVM C, with LASSO "
           "feature selection done INSIDE the inner CV (feature_select: LASSO capped at ~40-60 features after "
           "a |t|+|corr| prescreen to ~400-500). Final linear SVM, scored by balanced accuracy.")
    bullet("EEG-specific preprocessing: bandpass, bad-channel interpolation, and automatic ICA artifact "
           "removal (filter_ICA_auto) are fit on the WHOLE recording (test blocks included) - standard, but a "
           "mild optimistic bias that applies to EEG only.")

    lead("The decisive asymmetry: how many features each modality contributes.")
    d.add_paragraph(
        "Her EEG extractor (get_eeg_features_full) computes 49 features PER CHANNEL (amplitude moments, "
        "peak-to-peak, zero-crossings, delta/theta/alpha/beta/gamma band powers, total power, theta/alpha and "
        "beta/(theta+alpha) ratios, approximate & sample entropy, fractal dimension, and 7 Hilbert features) "
        "across 62 EEG channels. The physio extractors produce far fewer: ECG 12, GSR 13, RESP 13 from one "
        "channel each.",
        style="Normal",
    )
    table(["Modality", "Features per channel", "Channels", "Total features"],
          [["EEG", "49", "62", "3038"],
           ["ECG", "12", "1", "12"],
           ["GSR", "13", "1", "13"],
           ["Respiration", "13", "1", "13"],
           ["Physio (ECG+GSR+RESP)", "-", "3", "38"]])
    d.add_picture(str(PNG), width=Inches(4.6))
    p = d.add_paragraph("Figure 35: EEG provides ~3038 features vs ~38 for physio - an ~80x asymmetry that, "
                        "combined with LASSO selection, strongly favours EEG.")
    p.runs[0].font.size = Pt(9)

    lead("Why EEG beats physio so decisively here (four reasons).")
    bullet("1. Genuine signal. Cortical EEG (frontal theta up, posterior alpha down) tracks cognitive load "
           "directly and reproducibly; ECG/GSR/respiration are slower, indirect autonomic-arousal proxies that "
           "are not load-specific. This is the literature consensus and matches our sections 13/15/33.")
    bullet("2. Feature dimensionality (~80x). EEG presents ~3038 candidate features to a LASSO selector that "
           "keeps the best ~40-60; physio offers only ~38 total, most of them weak. With so many cortical "
           "candidates the selector reliably finds discriminative ones for EEG and has almost nothing to work "
           "with for physio.")
    bullet("3. Spatial sampling (62 vs 3 channels). EEG samples many cortical sites - each adding informative "
           "features - whereas physio is three single-sensor channels.")
    bullet("4. Window length handicaps physio. Her physio windows are short (ECG ~4 s, GSR/RESP ~8 s), too "
           "short for stable HRV / respiration-rate / EDA dynamics, while EEG band power is reliable in a few "
           "seconds. Our own audit (section 31) and section 15 reached the same conclusion: 8 s is too short "
           "for the slow physio features to express load.")

    lead("Is the high EEG number trustworthy? Mostly yes, with one caveat.")
    d.add_paragraph(
        "Methodologically her evaluation is sound: whole block-pairs are held out (no within-block leakage), "
        "and normalization and feature selection are fit on training data only. The one caveat is statistical, "
        "not a leak: selecting the best ~40-60 features out of 3038 on a SINGLE recording with only a few "
        "block-pair folds (color has few blocks) is a high-variance, selection-heavy setting, so the absolute "
        "EEG number can be optimistic and noisy from run to run; the EEG>physio DIRECTION, however, is robust. "
        "The EEG-only preprocessing fit on test-inclusive data (ICA, bad-channel interpolation) adds a small "
        "EEG-specific optimism but cannot explain the bulk of the gap.",
        style="Normal",
    )

    lead("Consistency with our results.")
    d.add_paragraph(
        "Her finding corroborates ours. In section 33 we found EEG-only matches or exceeds 'both' in every "
        "regime while physio-only sits at/near chance - same direction. Differences in the absolute level are "
        "expected: she uses a much richer EEG feature set (3038 features + LASSO) on a single recording, "
        "whereas our cross-subject/cross-task/cross-session numbers use a fixed ~191-feature EEG set and the "
        "harder across-unit generalization. In other words, both analyses agree that EEG is the workhorse "
        "modality and physio adds little at these window lengths; her larger EEG-vs-physio margin is mainly the "
        "feature-count/channel-count asymmetry plus the easier within-recording setting.",
        style="Normal",
    )

    d.save(str(DOC))
    print("Appended section 35 + plot to", DOC.name)


if __name__ == "__main__":
    main()
