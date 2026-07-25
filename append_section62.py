"""append_section62.py
Section 62: faithful replication of a colleague's 3038-feature EEG pipeline, and whether a richer
feature set or a different windowing extracts more cognitive-load signal. Fully self-contained,
maximally explicit opening paragraph (every feature, formula, and calculation spelled out; NO
cross-references). Reads _sveta_compare_rows.csv, _user_herwin_rows.csv, _stability_results.json.
NON-DESTRUCTIVE (appends; guards if present).
"""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import docx
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
TASKS = ["color", "nback", "rotation", "switch"]


def load_numbers():
    A = pd.read_csv(HERE / "_sveta_compare_rows.csv")
    B = pd.read_csv(HERE / "_user_herwin_rows.csv").merge(
        A[["label", "sveta_eeg", "user_eeg"]], on="label", how="inner")
    S = json.load(open(HERE / "_stability_results.json"))
    return A, B, S


def taskmean(df, col, t):
    s = df[df.task == t][col].dropna()
    return round(float(s.mean()), 3) if len(s) else None


def main():
    A, B, S = load_numbers()
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("62.") for p in d.paragraphs):
        raise SystemExit("Section 62 already present.")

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
        for r in rows:
            c = t.add_row().cells
            for i, v in enumerate(r):
                c[i].text = str(v)
        return t

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9); p.runs[0].italic = True

    d.add_heading("62. Replicating a colleague's 3038-feature EEG pipeline: does a richer feature set "
                  "or a different windowing extract more cognitive-load signal?", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "BIDS-format EEG recordings (Subjects/bids_edf/sub-0XX/ses-Y/eeg/"
        "*_eeg.edf) at 1200 Hz with 69 channels - 64 EEG in the 10-20 layout (including the A1/A2 ear "
        "references and F9/F10) plus 2 ECG, 2 GSR and 1 Respiration.")
    sub("1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions x 4 tasks (color, n-back, "
        "rotation, switch) = 96 recordings, all used (24 recordings per task).")
    sub("1.3", "Labels", "Easy/High cognitive load is fixed per block; the block order is "
        "E,H,H,E,E,H,H,E. The colleague's decoding is WITHIN a single recording, so the load label is "
        "the Easy/Hard block identity within that recording.")

    stephead(2, "Preprocessing  (held constant on purpose)")
    sub("2.1", "Whose preprocessing", "the colleague's own artifact removal uses FastICA, which is a "
        "STOCHASTIC decomposition (random initialisation) and cannot be reproduced bit-for-bit between "
        "MATLAB and Python. To make the comparison isolate the FEATURES, the MODEL and the WINDOWING "
        "(not the cleaning), both feature sets are computed on the SAME preprocessed data - this "
        "study's own cleaned recordings (batch_preprocessed_data_25062026).")
    sub("2.2", "That preprocessing", "per recording: rename 'FP*' to 'Fp*', apply the standard_1020 "
        "montage, drop A1/A2 (62 EEG remain); band-pass the EEG 0.5-40 Hz with a zero-phase FIR "
        "(Hamming) filter; detect and interpolate bad channels with pyprep; average-reference; remove "
        "cardiac, ocular and muscle components with FastICA (components = the PCA dimensions for 99% of "
        "EEG variance). The preprocessed EEG is kept at the full 1200 Hz.")
    sub("2.3", "Common-average reference (her step)", "before feature extraction the 62-channel EEG is "
        "re-referenced to the common average by subtracting, at every time sample, the mean across the "
        "62 channels - the colleague's final referencing step.")

    stephead(3, "Windowing / segmentation  (the two windowings that are compared)")
    sub("3.1", "The colleague's VARIABLE inter-trial window", "for trial t the window runs from 0.5 s "
        "BEFORE that trial's stimulus to the NEXT trial's stimulus (for the last trial of the "
        "recording, to that stimulus + 2 s), capped at the block boundary so it never crosses into "
        "another block. Because stimuli in a fast task (e.g. n-back) are only ~2-4 s apart, these "
        "windows are typically SHORTER than 8 s and vary in length trial to trial.")
    sub("3.2", "This study's FIXED 8 s window", "an 8 s window starting at each stimulus (skipped if a "
        "block boundary falls inside it). This is longer and identical for every trial, giving more "
        "samples per spectral estimate.")
    sub("3.3", "Sampling rate", "the colleague's features are computed at the native 1200 Hz (no EEG "
        "downsampling); this study's features at 300 Hz - each kept at its own pipeline's rate.")

    stephead(4, "Feature extraction  (the two feature sets, in full)")
    sub("4.1", "The colleague's 3038 EEG features = 49 per channel x 62 channels", "each channel's "
        "windowed signal yields 49 numbers: (i) 6 AMPLITUDE/MORPHOLOGY statistics - mean, standard "
        "deviation, skewness, kurtosis, peak-to-peak (max-min), and zero-crossing count; (ii) 6 BAND "
        "POWERS - delta 0.2-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 and total 0.2-45 Hz, each "
        "the integral of the Welch PSD over the band (Welch: 0.5 s Hamming sub-segments, 50% overlap, "
        "8*fs-point FFT; the band integral is a trapezoidal sum of the power-spectral-density over the "
        "band); (iii) 2 BAND-POWER RATIOS - theta/alpha and beta/(theta+alpha); (iv) 3 COMPLEXITY "
        "measures - approximate entropy and sample entropy (embedding m=2, tolerance r=0.2 x the "
        "signal's SD, computed on the signal downsampled to 4 Hz) and a box-counting fractal dimension "
        "(the negative slope of log(box count) vs log(1/scale) over 10 logarithmic scales); (v) 1 "
        "WAVELET APPROXIMATION mean plus 24 WAVELET-DETAIL features - a 10-level Daubechies-4 "
        "decomposition, taking the mean, variance, energy (sum of squares) and Shannon-style entropy "
        "(-sum x^2 log x^2) of detail levels 5 through 10; (vi) 7 HILBERT-ENVELOPE features - for theta "
        "(4-8), alpha (8-13) and beta (13-30) the signal is band-passed (4th-order Butterworth, "
        "zero-phase), the analytic-envelope power is taken via the Hilbert transform, and its "
        "mean-in-dB and its within-window linear slope (dB per second) are recorded, plus the log-ratio "
        "of the theta to alpha Hilbert power. NOTE the Hilbert-envelope MEAN of a band is essentially "
        "that band's power measured a different way.")
    sub("4.2", "This study's 191 EEG features", "186 per-channel band powers (theta 4-8, alpha 8-13, "
        "beta 13-30 over each of the 62 channels) plus 5 workload aggregates (frontal-midline theta "
        "over Fz/FCz/Cz; posterior alpha over Pz/P3/P4/POz/Oz/O1/O2; fronto-central low-beta over "
        "FC1/FCz/FC2/C1/Cz/C2; the theta/alpha ratio; the Pope beta/(alpha+theta) engagement index).")
    sub("4.3", "Physiology", "the colleague's decoding script is EEG-ONLY (it uses ECG only to seed the "
        "ICA). This study's physiology (ECG/GSR/Respiration/EOG, 22 features on 8 s windows) is added "
        "as a third feature set only for reference; it is not part of the colleague's model.")

    stephead(5, "Normalization")
    sub("5.1", "The colleague's features", "are absolute (not referenced to rest); the per-fold "
        "z-scoring in Step 6 removes each feature's offset and scale.")
    sub("5.2", "This study's features", "are expressed as 10*log10(trial/rest) in decibels relative to "
        "each session's own resting baseline (ratios by subtraction).")

    stephead(6, "This section's processing - the colleague's evaluation, replicated exactly")
    sub("6.1", "Block-pair holdout (outer CV)", "within each recording the outer folds are formed by "
        "pairing the i-th Easy block with the i-th Hard block; fold i holds out that ONE Easy + ONE "
        "Hard block as the test set and trains on the remaining blocks. The number of folds = "
        "min(number of Easy blocks, number of Hard blocks). Whole blocks are always held out (leak-free).")
    sub("6.2", "Per-fold normalization", "a StandardScaler is fit on the outer-TRAIN blocks only and "
        "applied to both train and the held-out test blocks (z-scoring each feature to mean 0, SD 1).")
    sub("6.3", "Feature selection (her LASSO)", "on the outer-train only: drop NaN and near-constant "
        "columns; PRESCREEN to ~500 features by ranking each feature's combined score = "
        "zscore(|Welch two-sample t between Easy and Hard|) + zscore(|point-biserial correlation with "
        "the label|); then LASSO (L1-penalised linear regression) with a 5-fold internal CV, taking the "
        "coefficients at the penalty that minimises cross-validated MSE, keeping the features with "
        "non-zero coefficient and CAPPING at the 60 largest by |coefficient|.")
    sub("6.4", "Model + hyper-parameter tuning", "a LINEAR SVM whose box constraint C is chosen from "
        "{0.01, 0.1, 1, 10} by an inner 5-fold CV on the outer-train (each inner fold re-runs the LASSO "
        "selection); the chosen C is refit on all outer-train and evaluated on the held-out pair.")
    sub("6.5", "Score", "balanced accuracy = 0.5 x (true-positive rate + true-negative rate), averaged "
        "over the outer folds to give one number per recording; chance = 0.50.")
    sub("6.6", "The three comparisons", "(A) the pipelines as each is actually run - her 3038 features "
        "on HER windows vs this study's 191 (and 191+physio) on the 8 s windows; (B) the SAME windows - "
        "this study's 191 features RE-COMPUTED on her variable windows vs her 3038 on those same "
        "windows, isolating the feature set from the windowing; (C) feature-selection STABILITY.")
    sub("6.7", "Stability calculations", "for each recording the LASSO selection is run on every outer "
        "fold, giving a set of selected features per fold. NOGUEIRA stability = 1 - [ (1/d) * sum over "
        "features of (M/(M-1)) * p_f (1-p_f) ] / [ (kbar/d)(1-kbar/d) ], where d = number of candidate "
        "features, M = number of folds, p_f = fraction of folds that selected feature f, and kbar = "
        "average number selected; it is 0 for chance-level (random) selection and 1 for identical "
        "selection every fold, and is CORRECTED for the number of candidates so 191 and 3038 can be "
        "compared fairly. The mean pairwise JACCARD (|intersection|/|union| of the selected sets, "
        "averaged over fold pairs) is also reported but is NOT corrected for the candidate count.")

    stephead(7, "Decoding, splits & folds")
    sub("7.1", "Level & unit", "trial-level features, decoded WITHIN each recording; block-pair outer "
        "CV (min(#Easy,#Hard) folds per recording); one balanced-accuracy per recording, averaged over "
        "the 24 recordings of each task.")

    # ---- 62.1 Comparison A ----
    d.add_heading("62.1  Comparison A - each pipeline as it is actually run (windows differ)", level=2)
    rows = []
    for lab, col in [("Her 3038 features (her windows)", "sveta_eeg"),
                     ("This study's 191 EEG (8 s)", "user_eeg"),
                     ("This study's EEG+physio (8 s)", "user_both")]:
        rows.append([lab] + [f"{taskmean(A, col, t):.3f}" for t in TASKS] +
                    [f"{A[col].mean():.3f}"])
    table(["Feature set", "color", "n-back", "rotation", "switch", "ALL"], rows)
    nb = A[A.task == "nback"].dropna(subset=["sveta_eeg", "user_eeg"])
    dd = nb["user_eeg"] - nb["sveta_eeg"]
    cap(f"Table 62.1: within-recording balanced accuracy (her block-pair nested-LASSO CV). n-back: "
        f"this study's 191 vs her 3038 = {dd.mean():+.3f}, {(dd>0).sum()}/{len(dd)} recordings, "
        f"Wilcoxon p={wilcoxon(dd).pvalue:.3f}. BUT the windows differ here (her variable vs 8 s), so "
        f"this mixes feature set with windowing - see Comparison B.")

    # ---- 62.2 Comparison B ----
    d.add_heading("62.2  Comparison B - the SAME windows (isolates the feature set from the windowing)",
                  level=2)
    nB = int((B.task == "nback").sum())
    prelim = nB < 24
    rows = []
    for lab, col in [("Her 3038 features (her windows)", "sveta_eeg"),
                     ("This study's 191 EEG (HER windows)", "user_eeg_herwin"),
                     ("This study's 191 EEG (8 s windows)", "user_eeg")]:
        rows.append([lab] + [f"{taskmean(B, col, t)}" for t in TASKS])
    table(["Feature set", "color", "n-back", "rotation", "switch"], rows)
    nbB = B[B.task == "nback"].dropna(subset=["sveta_eeg", "user_eeg_herwin"])
    dB = nbB["user_eeg_herwin"] - nbB["sveta_eeg"]
    pv = wilcoxon(dB).pvalue if len(dB) > 1 else float("nan")
    tag = f"(PRELIMINARY - {len(B)} of 96 recordings, {nB} n-back so far) " if prelim else \
        f"({nB} n-back recordings) "
    cap(f"Table 62.2 {tag}: with BOTH feature sets on her variable windows, n-back is a tie (this "
        f"study's 191 minus her 3038 = {dB.mean():+.3f}, {(dB>0).sum()}/{len(nbB)}, p={pv:.3f}); and "
        f"this study's SAME 191 features score higher on the 8 s windows than on her shorter windows - "
        f"i.e. the earlier n-back gap is the WINDOWING, not the feature set.")

    # ---- 62.3 Stability ----
    d.add_heading("62.3  Feature-selection stability (n-back, 24 recordings)", level=2)
    table(["Model", "Nogueira (0=random,1=identical)", "mean Jaccard", "~features kept (of 60 cap)"],
          [["This study's 191", f"{S['user']['nogueira_mean']:.3f}", f"{S['user']['jaccard_mean']:.3f}",
            f"{S['user']['meanK']:.0f}"],
           ["Her 3038", f"{S['sveta']['nogueira_mean']:.3f}", f"{S['sveta']['jaccard_mean']:.3f}",
            f"{S['sveta']['meanK']:.0f}"]])
    ut = ", ".join(f"{n} ({fr:.2f})" for n, fr in S["user_top_features"][:6])
    st = ", ".join(f"{n} ({fr:.2f})" for n, fr in S["sveta_top_features"][:6])
    cap(f"Table 62.3: BOTH selectors are near-random at the individual-feature level (Nogueira ~0.15-"
        f"0.21, far below 1). Most-often-selected - this study: {ut}. Her set: {st}. What reproduces in "
        f"both is band-power-type features (hers via the Hilbert envelope, which equals band power); "
        f"her exotic wavelet/complexity/morphology features do not reselect.")

    # ---- 62.4 Interpretation ----
    d.add_heading("62.4  Interpretation", level=2)
    normal(
        "Three findings, faithful to how the colleague runs her pipeline. (1) On matched windows the "
        "two feature sets are EQUIVALENT: her 3038 features - 16x more than this study's 191, adding "
        "amplitude morphology, five bands, two ratios, complexity (entropy, fractal dimension), a "
        "10-level wavelet decomposition and Hilbert-envelope statistics - decode n-back no better and "
        "no worse than this study's compact band-power set (Comparison B, a tie). So the richer feature "
        "space does not extract additional single-trial cognitive-load signal; the decodable signal is "
        "low-dimensional and already captured by band power. This is the p >> n regime: with ~120 "
        "trials and only a few held-out blocks, a LASSO over 3038 candidates cannot exploit the extra "
        "features reliably. (2) The apparent n-back advantage in the as-run comparison (Comparison A) is "
        "the WINDOWING, not the features: this study's same 191 features score higher on its fixed 8 s "
        "windows than on the colleague's shorter, variable inter-trial windows, because a longer window "
        "gives a cleaner spectral estimate; her windows, being ~2-4 s in a fast task, are noisier. (3) "
        "Neither pipeline yields a trustworthy feature-importance list: the LASSO selection is near "
        "random at the individual-feature level in BOTH (Nogueira stability ~0.15-0.21, where 0 is "
        "chance and 1 is perfectly reproducible), so a re-run on different blocks would return a "
        "substantially different 'top features' list. The only thing that reproduces on average is "
        "band power - and where the colleague's selector IS consistent, it lands on the Hilbert "
        "envelope of beta and on gamma power, i.e. band powers by another name. Overall: a rich, "
        "independently designed 3038-feature EEG pipeline neither out-decodes nor more-stably selects "
        "than this study's 191 band-power features; the compact, interpretable set is not leaving "
        "usable cognitive-load signal on the table, and the practical lever is the window length, not "
        "the feature count.")
    if prelim:
        normal("Note: Comparison B is preliminary (the same-windows recomputation was still running at "
               "documentation time); its n-back tie and the windowing effect are reported on the "
               "recordings completed so far and will be updated when the full run finishes. Comparisons "
               "A and C use all 96 / all 24 n-back recordings respectively.")

    try:
        d.save(str(DOC))
        print("Appended section 62.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
