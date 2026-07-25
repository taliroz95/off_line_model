"""append_section59.py
Section 59: FOOOF spectral-parameterization features per 8 s window and single-trial Easy/High decoding
across the four regimes (leak-free detrend; L1 sparse-SVM full vs best single feature; FOOOF vs a raw
band-power reference). Fully self-contained opening paragraph; reads _fooof_decode_results.json.
"""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.load(open(HERE / "_fooof_decode_results.json"))
REGN = {"within": "within-subject block-CV", "loso": "cross-subject LOSO",
        "loto": "cross-task LOTO", "xsession": "cross-session"}


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("59.") for p in d.paragraphs):
        raise SystemExit("Section 59 already present.")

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

    d.add_heading("59. FOOOF spectral-parameterization features per 8 s window and single-trial decoding "
                  "across the four regimes", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "g.tec HDF5 recordings (one per subject x session x task) at 1200 Hz "
        "with 69 channels - 64 EEG in the 10-20 layout (incl. A1/A2 and F9/F10) plus 2 ECG, 2 GSR, 1 "
        "Respiration; signal in RawData/Samples, triggers in AsynchronData.")
    sub("1.2", "BIDS conversion", "converted to BIDS (sub-0XX/ses-Y/eeg/*_eeg.edf, 1200 Hz, 69 channels) "
        "with channels.tsv, events.tsv and eeg.json; triggers and signal transfer exactly.")
    sub("1.3", "Dataset", "12 subjects (001-013, no 006) x 2 sessions x 4 tasks = 96 recordings, all used "
        "here. Labels: load fixed per block, order Easy, High, High, Easy, Easy, High, High, Easy.")

    stephead(2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Montage / ear refs", "rename 'FP*' to 'Fp*', apply standard_1020, drop A1/A2.")
    sub("2.2", "Filtering", "EEG only - zero-phase FIR (Hamming) band-pass 0.5-40 Hz; physiology "
        "unfiltered (not used here).")
    sub("2.3", "Channel selection", "keep the better ECG and GSR channel by neurokit2 quality (not used "
        "here): 62 EEG remain.")
    sub("2.4", "Task-block extraction", "cut to the 8 task blocks via the paired 'block' triggers "
        "(fixation counts validated), pad +/-2 s, concatenate; rest and practice excluded.")
    sub("2.5", "Bad channels / reference", "pyprep bad-channel detection (NaN/flat, deviation, "
        "correlation) + interpolation, then an average EEG reference.")
    sub("2.6", "ICA artifact removal", "FastICA on a 300 Hz-downsampled, 1 Hz high-passed copy "
        "(components = PCA dims for 99% EEG variance, up to 3000 iterations), exclude cardiac (via the "
        "kept ECG), ocular and muscle components, apply back to the full 1200 Hz data.")

    stephead(3, "Windowing")
    sub("3.1", "Trials", "locate the 'stimulus' annotations, drop practice stimuli; an 8 s window starts "
        "at each test stimulus (skipped if a block boundary falls inside or <1 s remains).")
    sub("3.2", "Downsample", "EEG downsampled 1200 -> 300 Hz before the spectral computation.")

    stephead(4, "Feature extraction - the FOOOF-per-8s features  (extract_fooof_8s.py -> "
             "features_fooof_25062026)")
    sub("4.1", "Per-window PSD", "for each 8 s window the Welch PSD of every EEG channel is computed "
        "(MNE psd_array_welch, 1-45 Hz, Hamming window, 2 s sub-segments at 50% overlap, density "
        "scaling).")
    sub("4.2", "FOOOF parameterization", "FOOOF (spectral parameterization, fooof 1.1; fit 2-35 Hz, "
        "fixed aperiodic mode, peak width 1-8 Hz, up to 6 peaks, min peak height 0.05) is applied to each "
        "canonical region's mean PSD (-> a PERIODIC band power = mean of the 1/f-removed flattened "
        "spectrum over the band) and to the all-channel mean PSD (-> the global aperiodic exponent and "
        "offset). One FOOOF fit per region per window.")
    sub("4.3", "The 5 FOOOF features", "periodic frontal theta (4-8 Hz over Fz/FCz/Cz), periodic "
        "posterior alpha (8-13 over Pz/P3/P4/POz/Oz/O1/O2), periodic fronto-central low-beta (13-20 over "
        "FC1/FCz/FC2/C1/Cz/C2), global aperiodic exponent (the 1/f slope), global aperiodic offset (the "
        "1/f intercept).")
    sub("4.4", "Reference feature set", "the 5 canonical RAW workload features (frontal-midline theta, "
        "posterior alpha, fronto-central low-beta, theta/alpha ratio, Pope engagement index) over the "
        "same windows - used to test whether FOOOF helps decoding.")

    stephead(5, "Normalization")
    sub("5.1", "FOOOF features", "are NOT baseline-corrected to rest: the periodic power is already 1/f-"
        "relative and the aperiodic parameters are broadly comparable across subjects; the per-fold "
        "z-scoring (Step 7) handles the remaining offset.")
    sub("5.2", "Raw reference features", "are expressed in dB relative to each session's own rest "
        "(10*log10(trial/rest) for powers, subtraction for the ratio/index), as in the band-power "
        "analyses.")

    stephead(6, "Leak-free detrending")
    sub("6.1", "Within-subject", "for the within-subject block-CV, each feature's linear slope against "
        "block position (1..8) is fit on the TRAINING blocks of the fold ONLY and subtracted from both "
        "the training and the held-out blocks (keeping the mean), so the detrend never sees the test "
        "blocks.")
    sub("6.2", "Cross regimes", "for cross-subject / cross-task / cross-session, each recording is "
        "detrended by its OWN block-position slope (label-free, using only its block index) before "
        "pooling; since training and test are SEPARATE recordings and no labels are used, this is "
        "leak-free.")

    stephead(7, "Decoding, splits & folds  (decode_fooof_8s.py)")
    sub("7.1", "Level", "trial level - each 8 s window is one sample.")
    sub("7.2", "Per-fold pipeline", "impute any failed-FOOOF NaN with the training-fold mean, drop "
        "near-constant columns, z-score the rest with a StandardScaler FIT ON THE TRAINING FOLD ONLY; "
        "score = balanced accuracy (chance 0.50).")
    sub("7.3", "Two model arms", "FULL = an L1-regularized linear SVM (LinearSVC, penalty='l1', "
        "dual=False, C=1) - a LASSO-style sparse SVM on all 5 features; SINGLE = the single best feature "
        "alone (linear SVM, C=1), reported with its name.")
    sub("7.4", "Within-subject block-CV", "StratifiedGroupKFold by block (n_splits = min(4, #Easy, "
        "#High)) within each of the 96 recordings; whole blocks held out.")
    sub("7.5", "Cross-subject LOSO (ses-a)", "train on the other 11 subjects of a task, test the "
        "held-out subject; 48 folds.")
    sub("7.6", "Cross-task LOTO (ses-a)", "train on a subject's other tasks, test the held-out task; 48 "
        "folds.")
    sub("7.7", "Cross-session", "train on one session, test the OTHER session of the same subject & task, "
        "both directions; 96 folds.")
    sub("7.8", "Comparison", "FOOOF vs the raw reference, and FULL vs SINGLE, for each regime.")

    d.add_heading("59.1  Results - balanced accuracy (leak-free detrend, chance 0.50)", level=2)
    rows = []
    for rk in ("within", "loso", "loto", "xsession"):
        f = R[rk]["FOOOF"]; r = R[rk]["RAW"]
        rows.append([REGN[rk],
                     f"{f['full_L1']:.3f}", f"{f['best_single_acc']:.3f} ({f['best_single']})",
                     f"{r['full_L1']:.3f}", f"{r['best_single_acc']:.3f} ({r['best_single']})"])
    table(["Regime", "FOOOF full (L1-SVM)", "FOOOF best single", "RAW full (L1-SVM)", "RAW best single"],
          rows)
    cap("Table 59.1: 8 s single-trial decoding. FOOOF = the 5 FOOOF-per-window features; RAW = the 5 "
        "canonical workload features. 'full' = L1 sparse SVM on all 5; 'best single' = the strongest one "
        "feature (linear SVM) with its name. Within block-CV n_splits=min(4,#E,#H) per 96 recordings; "
        "LOSO 48 folds; LOTO 48 folds; cross-session 96 folds.")

    d.add_heading("59.2  Interpretation", level=2)
    normal("Three findings. (1) FOOOF works at the 8 s window level - the per-window fits were stable "
           "(all windows parameterized), yielding three periodic regional powers plus the global "
           "aperiodic exponent and offset. (2) The full multivariate L1-SVM beats the best single feature "
           "in every regime (e.g. FOOOF 0.600 vs 0.564 within-subject), so combining the five features "
           "helps and the L1/LASSO sparsity is harmless with five inputs. (3) But FOOOF and the raw band "
           "powers decode at essentially the same level: raw is slightly higher within-subject (0.622 vs "
           "0.600), FOOOF slightly higher cross-task and cross-session, and LOSO is a tie (~0.555). So "
           "FOOOF gives no single-trial decoding advantage. This is consistent with the statistical "
           "tests, where FOOOF-periodic was MORE significant per feature: a per-feature test cannot "
           "subtract the broadband 1/f itself, so removing it helps there; but a multivariate classifier "
           "already removes the broadband structure implicitly - the per-fold z-scoring centres out each "
           "feature's offset, and the linear weights can cancel the shared 1/f as a common-mode across "
           "bands - so explicit 1/f removal buys it almost nothing. The aperiodic features are weak alone "
           "(exponent ~0.52, offset ~0.50) but contribute to the full model. The numbers also cross-check "
           "the rest of the study: leak-free within-subject ~0.60-0.62 and cross regimes ~0.54-0.56.")

    try:
        d.save(str(DOC))
        print("Appended section 59 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
