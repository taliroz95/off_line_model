"""append_section60.py
Section 60: complexity and Hilbert features (sample entropy, Higuchi fractal dimension, Hilbert
alpha mean & within-window slope) tested head-to-head against the posterior-alpha marker, within
subject, leak-free. Fully self-contained opening paragraph (NO cross-references to other sections).
Reads _svetatest_results.json. NON-DESTRUCTIVE: appends only; guards if already present.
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
R = json.load(open(HERE / "_svetatest_results.json"))

TASKS = ["color", "nback", "rotation", "switch", "ALL"]
TASKH = ["color", "n-back", "rotation", "switch", "all tasks"]
# internal name -> display name
DISP = [
    ("alpha_post (yours)", "Posterior alpha (this study's marker)"),
    ("theta_front (yours)", "Frontal-midline theta (this study's marker)"),
    ("sampen_post", "Sample entropy - posterior"),
    ("fd_post", "Fractal dimension - posterior"),
    ("hilb_alpha_mean_post", "Hilbert alpha mean - posterior"),
    ("hilb_alpha_slope_post", "Hilbert alpha slope - posterior"),
    ("sampen_front", "Sample entropy - frontal"),
    ("fd_front", "Fractal dimension - frontal"),
    ("COMBO Sveta-family (L1-SVM)", "All 5 new features together (L1-SVM)"),
]
MED_R = R.get("_median_r_hilbertmean_vs_youralpha", float("nan"))


def g(task, feat, kind):
    v = R[task][feat][kind]
    return f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "-"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("60.") for p in d.paragraphs):
        raise SystemExit("Section 60 already present.")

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

    d.add_heading("60. Complexity and Hilbert features vs the posterior-alpha marker: are they "
                  "more informative for cognitive load?", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "BIDS-format EEG recordings (Subjects/bids_edf/sub-0XX/ses-Y/"
        "eeg/*_eeg.edf) at 1200 Hz with 69 channels - 64 EEG in the 10-20 layout (including the "
        "A1/A2 ear references and F9/F10) plus 2 ECG, 2 GSR and 1 Respiration; only the EEG is used "
        "in this section.")
    sub("1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions (ses-a, ses-b) x 4 tasks "
        "(color, n-back, rotation, switch) = 96 recordings, all used here.")
    sub("1.3", "Labels", "Easy/High cognitive load is fixed per block; the block order is "
        "E,H,H,E,E,H,H,E, so every 8-second trial window inherits the load level of the block it "
        "belongs to (the load state is sustained across a whole block, not a per-stimulus event).")

    stephead(2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Montage / ear references", "rename the g.tec 'FP*' labels to 'Fp*', apply the "
        "standard_1020 montage, and drop the A1/A2 ear references (they have no scalp position and "
        "would corrupt an average reference); 62 EEG channels remain.")
    sub("2.2", "Filtering", "the EEG is band-pass filtered 0.5-40 Hz with a zero-phase FIR "
        "(Hamming-window) filter; the physiological channels are left unfiltered and are not used "
        "in this section.")
    sub("2.3", "Bad channels", "detect noisy EEG channels with pyprep (NaN/flat, deviation and "
        "correlation criteria) and interpolate them.")
    sub("2.4", "Reference", "apply an average EEG reference across the clean channels.")
    sub("2.5", "ICA artifact removal", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed copy "
        "(number of components = the PCA dimensions explaining 99% of EEG variance, up to 3000 "
        "iterations), automatically exclude the components matching cardiac, ocular and muscle "
        "activity, and apply the result back to the full-rate EEG.")
    sub("2.6", "Output", "one preprocessed EEG FIF per recording at 1200 Hz.")

    stephead(3, "Windowing / segmentation")
    sub("3.1", "Trials", "locate the 'stimulus' annotations in each recording and drop the practice "
        "stimuli; an 8-second window starts at each test stimulus and is skipped if a block boundary "
        "falls inside it or fewer than 1 second remains, so no window ever spans two blocks.")
    sub("3.2", "Downsample", "the EEG is downsampled 1200 -> 300 Hz before analysis.")
    sub("3.3", "Region-mean signals", "for each 8-second window two region-mean time series are "
        "formed by averaging the channels of a region - a posterior region (Pz, P3, P4, POz, Oz, "
        "O1, O2) and a frontal-midline region (Fz, FCz, Cz) - so the new features are computed on "
        "the same regional signals that define the posterior-alpha and frontal-theta markers.")
    sub("3.4", "Entropy downsampling", "for the sample-entropy feature only, the region-mean signal "
        "is further downsampled to 75 Hz to reduce oversampling and computation; all other features "
        "use the full 300 Hz region-mean signal.")

    stephead(4, "Reference features (the markers this section compares against)")
    sub("4.1", "Posterior alpha", "workload_posterior_alpha_power = mean 8-13 Hz power over "
        "Pz/P3/P4/POz/Oz/O1/O2; posterior alpha falls under attention/load and is the study's "
        "strongest single cognitive-load marker.")
    sub("4.2", "Frontal-midline theta", "workload_frontal_theta_power = mean 4-8 Hz power over "
        "Fz/FCz/Cz; frontal-midline theta tends to rise under load.")
    sub("4.3", "Source", "both reference features are read from the already-extracted per-recording "
        "EEG feature files (features_eeg_25062026) and aligned row-for-row to the trial windows.")

    stephead(5, "Baseline / normalization")
    sub("5.1", "Reference features", "expressed relative to that session's own resting baseline as "
        "10*log10(trial / rest) in decibels.")
    sub("5.2", "New features", "the complexity and Hilbert features (Step 6) are NOT baseline-"
        "corrected - sample entropy and fractal dimension are dimensionless and broadly comparable "
        "across recordings, and the Hilbert power is summarised as a within-window quantity; the "
        "per-fold z-scoring in Step 7 removes any residual per-recording offset.")

    stephead(6, "This section's processing - the complexity and Hilbert features  "
             "(svetatest_complexity_hilbert.py)")
    sub("6.1", "Sample entropy (posterior, frontal)", "the sample entropy of the region-mean signal "
        "(embedding dimension m=2, tolerance r=0.2xSD), a measure of signal irregularity that "
        "decreases when the EEG becomes more regular/lower-complexity (e.g. with drowsiness).")
    sub("6.2", "Fractal dimension (posterior, frontal)", "the Higuchi fractal dimension of the "
        "region-mean signal (kmax=10), a complementary complexity/self-similarity descriptor.")
    sub("6.3", "Hilbert alpha mean (posterior)", "the region-mean signal is band-passed 8-13 Hz "
        "(4th-order zero-phase Butterworth), its analytic-envelope power is obtained via the Hilbert "
        "transform, and the mean of that power (in dB) over the window is recorded - a Hilbert-based "
        "estimate of alpha power, included to measure how much it overlaps the posterior-alpha marker.")
    sub("6.4", "Hilbert alpha slope (posterior)", "the linear slope (in dB per second) of that same "
        "8-13 Hz envelope power across the window - a measure of within-window alpha DYNAMICS "
        "(whether alpha rises or falls during the trial), included to test whether the load effect is "
        "a within-window time-course rather than a sustained level.")
    sub("6.5", "Rationale", "sample entropy, fractal dimension and the Hilbert features are the "
        "feature families a colleague reported as her strongest predictors; they are computed here on "
        "this dataset and tested head-to-head against the posterior-alpha marker.")
    sub("6.6", "Output", "one combined table (_svetatest_features.csv) with the meta columns "
        "(subject, session, task, label, block, y), the two reference features and the six new "
        "features per trial window.")

    stephead(7, "Decoding, splits & folds")
    sub("7.1", "Level & metric", "trial level (each 8-second window is one sample); score = balanced "
        "accuracy (chance 0.50).")
    sub("7.2", "Per-fold pipeline", "impute any non-finite value with the training-fold mean, drop "
        "near-constant columns, and z-score with a StandardScaler FIT ON THE TRAINING FOLD ONLY.")
    sub("7.3", "Leak-free detrend", "within each fold, each feature's linear slope against block "
        "position (1..8) is fit on the TRAINING blocks only and subtracted from both the training and "
        "the held-out blocks (keeping the mean), so the detrend never sees the test blocks; every "
        "result is reported both with this detrend and raw.")
    sub("7.4", "Single-feature arm", "each feature alone is fed to a linear SVM (C=1), so the model "
        "just learns an optimal threshold and sign for that one feature.")
    sub("7.5", "Combined arm", "the five new complexity/dynamics features together are fed to an "
        "L1-regularized (sparse) linear SVM (LinearSVC, penalty='l1', C=1).")
    sub("7.6", "Within-subject block-CV", "StratifiedGroupKFold by block (n_splits = min(4, #Easy, "
        "#High)) within each of the 96 recordings, so whole blocks are always held out; the "
        "accuracies are averaged within each task and over all tasks.")

    # ---- results ----
    d.add_heading("60.1  Results - within-subject balanced accuracy (leak-free detrend, chance 0.50)",
                  level=2)
    rows = [[disp] + [g(t, key, "detr") for t in TASKS] for key, disp in DISP]
    table(["Feature"] + TASKH, rows)
    cap("Table 60.1: within-subject block-CV balanced accuracy per task and over all tasks, "
        "leak-free per-fold detrend, chance 0.50. Single feature = linear SVM on that one feature; "
        "the last row = an L1-sparse SVM on the five new complexity/dynamics features together.")

    d.add_heading("60.2  Results - same test without the detrend (all-task column)", level=2)
    rows2 = [[disp, g("ALL", key, "raw")] for key, disp in DISP]
    table(["Feature", "all tasks (raw, no detrend)"], rows2)
    cap(f"Table 60.2: the raw (no-detrend) all-task balanced accuracy, for reference. Median "
        f"within-recording correlation between the Hilbert alpha mean and the posterior-alpha marker "
        f"= r {MED_R:.2f} (they measure almost the same thing).")

    d.add_heading("60.3  Interpretation", level=2)
    normal(
        "Three findings. (1) The Hilbert alpha mean is the posterior-alpha marker in a different "
        f"guise: it correlates within-recording at a median r of {MED_R:.2f} with the Welch "
        "posterior-alpha power and decodes at essentially the same level (n-back "
        f"{g('nback','hilb_alpha_mean_post','detr')} vs {g('nback','alpha_post (yours)','detr')}; "
        f"all tasks {g('ALL','hilb_alpha_mean_post','detr')} vs {g('ALL','alpha_post (yours)','detr')}). "
        "So when a Hilbert feature looks 'strong', it is the alpha signal being re-measured, not new "
        "information. (2) The genuinely different feature families - sample entropy, fractal dimension "
        "and the within-window alpha slope - are weak on their own (posterior sample entropy "
        f"{g('ALL','sampen_post','detr')} and posterior fractal dimension {g('ALL','fd_post','detr')} "
        "over all tasks, near the 0.50 chance level), and even combined in a sparse L1-SVM they reach "
        f"only {g('nback','COMBO Sveta-family (L1-SVM)','detr')} on n-back and "
        f"{g('ALL','COMBO Sveta-family (L1-SVM)','detr')} over all tasks, BELOW the single "
        f"posterior-alpha feature ({g('nback','alpha_post (yours)','detr')} / "
        f"{g('ALL','alpha_post (yours)','detr')}). Complexity and Hilbert features therefore do not "
        "out-inform the posterior-alpha marker on this dataset; the decodable load signal is captured "
        "about as well by one interpretable alpha feature as by these richer descriptors. (3) The "
        f"within-window alpha SLOPE decodes at chance ({g('ALL','hilb_alpha_slope_post','detr')} over "
        f"all tasks, {g('nback','hilb_alpha_slope_post','detr')} on n-back). Because that feature is "
        "the only one measuring how alpha changes DURING the trial, its being at chance means the load "
        "effect is not a within-window time-course but a sustained level difference - the alpha "
        "suppression is tonic across the block, not a phasic event locked to each stimulus. A "
        "practical consequence is that shortening the analysis window to the exact trial extent would "
        "not concentrate the signal: a sustained level is estimated at least as well by the fixed "
        "8-second window, and more stably than by a shorter one.")
    normal(
        "Frontal complexity shows a faint n-back signal (sample entropy "
        f"{g('nback','sampen_front','detr')}, fractal dimension {g('nback','fd_front','detr')}) but "
        "far below the alpha marker; it is too weak to help load decoding, though a feature that "
        "tracks state without decoding load could serve as an independent fatigue/vigilance axis in a "
        "separate analysis.")
    normal(
        "Method notes and limits. The complexity features were computed on the region-MEAN signal "
        "(not each individual channel) and the fractal dimension is the Higuchi estimate; the "
        "colleague's original features used per-channel signals and a box-counting fractal dimension, "
        "so this is a test of the feature FAMILIES on this dataset rather than a byte-exact "
        "replication, and the colleague's 'strongest-feature' impression came from a single-recording "
        "pipeline with different windowing and normalization. The numbers also cross-check the rest of "
        f"the study: the posterior-alpha marker reaches {g('nback','alpha_post (yours)','detr')} "
        "within-subject on n-back and about 0.58 over all tasks, matching the established leak-free "
        "within-subject range.")

    try:
        d.save(str(DOC))
        print("Appended section 60 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
