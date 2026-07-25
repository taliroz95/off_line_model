"""append_section58.py
Section 58: Easy-vs-High statistical differentiation of the EEG workload features - the theta/alpha
ratio (linear vs log), the per-feature Wilcoxon table (raw band powers), and the FOOOF-periodic
version (incl. the two ratio types and engagement). Fully self-contained opening paragraph.
"""
import sys
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("58.") for p in d.paragraphs):
        raise SystemExit("Section 58 already present.")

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

    d.add_heading("58. Easy-vs-High statistical differentiation of the EEG workload features: theta/alpha "
                  "ratio (linear vs log), per-feature Wilcoxon, and the FOOOF-periodic version", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "the raw data are g.tec HDF5 recordings (one file per subject x "
        "session x task) at 1200 Hz with 69 channels - 64 EEG in the 10-20 layout (including the A1/A2 "
        "ear references and F9/F10) plus 2 ECG, 2 GSR and 1 Respiration; the continuous signal is in "
        "RawData/Samples and the triggers (fixation, stimulus, keypress, block, relaxation) in "
        "AsynchronData.")
    sub("1.2", "BIDS conversion", "each HDF5 was converted to a BIDS recording (sub-0XX/ses-Y/eeg/"
        "*_eeg.edf, 1200 Hz, 69 channels) with channels.tsv, events.tsv (every trigger's sample, value "
        "and trial_type) and eeg.json; triggers and signal transfer exactly from HDF5 to BIDS.")
    sub("1.3", "Dataset", "12 subjects (001-013, no 006) x 2 sessions x 4 tasks (color, n-back, rotation, "
        "switch) = 96 recordings. The within-subject and raw-feature tests use the ses-a recording of each "
        "subject (12 per task); the FOOOF-periodic test pools both sessions per subject (n=12).")
    sub("1.4", "Labels", "each task runs in 8 blocks with load fixed per block in the order Easy, High, "
        "High, Easy, Easy, High, High, Easy; every trial inherits its block's Easy/High label.")

    stephead(2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Montage / ear refs", "rename the g.tec 'FP1/FPz/FP2' to 'Fp1/Fpz/Fp2', apply the "
        "standard_1020 montage, and drop A1/A2 (no scalp coordinate; would corrupt an average reference).")
    sub("2.2", "Filtering", "ONLY the EEG is filtered - a zero-phase FIR filter (Hamming window, firwin) "
        "band-passed 0.5-40 Hz; physiology is left unfiltered (not used in this section).")
    sub("2.3", "Channel selection", "keep the better of the two ECG and the two GSR channels by neurokit2 "
        "quality (not used here). After this: 62 EEG + 1 ECG + 1 GSR + 1 Respiration.")
    sub("2.4", "Task-block extraction", "cut the task data to the 8 task blocks using the paired 'block' "
        "triggers (each block's fixation count validated), pad +/-2 s, concatenate; inter-block rest and "
        "practice trials excluded.")
    sub("2.5", "Bad channels / reference", "detect bad EEG channels with pyprep (NaN/flat, deviation, "
        "correlation) and interpolate them, then apply an average EEG reference.")
    sub("2.6", "ICA artifact removal", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed copy "
        "(components = PCA dims explaining 99% of EEG variance, up to 3000 iterations), exclude the "
        "cardiac (via the kept ECG), ocular and muscle components, and apply the cleaning back to the full "
        "1200 Hz data.")
    sub("2.7", "Resting baseline", "a resting segment is cropped from the 'relaxation' triggers of the "
        "already-filtered data and saved separately, used below as each subject's/session's reference.")

    stephead(3, "Windowing / spectral settings  (extract_eeg_25062026.py)")
    sub("3.1", "Trials", "locate the 'stimulus' annotations in the preprocessed task recording, drop the "
        "practice stimuli, giving n_blocks x trials_per_block test trials.")
    sub("3.2", "Trial epoch", "an 8 s window starting at each stimulus is the unit every power value is "
        "computed on; a window is skipped if a block boundary falls inside it or less than 1 s remains.")
    sub("3.3", "Downsample", "the EEG is downsampled 1200 -> 300 Hz before the spectral computation (the "
        "bands of interest are below ~30 Hz, far under the 150 Hz Nyquist).")
    sub("3.4", "Spectral settings", "band powers use Welch's method (MNE psd_array_welch) with a Hamming "
        "window, 2 s sub-segments at 50% overlap and density scaling; a band power is the PSD integrated "
        "over the band.")
    sub("3.5", "Baseline windowing", "the resting baseline is tiled into 8 s windows at a 4 s step (first "
        "3 s dropped) and the per-window powers averaged, so the rest reference is on the same 8 s window "
        "length as the trials.")

    stephead(4, "Feature extraction - the EEG workload features tested")
    sub("4.1", "Frontal-midline theta", "mean 4-8 Hz power over Fz, FCz, Cz (expected to rise with load).")
    sub("4.2", "Posterior alpha", "mean 8-13 Hz power over Pz, P3, P4, POz, Oz, O1, O2 (expected to fall).")
    sub("4.3", "Fronto-central low-beta", "mean 13-20 Hz power over FC1, FCz, FC2, C1, Cz, C2 (expected "
        "to fall).")
    sub("4.4", "theta/alpha ratio - LINEAR", "frontal theta divided by posterior alpha, using the LINEAR "
        "powers (a ratio is not a power, so it is not log-transformed).")
    sub("4.5", "theta/alpha ratio - LOG", "the same ratio expressed in log space = log(theta/alpha) = "
        "(theta in dB) minus (alpha in dB); i.e. the difference of the two dB band powers. (Dividing the "
        "two dB powers instead, theta_dB/alpha_dB, is ill-posed - it is sign-unstable when alpha crosses "
        "rest - and was checked to collapse to chance, so it is not used.)")
    sub("4.6", "Engagement index", "the Pope (1995) index beta/(alpha+theta) computed over the fixed "
        "central-parietal sites Cz, Pz, P3, P4, POz (same electrodes for all three bands).")

    stephead(5, "Baseline normalization - decibels relative to personal rest")
    sub("5.1", "Express vs rest", "each band/workload power is 10*log10(trial power / rest power) in dB "
        "relative to the subject's own rest in that session (0 dB = equal to rest); the ratio and "
        "engagement index are referenced by subtraction. The LOG theta/alpha ratio of 4.5 is therefore "
        "simply the difference of the two dB-referenced band powers.")

    stephead(6, "This section's processing - three differentiation analyses")
    sub("6.1", "Within-subject ratio differentiation (ratio_compare.py)", "for each ses-a recording, the "
        "per-8 s-trial values of the linear and the log ratio are scored two ways WITHIN the recording "
        "(so between-subject offsets cannot contaminate it): AUC = the probability that a random High "
        "trial exceeds a random Easy trial (rank-based, invariant to any monotonic transform), and "
        "Cohen's d = (mean High - mean Easy) / pooled within-recording SD; both averaged over the 12 "
        "ses-a subjects per task.")
    sub("6.2", "Group Wilcoxon on the raw features (wilcoxon_table.py)", "for each task, each of the 12 "
        "ses-a subjects contributes ONE paired difference = (mean over its High trials) - (mean over its "
        "Easy trials) of the feature; a paired Wilcoxon signed-rank test asks whether that difference is "
        "non-zero across the 12 subjects. The 'all tasks' column pools the 12 subjects x 4 tasks = 48 "
        "paired differences (a descriptive overall test, with pseudo-replication since subjects repeat "
        "across tasks).")
    sub("6.3", "FOOOF-periodic version (fooof_ratio_engagement.py)", "separately, the spectrum is "
        "parameterized with FOOOF (spectral parameterization, fooof 1.1; fit 2-35 Hz, fixed aperiodic "
        "mode, peak width 1-8 Hz, up to 6 peaks, min peak height 0.05) on each canonical region's mean "
        "PSD per subject x condition (BOTH sessions pooled per subject, n=12), splitting it into the 1/f "
        "aperiodic background and the oscillatory peaks. The PERIODIC band power (the mean of the "
        "1/f-removed, flattened log10 spectrum over the band) is then used to recompute theta (frontal), "
        "alpha (posterior), low-beta (fronto-central), the two ratio versions and the Pope engagement "
        "index (the latter over the Pope sites), and the SAME paired Wilcoxon (per task + pooled) is run.")

    d.add_heading("58.1  theta/alpha ratio: which version differentiates Easy/High more (within-subject)",
                  level=2)
    table(["Task", "LINEAR  AUC", "LINEAR  d", "LOG  AUC", "LOG  d"],
          [["color", "0.500", "-0.03", "0.500", "-0.00"],
           ["n-back", "0.703", "+0.66", "0.703", "+0.74"],
           ["rotation", "0.536", "+0.18", "0.536", "+0.20"],
           ["switch", "0.588", "+0.22", "0.588", "+0.29"]])
    cap("Table 58.1: AUC is identical for the two versions in every task (they are monotonically "
        "related, so any rank/threshold measure cannot tell them apart); the LOG version's Cohen's d is "
        "consistently a little larger (it normalizes the ratio's heavy tail). The ratio differentiates "
        "best in n-back, then switch; color/rotation barely separate. The literal ratio-of-logs "
        "(theta_dB/alpha_dB) collapses to ~chance and is omitted.")

    d.add_heading("58.2  Paired Wilcoxon p of the RAW band-power features (per-subject High-Easy)", level=2)
    table(["EEG feature", "color", "n-back", "rotation", "switch", "all tasks", "dir"],
          [["frontal-midline theta", "0.622", "0.569", "0.569", "0.064", "0.733", "+ up"],
           ["posterior alpha", "0.569", "<.001*", "0.005*", "0.470", "<.001*", "- down"],
           ["fronto-central low-beta", "0.380", "<.001*", "0.233", "0.077", "<.001*", "- down"],
           ["theta/alpha ratio - LINEAR", "1.000", "<.001*", "0.339", "0.034*", "<.001*", "+ up"],
           ["theta/alpha ratio - LOG", "0.850", "<.001*", "0.092", "0.042*", "<.001*", "+ up"],
           ["engagement index (Pope)", "0.910", "0.110", "1.000", "0.266", "0.204", "~0"]])
    cap("Table 58.2: paired Wilcoxon signed-rank p; n=12 ses-a subjects per task; * = p<0.05; 'all tasks' "
        "= pooled 48 paired differences. With 30 tests, strict Bonferroni (alpha~0.0017) keeps only the "
        "<.001 cells.")

    d.add_heading("58.3  Same test on the FOOOF-periodic (1/f-removed) powers", level=2)
    table(["EEG feature (periodic)", "color", "n-back", "rotation", "switch", "all tasks", "dir"],
          [["theta (frontal)", "0.380", "0.204", "0.733", "0.005*", "0.084", "+ up"],
           ["alpha (posterior)", "0.791", "<.001*", "0.204", "0.176", "0.001*", "- down"],
           ["low-beta (fronto-central)", "0.910", "0.003*", "0.012*", "0.092", "<.001*", "- down"],
           ["theta/alpha ratio - LINEAR", "0.470", "<.001*", "0.970", "0.012*", "0.002*", "+ up"],
           ["theta/alpha ratio - LOG", "0.339", "<.001*", "0.677", "0.012*", "0.001*", "+ up"],
           ["engagement index (Pope)", "0.910", "0.910", "0.470", "0.470", "0.867", "~0"]])
    cap("Table 58.3: same paired Wilcoxon on the FOOOF periodic powers (both sessions pooled per subject, "
        "n=12). The three base bands reproduce the regional-FOOOF result; the two ratio versions are now "
        "significant in n-back AND switch and overall; engagement is non-significant throughout.")

    d.add_heading("58.4  Interpretation", level=2)
    normal("Three consistent messages. (1) On the theta/alpha ratio, the LINEAR and LOG versions carry "
           "the same Easy/High ranking (identical AUC), so they are interchangeable for thresholding/"
           "decoding; the LOG version (the difference of the dB powers) has a slightly larger effect size "
           "because it normalizes the ratio's distribution, and it is the cleaner choice. The ratio "
           "differentiates load mainly in n-back (strong) and switch (moderate). (2) Among the raw "
           "features, posterior alpha and fronto-central low-beta are the most robust (significant in "
           "n-back and overall, both falling with load), the theta/alpha ratio is the only feature "
           "significant in BOTH n-back and switch (because it pairs the alpha-fall with the theta-rise), "
           "while frontal theta alone and the engagement index do not reach significance. (3) Removing "
           "the 1/f background with FOOOF makes the same effects MORE significant on the weak features - "
           "frontal theta in switch goes from p=0.064 (raw) to p=0.005 (periodic), and the ratio becomes "
           "significant in switch - because a per-feature test cannot itself subtract the broadband 1/f "
           "the way a multivariate model can. n-back drives almost everything; color never separates.")

    try:
        d.save(str(DOC))
        print("Appended section 58 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
