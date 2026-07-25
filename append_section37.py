"""append_section37.py

Section 37: within-session detrending experiment. Opens with the mandatory
"which steps lead me to the results" provenance paragraph, written as NUMBERED
steps and sub-steps for readability, then the results, tables, plots, interpretation.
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


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("37.") for p in d.paragraphs):
        raise SystemExit("Section 37 already present.")

    def bold(t):
        p = d.add_paragraph(); r = p.add_run(t); r.bold = True

    def normal(t):
        d.add_paragraph(t, style="Normal")

    def stephead(n, title):
        p = d.add_paragraph(); r = p.add_run(f"Step {n} - {title}"); r.bold = True

    def sub(num, title, text):
        p = d.add_paragraph()
        r = p.add_run(f"{num}  "); r.bold = True
        if title:
            rt = p.add_run(f"{title}: "); rt.bold = True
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

    d.add_heading("37. Within-session detrending: does removing the slow drift help decoding?", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    # ---- Step 1 ----
    stephead(1, "Raw files")
    sub("1.1", "Source", "BIDS-format EEG recordings (Subjects/bids_edf/sub-0XX/ses-Y/eeg/*_eeg.edf) at 1200 Hz "
        "with 69 channels (64 EEG including the A1/A2 references, 2 ECG, 2 GSR, 1 Respiration) plus their "
        "channels.tsv / events.tsv / eeg.json sidecars.")
    sub("1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions (ses-a, ses-b) x 4 tasks "
        "(color, n-back, rotation, switch) = 96 recordings.")
    sub("1.3", "Labels", "Easy/High load is fixed per block; the block order is E,H,H,E,E,H,H,E.")

    # ---- Step 2 ----
    stephead(2, "Preprocessing  (VARICA pipeline; preprocessing_rest_ecgclean_20062026.py -> "
                "batch_preprocessed_data_rest_ecgclean_20062026_1)")
    sub("2.1", "Montage", "rename the g.tec 'FP*' labels to 'Fp*' and apply the standard_1020 montage.")
    sub("2.2", "Drop ear references", "remove A1/A2 - they have no scalp position and would corrupt an average "
        "reference.")
    sub("2.3", "Filtering", "every filter is a ZERO-PHASE FIR filter with a HAMMING window (firwin design): "
        "EEG band-pass 0.5-40 Hz; ECG band-pass 0.5-40 Hz; GSR low-pass 5 Hz (no high-pass, to keep the slow "
        "skin-conductance level); Respiration low-pass 2 Hz.")
    sub("2.4", "Pick the ECG channel", "the raw has two (ECG1/ECG2); keep the higher-scoring one, where the "
        "score = log(amplitude SD) + R-peak detectability (rhythmic peaks above mean+2.5 SD) minus penalties "
        "for saturation (clipping at the rails) and plateau (stuck/flatline; permissive 5%-of-range threshold "
        "so the normal baseline between beats is not penalised).")
    sub("2.5", "Pick the GSR channel", "the raw has two (GSR1/GSR2); keep the higher-scoring one, where the "
        "score = log(SD) minus saturation and sudden-jump (>5 SD of the sample differences) penalties, with NO "
        "plateau penalty because healthy EDA is legitimately slow. After 2.4-2.5: 62 EEG + 1 ECG + 1 GSR + 1 "
        "Respiration.")
    sub("2.6", "Bad EEG channels", "detect with pyprep (NoisyChannels: NaN/flat, deviation, correlation) on a "
        "0.5-40 Hz copy, then interpolate them.")
    sub("2.7", "Reference", "apply an average EEG reference across the clean channels.")
    sub("2.8", "ICA artifact removal", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed, task-only copy "
        "(number of components = the PCA dimensions explaining 99% of EEG variance; up to 3000 iterations), "
        "apply it back to the full 1200 Hz data, and automatically exclude components matching ECG (via the "
        "kept ECG channel), eye and muscle templates. The cleaned task data stays at 1200 Hz.")
    sub("2.9", "ECG R-peaks", "detect on the full ECG with MNE qrs_detector (5-35 Hz band-pass + adaptive "
        "threshold), then correct missed/ectopic beats with NeuroKit2 signal_fixpeaks (Kubios, iterative; "
        "Lipponen & Tarvainen 2019); save the corrected R-peak sample indices as JSON sidecars (task + rest).")
    sub("2.10", "Resting baseline", "crop a segment from the 'relaxation' triggers of the already-filtered data "
        "(verified to contain no task stimuli) and save it as a separate baseline FIF.")
    sub("2.11", "Outputs per recording", "a preprocessed task FIF, a baseline FIF, and the R-peak JSON sidecars.")

    # ---- Step 3 ----
    stephead(3, "Windowing / segmentation")
    sub("3.1", "Find trials", "locate the 'stimulus' annotations in the task FIF and skip the training stimuli.")
    sub("3.2", "Trial epoch", "take an 8-second window starting at each real-trial stimulus (the unit all "
        "features are computed on); a window is invalid/skipped if a boundary/bad segment falls inside it or "
        "fewer than 1 s remains.")
    sub("3.3", "Downsample", "EEG is downsampled 1200 -> 300 Hz before feature computation (features only need "
        "frequencies up to ~30 Hz, well under the 150 Hz Nyquist).")
    sub("3.4", "Spectral settings", "band powers use Welch PSD with a HAMMING window - standard theta/alpha/beta "
        "powers on 0.5 s sub-segments (50% overlap), workload band powers on 2 s sub-segments (50% overlap, "
        "density scaling).")
    sub("3.5", "Baseline windowing", "tile the resting baseline into 8 s windows at a 4 s step (first 3 s "
        "dropped) and average them, so the baseline reference is on the same 8 s window length as the trials "
        "(section 27).")

    # ---- Step 4 ----
    stephead(4, "Feature extraction per 8 s window  (191 EEG + 13 physio)")
    sub("4.1", "EEG band powers (per channel x 62)", "theta_power 4-8 Hz (slow rhythm, rises with "
        "load/drowsiness); alpha_power 8-13 Hz (posterior alpha falls under attention/load); beta_power "
        "13-30 Hz (faster activity, alertness/motor).")
    sub("4.2", "EEG workload aggregates (5)", "workload_frontal_theta_power = mean theta over Fz/FCz/Cz (rises "
        "with load); workload_posterior_alpha_power = mean alpha over Pz/P3/P4/POz/Oz/O1/O2 (falls with load); "
        "workload_low_beta_power = mean 13-20 Hz over all channels; workload_theta_alpha_ratio = frontal theta "
        "/ posterior alpha (rises with load); workload_engagement_index = global beta/(alpha+theta) (Pope "
        "engagement index).")
    sub("4.3", "Physio (13)", "ecg_mean_RR (mean beat interval), ecg_std_RR (RR variability / HRV), ecg_mean_HR "
        "(mean heart rate), ecg_std_HR (HR variability); resp_rate_per_min (breaths/min), "
        "resp_respiration_amplitude (mean peak-to-trough depth); gsr_mean_SCL (mean skin-conductance level), "
        "gsr_std_SCL (its SD), gsr_slope_SCL (linear slope over the window), gsr_SCR_count (number of SC peaks), "
        "gsr_mean_SCR_amplitude (mean peak magnitude), gsr_mean_SCR_latency (mean time between peaks), "
        "gsr_SCR_area (summed peak magnitude). Several GSR features are deliberate proxies - see section 31.")
    sub("4.4", "Computation notes", "ECG features come from the Kubios-corrected R-peaks that fall inside the "
        "8 s window (not re-detected per window); GSR SCR features are computed on a 4th-order Butterworth 1 Hz "
        "low-pass of the GSR with peaks at least 0.5 s apart; respiration peaks/troughs must be at least 2 s "
        "apart.")

    # ---- Step 5 ----
    stephead(5, "Baseline correction")
    sub("5.1", "Express vs rest", "each trial feature is referenced to that session's own rest - band and "
        "workload powers as 10*log10(trial / rest) in decibels, ratios/index and all physio by subtraction "
        "(trial - rest). This removes the per-subject/per-session offset at the source.")
    sub("5.2", "Output", "one CSV per recording in features_eeg_rest and features_physio_rest_ecgclean, with "
        "meta columns (subject, session, task, label, block, condition, y) followed by the feature columns.")

    # ---- Step 6 ----
    stephead(6, "This section's processing - the detrend")
    sub("6.1", "Fit & subtract", "for each recording separately, fit a straight line (order-1) of each feature "
        "against block position (1..8) and subtract the slope while keeping the feature's mean.")
    sub("6.2", "Why it is safe", "it uses block position only (NOT the Easy/High label), so it is label-free; "
        "because the block order is balanced in time, removing the slow line cannot remove the load contrast.")
    sub("6.3", "Leak-free within-subject", "for the within-subject test the line is fit on the TRAIN blocks of "
        "each fold ONLY and then applied to the held-out blocks, so the detrend never sees the test blocks "
        "(this matters - see the leakage note below).")

    # ---- Step 7 ----
    stephead(7, "Decoding, splits & folds")
    sub("7.1", "Feature set", "EEG + physio combined.")
    sub("7.2", "Per-fold pipeline", "drop columns that are NaN or near-constant on the training rows, z-score "
        "the rest with a StandardScaler FIT ON THE TRAINING FOLD ONLY, train a linear SVM (C=1); score = "
        "balanced accuracy (chance 0.50). Whole units are always held out (leak-free).")
    sub("7.3", "Block level", "each block's trials are averaged into a single feature vector first.")
    sub("7.4", "Within-subject block-CV", "StratifiedGroupKFold by block (n_splits = min(4, #Easy, #High)) "
        "within each recording.")
    sub("7.5", "Cross-subject LOSO (ses-a)", "train on the other 11 subjects of a task, test the held-out "
        "subject; 48 folds.")
    sub("7.6", "Cross-task LOTO (ses-a)", "train on a subject's other tasks, test the held-out task; 48 folds.")
    sub("7.7", "Cross-session", "train on one session, test the OTHER session of the same subject & task, both "
        "directions; 96 folds.")
    sub("7.8", "Comparison", "each regime is run on the original features and on the detrended features, and "
        "the change is reported.")

    # ---- the concept illustration ----
    d.add_heading("37.1  The idea, on one real feature", level=2)
    normal("Posterior alpha (the strongest drifter), averaged per block across the 45 first-session 8-block "
           "recordings. BEFORE: the 8 blocks climb over the session (the slow drift), so the same condition "
           "looks different early vs late and Easy/High points are vertically scrambled. AFTER subtracting the "
           "straight 'drift' line: the climb is gone and all Easy blocks sit above all High blocks. The "
           "Easy-High difference is unchanged (Easy -0.06 vs High -0.36) but the within-condition scatter "
           "halves (0.30 -> 0.15) - drift removed, load signal kept.")
    if (HERE / "_detrend_demo.png").exists():
        d.add_picture(str(HERE / "_detrend_demo.png"), width=Inches(6.5))
        cap("Figure 37.1: one real feature (posterior alpha) per block, before (left) and after (right) the "
            "linear within-session detrend.")

    # ---- results ----
    d.add_heading("37.2  Does it improve decoding? (results)", level=2)
    normal("Each regime was run on the original vs detrended features (block-level linear SVM, balanced "
           "accuracy). All numbers are leak-free.")
    table(["Regime", "Level", "Original", "Detrended", "Change"],
          [["Within-subject", "block-CV", "0.530", "0.616", "+0.086"],
           ["Cross-subject (LOSO)", "trial", "0.531", "0.540", "+0.009"],
           ["Cross-subject (LOSO)", "block", "0.551", "0.578", "+0.027"],
           ["Cross-task (LOTO)", "trial", "0.525", "0.520", "-0.005"],
           ["Cross-task (LOTO)", "block", "0.536", "0.528", "-0.009"],
           ["Cross-session", "trial", "0.558", "0.566", "+0.008"],
           ["Cross-session", "block", "0.562", "0.572", "+0.010"]])
    if (HERE / "_detrend_generalization.png").exists():
        d.add_picture(str(HERE / "_detrend_generalization.png"), width=Inches(6.2))
        cap("Figure 37.2: block-level balanced accuracy, original vs detrended (leak-free), per regime.")

    bold("A leakage catch (documented for honesty).")
    normal("A first attempt detrended each WHOLE recording and then ran within-subject block-CV, which reported "
           "within-subject 0.756. That was leakage: the trend line had been fit using the held-out test blocks, "
           "coupling them to the training blocks. Refitting the detrend on the TRAIN blocks only (Step 6.3) "
           "gives the honest within-subject value of 0.616. The cross-subject/task/session numbers were never "
           "affected because in those regimes each recording is entirely train or entirely test, so detrending "
           "a test recording by its own block-trend is just a per-recording (label-free) transform, like the "
           "existing baseline correction.")

    d.add_heading("37.3  Interpretation", level=2)
    normal("Within-session detrending gives a real but bounded benefit. It helps most WITHIN-subject (+0.086) - "
           "expected, since the drift is a pure within-recording nuisance that scatters same-condition blocks, "
           "so removing it directly cleans up single-recording decoding. It gives a modest, genuine "
           "CROSS-SUBJECT gain (+0.027 block) - removing each person's drift makes people a little more "
           "comparable. It barely moves CROSS-SESSION (+0.010), because resting-baseline correction already "
           "removes most of the day-to-day component. And it does NOT help CROSS-TASK (-0.009).")
    normal("Why cross-task does not benefit is informative: the detrend is applied to each task's recording "
           "separately, so each task's drift is already removed before decoding. The fact that this changes "
           "nothing means the drift was not what limited cross-task transfer - the limit is the task-specific "
           "difference in the EEG features themselves (color/n-back/rotation/switch evoke different patterns), "
           "which detrending cannot fix. (Note: this does NOT show that the drift's shape differs across a "
           "person's tasks - that is a separate question, testable by comparing per-task drift slopes within a "
           "subject.) Overall: detrending is worth keeping as a cheap, label-free preprocessing step for the "
           "within-subject and cross-subject settings, but it is not a remedy for the hard cross-task/"
           "cross-session generalization gap.")

    try:
        d.save(str(DOC))
        print("Appended section 37 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
