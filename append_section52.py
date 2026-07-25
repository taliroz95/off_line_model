"""append_section52.py

Section 52: the full consolidated pipeline + feature catalogue. Opens with the mandatory
numbered provenance paragraph but in exhaustive detail: raw data -> preprocessing (every
decision) -> windowing -> feature extraction (EVERY feature: computation, verbal meaning,
expected Hard-vs-Easy direction from the literature, and the physiological mechanism) ->
normalizations/corrections -> model -> generalization regimes with the exact folds.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import docx
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("52.") for p in d.paragraphs):
        raise SystemExit("Section 52 already present.")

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
        p.paragraph_format.left_indent = Pt(18)

    def table(headers, rows, widths=None):
        t = d.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
        for i, h in enumerate(headers):
            for r in t.rows[0].cells[i].paragraphs[0].add_run(h),:
                r.bold = True
        for row in rows:
            c = t.add_row().cells
            for i, v in enumerate(row):
                c[i].text = str(v)
        return t

    def smallcap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)

    d.add_heading("52. Full pipeline and feature catalogue (consolidated methods)", level=1)
    bold("Which steps lead me to the results that are shown in this work - in full detail:")

    # ===== STEP 1 RAW =====
    stephead(1, "Raw data")
    sub("1.1", "Dataset", "the CogLoad multimodal cognitive-load battery, in BIDS format. 12 subjects "
        "(sub-001..sub-013, no sub-006) x 2 sessions (ses-a, ses-b) x 4 tasks = 96 recordings. Each is a "
        "g.tec EDF run sampled at 1200 Hz with 69 channels: 64 EEG (10-20 layout incl. the A1/A2 ear "
        "references) + 2 ECG (ECG1/ECG2) + 2 GSR (GSR1/GSR2) + 1 Respiration, with channels.tsv / "
        "events.tsv / eeg.json sidecars.")
    sub("1.2", "Tasks", "color (a colour perceptual/working task), n-back (verbal/spatial working "
        "memory), rotation (mental rotation / visuospatial), switch (task-switching / executive control). "
        "Each task is run as a sequence of blocks.")
    sub("1.3", "Labels", "difficulty (Easy vs High) is fixed PER BLOCK, not per trial. The block order is "
        "E,H,H,E,E,H,H,E for the 8-block tasks; the colour task of the first three subjects is 6 blocks "
        "(E,H,H,E,E,H). Easy/High correspond to the protocol's low vs high load level of that task (e.g. "
        "low vs high n in n-back). Because the label is per block, a random-trial split LEAKS - whole "
        "blocks are always held out (the central methodological rule of this work).")

    # ===== STEP 2 PREPROCESSING =====
    stephead(2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Load & type", "read each EDF + sidecars; assign channel names/types from channels.tsv. "
        "EEG path is pure MNE; physiology path is pure neurokit2.")
    sub("2.2", "Montage", "rename the g.tec 'FP1/FP2/FPz' to MNE's 'Fp1/Fp2/Fpz' and apply the "
        "standard_1020 montage (3-D electrode positions).")
    sub("2.3", "Drop ear references", "remove A1/A2 - they have no scalp position, cannot be "
        "interpolated, and would distort an average reference. Leaves 62 EEG channels.")
    sub("2.4", "Pick ECG channel", "keep the better of ECG1/ECG2 by the mean neurokit2 ecg_quality "
        "(per-beat template match) of the nk-cleaned ECG.")
    sub("2.5", "Pick GSR channel", "keep the better of GSR1/GSR2 by a neurokit2-based score (number of "
        "well-formed phasic SCRs + tanh(std)). NOTE the section-50 audit: this selector picks the cleaner "
        "channel but has no absolute quality gate and the GSR score is crude; corrupted recordings are "
        "handled by the section-50 masking, not the selector.")
    sub("2.6", "Filtering", "EEG ONLY is filtered, with MNE: a zero-phase FIR (Hamming window, firwin) "
        "band-pass 0.5-40 Hz. The physiological channels are deliberately left UNFILTERED here because "
        "neurokit2 does all physiological cleaning at the feature stage (ecg_clean / eda_clean / "
        "rsp_clean / eog_clean).")
    sub("2.7", "Resting baseline", "crop the ~30 s eyes-open rest from the 'relaxation' triggers of the "
        "already-filtered data (truncated before any task stimulus) and keep it as a separate baseline "
        "Raw - it shares the task data's filtering and gets the same cleaning below.")
    sub("2.8", "Task-block extraction", "identify the task blocks from paired 'block' markers (for "
        "sub-001/ses-a, where those markers are absent, reconstruct blocks by counting fixations per the "
        "known protocol), pad each by +/-2 s, merge touching intervals, and concatenate into a task-only "
        "Raw.")
    sub("2.9", "Bad channels", "detect bad EEG channels with pyprep (NoisyChannels: NaN/flat, deviation, "
        "correlation) on a 0.5-40 Hz copy, combined with any channels.tsv-marked bad; interpolate them by "
        "spherical spline.")
    sub("2.10", "Reference", "apply an average EEG reference across the clean channels (before ICA).")
    sub("2.11", "ICA", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed, task-only EEG copy; the "
        "number of components is the PCA dimensionality explaining 99% of EEG variance (not a fixed "
        "number); up to 3000 iterations; random_state 42. Auto-detect and remove cardiac components "
        "(find_bads_ecg against the kept ECG channel), ocular components (find_bads_eog against VEOG = "
        "mean of Fp1/Fpz/Fp2 and HEOG = left-right frontal differences), and muscle components "
        "(find_bads_muscle, top 15 by score). The solution is applied to the full 1200 Hz task data; the "
        "final EEG stays full-rate and full-channel.")
    sub("2.12", "Keep the eye components as EOG", "before ICA removes them, the top vertical (blink) and "
        "horizontal (saccade) eye IC source time courses are captured and re-attached after cleaning as "
        "two physiological 'eog' channels (EOG_vertical, EOG_horizontal). The EEG is still cleaned of "
        "these components; the eye activity is preserved as a signal. Done for task AND baseline.")
    sub("2.13", "ECG R-peaks", "on the full ECG, nk.ecg_clean + nk.ecg_peaks(correct_artifacts=True) "
        "(Kubios artifact correction, Lipponen & Tarvainen 2019); the corrected R-peak samples are saved "
        "as JSON sidecars (task + baseline).")
    sub("2.14", "Outputs", "per recording: a cleaned task FIF (62 EEG + 1 ECG + 1 GSR + 1 Resp + 2 EOG), "
        "a baseline FIF (same channels), and R-peak JSONs. All 96 recordings processed; ICA converged on "
        "all 96.")

    # ===== STEP 3 WINDOWING =====
    stephead(3, "Windowing / segmentation")
    sub("3.1", "Trials", "locate the 'stimulus' annotations and skip the training stimuli; each real "
        "trial gets an 8 s analysis window starting at its stimulus. A window is invalid (skipped) if a "
        "block boundary falls inside it or fewer than 1 s remains.")
    sub("3.2", "EEG downsample", "EEG is downsampled 1200 -> 300 Hz before spectral features (all bands "
        "are <= 30 Hz, far under the 150 Hz Nyquist).")
    sub("3.3", "Welch settings", "band powers use Welch PSD (mne.time_frequency.psd_array_welch, Hamming "
        "window): the standard per-channel band powers on 0.5 s sub-segments (50% overlap, 8 s FFT); the "
        "workload band powers on 2 s sub-segments (50% overlap, 8 s FFT).")
    sub("3.4", "Baseline windows (section 27)", "the resting baseline is tiled into 8 s windows at a 4 s "
        "step (50% overlap) after dropping the first 3 s, and the per-window feature vectors are averaged "
        "- so the baseline reference is computed at the SAME 8 s window length as the trials.")

    # ===== STEP 4 FEATURES =====
    stephead(4, "Feature extraction - the complete catalogue (191 EEG + 22 physio per 8 s window)")
    normal("Every feature below is computed per 8 s window and then baseline-corrected (Step 5). The "
           "'Hard vs Easy' column is the direction expected from the literature; the 'Mechanism' column is "
           "the physiological account. Where evidence is genuinely mixed it is marked. Our own observed "
           "directions (sections 36, 45-46) broadly match these, most strongly in n-back.")

    d.add_heading("52.A  EEG band powers - per channel (x62): theta_power, alpha_power, beta_power "
                  "(186 features)", level=2)
    table(["Feature (each of 62 channels)", "Computation", "Hard vs Easy (literature)", "Mechanism / physiology"],
          [["theta_power (4-8 Hz)",
            "Welch PSD integrated 4-8 Hz; -> dB vs rest",
            "INCREASE, strongest at frontal-midline (Fz/FCz/Cz)",
            "Medial-PFC / anterior-cingulate theta indexes cognitive control and working-memory "
            "maintenance and rises with load (Jensen & Tesche 2002; Sauseng et al. 2010; Cavanagh & "
            "Frank 2014)."],
           ["alpha_power (8-13 Hz)",
            "Welch PSD integrated 8-13 Hz; -> dB vs rest",
            "DECREASE (desynchronization) at posterior, task-relevant sites; can INCREASE with internal "
            "attention / active inhibition in some paradigms",
            "Thalamo-cortical alpha implements functional inhibition/gating: it desynchronizes (drops) "
            "when task-relevant posterior cortex is engaged (ERD) and synchronizes (rises) when "
            "irrelevant cortex is suppressed (Pfurtscheller & Lopes da Silva 1999; Klimesch 2012)."],
           ["beta_power (13-30 Hz)",
            "Welch PSD integrated 13-30 Hz; -> dB vs rest",
            "MIXED; fronto-central beta may increase with alertness/active maintenance",
            "Beta reflects cortical activation and maintenance of the current cognitive/sensorimotor set "
            "('status quo'); it falls when the set is updated (Engel & Fries 2010)."]])

    d.add_heading("52.B  EEG workload aggregates (5 features)", level=2)
    table(["Feature", "Computation", "Hard vs Easy (literature)", "Mechanism / physiology"],
          [["workload_frontal_theta_power",
            "mean theta over Fz/FCz/Cz; dB vs rest",
            "INCREASE", "frontal-midline theta = WM/control load (as 52.A theta)."],
           ["workload_posterior_alpha_power",
            "mean alpha over Pz/P3/P4/POz/Oz/O1/O2; dB",
            "DECREASE", "posterior alpha desynchronization with visual/attentional engagement."],
           ["workload_low_beta_power",
            "mean 13-20 Hz over fronto-central FC1/FCz/FC2/C1/Cz/C2; dB",
            "MIXED (we observed a DECREASE, section 45.6)",
            "fronto-central beta = engagement / set maintenance; direction is task-dependent."],
           ["workload_theta_alpha_ratio",
            "frontal_theta / posterior_alpha (linear power ratio)",
            "INCREASE", "combines theta-up and alpha-down; a standard single-number workload index."],
           ["workload_engagement_index",
            "beta / (alpha + theta) over the Pope sites Cz/Pz/P3/P4/POz (linear)",
            "INCREASE with engagement",
            "the Pope et al. (1995) EEG engagement index; rises with task engagement / alertness."]])

    d.add_heading("52.C  ECG / heart-rate variability (6 features)", level=2)
    normal("All from the Kubios-corrected R-peaks falling inside the 8 s window; RR = inter-beat "
           "interval, HR = 60/RR.")
    table(["Feature", "Computation", "Hard vs Easy (literature)", "Mechanism / physiology"],
          [["ecg_mean_RR", "mean of RR intervals (s)", "DECREASE",
            "mental load speeds the heart (shorter RR) via sympathetic activation and vagal withdrawal "
            "(Mulder 1992; Berntson et al. 1997)."],
           ["ecg_mean_HR", "mean of 60/RR (bpm)", "INCREASE", "same - faster heart rate under load."],
           ["ecg_std_RR", "SD of RR (s)", "DECREASE",
            "short-term heart-rate variability falls with mental effort (Thayer & Lane 2000; Mulder)."],
           ["ecg_std_HR", "SD of HR (bpm)", "DECREASE", "as ecg_std_RR (HRV reduction)."],
           ["ecg_HRV_RMSSD", "sqrt(mean(successive dRR^2)) (ms)", "DECREASE",
            "RMSSD indexes vagal/parasympathetic activity, which is withdrawn under cognitive load."],
           ["ecg_HRV_pNN50", "% of |dRR| > 50 ms", "DECREASE", "parasympathetic index, falls with load."]])

    d.add_heading("52.D  Respiration (3 features)", level=2)
    table(["Feature", "Computation", "Hard vs Easy (literature)", "Mechanism / physiology"],
          [["resp_rate_per_min", "mean neurokit2 instantaneous breathing rate", "INCREASE",
            "breathing speeds up under cognitive load / arousal (Grassmann et al. 2016)."],
           ["resp_respiration_amplitude", "mean neurokit2 per-breath amplitude", "MIXED (often shallower)",
            "effort can shift breathing toward faster/shallower, but evidence is variable."],
           ["resp_rate_std", "SD of the instantaneous rate", "MIXED (may increase irregularity)",
            "load can increase breath-to-breath irregularity; weak and inconsistent."]])

    d.add_heading("52.E  GSR / electrodermal (8 features)", level=2)
    normal("From nk.eda_clean (3 Hz low-pass) decomposed by nk.eda_phasic (0.05 Hz high-pass) into TONIC "
           "(SCL) and PHASIC (SCR) components; SCRs detected by nk.eda_peaks.")
    table(["Feature", "Computation", "Hard vs Easy (literature)", "Mechanism / physiology"],
          [["gsr_mean_SCL", "mean tonic skin-conductance level", "INCREASE",
            "sympathetic arousal raises eccrine sweat-gland activity and thus skin conductance "
            "(Dawson, Schell & Filion; Boucsein 2012)."],
           ["gsr_std_SCL", "SD of SCL in the window", "INCREASE", "more electrodermal variability under arousal."],
           ["gsr_slope_SCL", "linear slope of the tonic component", "INCREASE (rising)",
            "sustained high load drives a rising SCL."],
           ["gsr_SCR_count", "number of phasic SCR peaks", "INCREASE",
            "more discrete sympathetic phasic responses under effort/arousal."],
           ["gsr_mean_SCR_amplitude", "mean SCR trough-to-peak amplitude", "INCREASE",
            "larger phasic sympathetic bursts."],
           ["gsr_mean_SCR_latency", "mean inter-SCR interval", "MIXED",
            "shorter intervals would follow from more frequent SCRs; weak/variable."],
           ["gsr_SCR_area", "sum of SCR amplitudes", "INCREASE", "total phasic sympathetic activity."],
           ["gsr_SCR_area_AUC", "integral of the phasic signal", "INCREASE", "total phasic activity."]])

    d.add_heading("52.F  Ocular / EOG - the kept eye components (5 features)", level=2)
    normal("From the EOG channels reconstructed in Step 2.12: vertical (blinks) via nk.eog_clean + "
           "nk.eog_findpeaks; horizontal (saccades) via the spread of the cleaned signal.")
    table(["Feature", "Computation", "Hard vs Easy (literature)", "Mechanism / physiology"],
          [["eog_blink_count", "number of blinks in the window", "USUALLY DECREASE under visual/encoding "
            "load (mixed; increases with fatigue/time-on-task)",
            "blinks are inhibited during demanding visual processing / encoding to avoid losing input; "
            "blink rate also tracks dopaminergic/attentional state (Maffei & Angrilli 2018)."],
           ["eog_blink_rate", "blinks per minute", "as eog_blink_count", "same."],
           ["eog_blink_mean_amplitude", "mean blink peak magnitude", "MIXED", "weak/variable."],
           ["eog_heog_std", "SD of the cleaned horizontal EOG", "TASK-DEPENDENT (up with more scanning)",
            "horizontal eye movements / saccades increase with visual search or spatial manipulation."],
           ["eog_heog_range", "range of the cleaned horizontal EOG", "as eog_heog_std", "same."]])

    normal("Aperiodic note (sections 44-45): the EEG spectrum is also the sum of an APERIODIC 1/f "
           "background (offset + exponent) and the PERIODIC peaks above it. The band-power features are "
           "TOTAL power (both mixed); FOOOF parameterization (section 45) showed the alpha load effect is "
           "a genuine OSCILLATORY suppression and that the aperiodic exponent also steepens with load - a "
           "shift in cortical excitation/inhibition balance (Gao, Peterson & Voytek 2017; Donoghue et al. "
           "2020).")

    # ===== STEP 5 NORMALIZATION =====
    stephead(5, "Normalizations & corrections")
    sub("5.1", "Resting-baseline correction", "every trial feature is expressed relative to that "
        "session's own rest: POWER features as 10*log10(trial/rest) decibels; ratios, indices and ALL "
        "physiology by subtraction (trial - rest). This removes each subject/session's offset at the "
        "source and is the principled form of per-subject normalization.")
    sub("5.2", "Per-fold standardization", "inside every train/test split, surviving features are "
        "z-scored by a StandardScaler FIT ON THE TRAINING DATA ONLY and applied to the test data (no "
        "leakage).")
    sub("5.3", "Per-fold feature pruning", "before each fit, features that are NaN on any training row or "
        "near-constant (std < 0.01) on the training rows are dropped; the test data is restricted to the "
        "survivors and any test NaN is imputed with the training mean.")
    sub("5.4", "Corrupted-channel masking (section 50)", "physiological recordings whose ECG or GSR is "
        "corrupted (per-recording robust-z > 5 on a marker feature) have that modality's features set to "
        "NaN (masked physio set), so the per-fold NaN filter removes them.")
    sub("5.5", "Optional within-session detrend (section 37)", "where used, each recording's features are "
        "detrended by their own linear trend against block position (label-free), removing the slow "
        "within-session drift while keeping the mean.")

    # ===== STEP 6 MODEL =====
    stephead(6, "Model")
    sub("6.1", "Classifier", "a support-vector machine, linear kernel (and RBF as a check), C = 1 "
        "(moderate L2 regularization), gamma = 'scale' for RBF, fixed random_state. The linear C=1 SVM is "
        "the headline model (C-tuning consistently returns C=1).")
    sub("6.2", "Score", "balanced accuracy (mean of per-class recall; chance = 0.50), robust to any "
        "Easy/High imbalance.")
    sub("6.3", "Trial vs block level", "results are reported at trial level (each 8 s window) and at "
        "BLOCK level (each block's trials averaged into one feature vector first, then classified).")

    # ===== STEP 7 GENERALIZATION =====
    stephead(7, "Generalization regimes - how train/test are built, with the exact folds")
    sub("7.1", "Leak-free rule", "because the label is per block, whole BLOCKS (within-subject) or whole "
        "RECORDINGS (cross-subject/task/session) are always held out - no trial in a test set shares its "
        "block with any training trial.")
    sub("7.2", "Within-subject block-CV", "inside each recording, StratifiedGroupKFold grouped by block: "
        "n_splits = min(4, #Easy blocks, #High blocks) - 4 folds for the 8-block tasks (4 Easy / 4 High), "
        "3 for the 6-block colour. Each fold trains on whole blocks and tests on the held-out whole "
        "blocks; the recording's score is the mean over its folds; reported over all 96 recordings.")
    sub("7.3", "Cross-subject LOSO (leave-one-subject-out)", "within a task and a session (ses-a), train "
        "on the other subjects' recordings of that task and test the held-out subject's recording. "
        "12 subjects x 4 tasks = 48 folds.")
    sub("7.4", "Cross-task LOTO (leave-one-task-out)", "within a subject (ses-a), train on that subject's "
        "other tasks and test the held-out task. 4 tasks x 12 subjects = 48 folds.")
    sub("7.5", "Cross-session", "for each (subject, task) present in both sessions, train on one session "
        "and test the OTHER session of the same subject and task, in BOTH directions (a->b and b->a). "
        "2 directions x 48 (subject x task) = 96 folds. This isolates day-to-day transfer.")
    sub("7.6", "Feature sets", "every regime is run for EEG-only, physio-only and both, so the "
        "contribution of each modality is visible.")
    sub("7.7", "What this yields", "the leak-free headline numbers (block-level linear, baseline-corrected) "
        "are modest - within ~0.53, cross-subject ~0.55, cross-task ~0.53, cross-session ~0.55 - with EEG "
        "carrying essentially all the decodable signal and the load being low-dimensional (a single "
        "posterior-alpha feature rivals the full model). The pairwise recording-to-recording transfer "
        "matrices (section 51) show single-recording transfer is near chance with faint same-subject / "
        "same-task structure.")

    try:
        d.save(str(DOC))
        print("Appended section 52 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
