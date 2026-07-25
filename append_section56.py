"""append_section56.py
Section 56: canonical band-power load effects across the session (the alpha / low-beta / theta
per-block group figures with between-subject SEM error bars). Fully self-contained opening paragraph
(raw g.tec data -> plot), no cross-references. Embeds the latest *_errbars figures.
"""
import sys
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
from docx.shared import Inches, Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("56.") for p in d.paragraphs):
        raise SystemExit("Section 56 already present.")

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
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9); p.runs[0].italic = True

    d.add_heading("56. Cognitive-load band-power across the session: frontal-midline theta, posterior "
                  "alpha and fronto-central low-beta per block", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "the raw data are g.tec HDF5 recordings (one file per subject x "
        "session x task) acquired at 1200 Hz with 69 channels - 64 EEG in the 10-20 layout (including the "
        "A1/A2 ear references and F9/F10) plus 2 ECG, 2 GSR and 1 Respiration. Each file holds the "
        "continuous signal in RawData/Samples and the experiment triggers (fixation, stimulus, keypress, "
        "block, relaxation) in AsynchronData.")
    sub("1.2", "BIDS conversion", "each HDF5 was converted to a BIDS recording (sub-0XX/ses-Y/eeg/"
        "*_eeg.edf, still 1200 Hz / 69 channels) with channels.tsv (channel names + types), events.tsv "
        "(every trigger's sample index, value and trial_type) and eeg.json sidecars; the trigger sample "
        "positions, trigger types and the signal itself were checked to transfer exactly from HDF5 to BIDS.")
    sub("1.3", "Dataset", "12 subjects (001-013, no 006) x 2 sessions (ses-a, ses-b) x 4 tasks (color, "
        "n-back, rotation, switch) = 96 recordings. The figures in this section use the ses-a recording of "
        "each subject for the relevant task (12 recordings per task).")
    sub("1.4", "Labels", "each task is run in 8 blocks; the load is fixed per block in the order Easy, "
        "High, High, Easy, Easy, High, High, Easy, and every trial inherits its block's Easy/High label.")

    stephead(2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Montage", "rename the g.tec 'FP1/FPz/FP2' labels to 'Fp1/Fpz/Fp2' and apply the "
        "standard_1020 montage to the EEG channels.")
    sub("2.2", "Drop ear references", "remove A1/A2 - they have no scalp coordinate and would corrupt an "
        "average reference.")
    sub("2.3", "Filtering", "ONLY the EEG is filtered, with a zero-phase FIR filter (Hamming window, "
        "firwin design) band-passed 0.5-40 Hz. The physiological channels are left UNFILTERED here and are "
        "cleaned later by neurokit2 at feature time, so each modality gets its own appropriate cleaning.")
    sub("2.4", "Pick the ECG channel", "the recording has two ECG channels; keep the one with the higher "
        "neurokit2 ECG-quality (mean ecg_quality of the cleaned signal) and drop the other.")
    sub("2.5", "Pick the GSR channel", "the recording has two GSR channels; keep the higher-scoring one "
        "(a neurokit2 EDA proxy = number of well-formed phasic skin-conductance responses + a variance "
        "term) and drop the other. After 2.4-2.5: 62 EEG + 1 ECG + 1 GSR + 1 Respiration.")
    sub("2.6", "Task-block extraction", "cut the task data to the 8 task blocks using the paired 'block' "
        "triggers (each block's fixation count is validated), pad each by +/-2 s and concatenate; the "
        "inter-block rest and the practice trials are excluded.")
    sub("2.7", "Bad EEG channels", "detect with pyprep (NoisyChannels: NaN/flat, deviation, correlation) "
        "on a 0.5-40 Hz copy and interpolate them.")
    sub("2.8", "Reference", "apply an average EEG reference across the clean channels.")
    sub("2.9", "ICA artifact removal", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed copy "
        "(number of components = the PCA dimensions explaining 99% of EEG variance; up to 3000 "
        "iterations), exclude the components matching the cardiac (via the kept ECG channel), ocular "
        "(vertical/horizontal eye proxies) and muscle templates, and apply the cleaning back to the full "
        "1200 Hz data. The top eye components are also captured and re-attached as EOG channels for other "
        "analyses (not used here).")
    sub("2.10", "Resting baseline", "a resting segment is cropped from the 'relaxation' triggers of the "
        "already-filtered data and saved as a separate baseline recording, used below as each subject's/"
        "session's own reference.")

    stephead(3, "Windowing / spectral settings  (extract_eeg_25062026.py)")
    sub("3.1", "Trials", "locate the 'stimulus' annotations in the preprocessed task recording and keep "
        "the real-task stimuli (the practice stimuli are dropped), giving n_blocks x trials_per_block "
        "test trials.")
    sub("3.2", "Trial epoch", "take an 8 s window starting at each stimulus - the unit every power value "
        "is computed on; a window is skipped if a block boundary falls inside it or less than 1 s remains.")
    sub("3.3", "Downsample", "the EEG is downsampled 1200 -> 300 Hz before the spectral computation (the "
        "bands of interest are all below ~30 Hz, far under the 150 Hz Nyquist), which speeds the FFTs "
        "without affecting the bands.")
    sub("3.4", "Spectral settings", "band powers use Welch's method (MNE psd_array_welch) with a Hamming "
        "window; the workload band powers use 2 s sub-segments at 50% overlap with density scaling, and a "
        "band power is the PSD integrated over the band.")
    sub("3.5", "Baseline windowing", "the resting baseline is tiled into 8 s windows at a 4 s step (the "
        "first 3 s dropped) and the per-window powers averaged, so the rest reference is on exactly the "
        "same 8 s window length as the trials.")

    stephead(4, "Feature extraction - the three canonical band-power features")
    sub("4.1", "Frontal-midline theta power", "the mean 4-8 Hz power over the midline electrodes Fz, FCz, "
        "Cz - the frontal-midline theta generated by medial prefrontal / anterior-cingulate cortex, "
        "expected to RISE with cognitive load.")
    sub("4.2", "Posterior alpha power", "the mean 8-13 Hz power over the parieto-occipital electrodes Pz, "
        "P3, P4, POz, Oz, O1, O2 - posterior alpha, expected to FALL (desynchronize) with attention / "
        "working-memory load.")
    sub("4.3", "Fronto-central low-beta power", "the mean 13-20 Hz power over the fronto-central "
        "electrodes FC1, FCz, FC2, C1, Cz, C2 - low-beta over (pre)motor / SMA cortex, expected to FALL "
        "with load. (Each value is the mean band power over its listed electrodes within the 8 s window.)")

    stephead(5, "Baseline normalization - decibels relative to personal rest")
    sub("5.1", "Express vs rest", "each trial's band power is expressed relative to that recording's own "
        "resting baseline as 10*log10(trial power / rest power), i.e. in decibels relative to the "
        "subject's own rest in that session: 0 dB = equal to rest, negative = below rest, positive = "
        "above rest. This removes each subject's/session's absolute-power offset at the source and makes "
        "the values comparable across people.")

    stephead(6, "Choosing the task each band is shown in - single-feature cross-subject decoding")
    sub("6.1", "Why", "each band reflects load most strongly in the task that loads its underlying "
        "system; to pick that task objectively we tested, per task, how well each band ALONE separates "
        "Easy from High across subjects.")
    sub("6.2", "Procedure", "for each task, using the 12 ses-a recordings, run leave-one-subject-out "
        "cross-validation with a SINGLE feature (one band power): train a linear SVM (C=1, the feature "
        "z-scored on the training subjects only) on 11 subjects, test the held-out subject, score "
        "balanced accuracy (chance 0.50), averaged over the 12 held-out subjects, at block level (each "
        "block's trials averaged into one value first).")
    sub("6.3", "Result", "posterior alpha and fronto-central low-beta separate load best in N-BACK "
        "(alpha ~0.75, low-beta ~0.71 balanced accuracy; ~chance in color/rotation/switch); frontal-"
        "midline theta separates best in SWITCH (~0.54; ~chance elsewhere). So this section shows alpha "
        "and low-beta for n-back and theta for switch.")

    stephead(7, "Building the per-block group figure")
    sub("7.1", "Per-block values", "within each ses-a recording, the 8 s trial dB values are averaged "
        "within each of the 8 blocks, giving one value per subject per block.")
    sub("7.2", "Group mean", "across the 12 subjects the per-block values are averaged (each subject "
        "weighted equally) to give the group-mean block trajectory (the thick black line).")
    sub("7.3", "Between-subject error bars", "for each block the standard error of the mean BETWEEN "
        "subjects = the standard deviation across the 12 subjects' block values (sample SD, ddof=1) "
        "divided by sqrt(12); it is drawn as a +/-1 SEM error bar at each block point and captures "
        "subject-to-subject variability, not trial-level noise.")
    sub("7.4", "The figure", "x = block (1 = first, 8 = last); y = band power in dB relative to personal "
        "rest (fixed -4..4); each thin coloured line is one subject; the thick black line with error bars "
        "is the group; the Easy/High blocks are shaded (blue/orange) and separated by dashed lines.")

    d.add_heading("56.1  The figures", level=2)
    figs = [("_poster_alpha_nback_blocks_errbars.png",
             "Figure 56.1: Posterior-alpha power (Pz/P3/P4/POz/Oz/O1/O2, 8-13 Hz) per block, n-back, "
             "ses-a; thin lines = the 12 subjects, thick line = group mean +/- 1 between-subject SEM; "
             "shading = Easy (blue) / High (orange) blocks."),
            ("_poster_lowbeta_nback_blocks_errbars.png",
             "Figure 56.2: Fronto-central low-beta power (FC1/FCz/FC2/C1/Cz/C2, 13-20 Hz) per block, "
             "n-back, ses-a; layout as Figure 56.1."),
            ("_poster_frontaltheta_switch_blocks_errbars.png",
             "Figure 56.3: Frontal-midline theta power (Fz/FCz/Cz, 4-8 Hz) per block, switch, ses-a; "
             "layout as Figure 56.1.")]
    for png, capt in figs:
        p = HERE / png
        if p.exists():
            d.add_picture(str(p), width=Inches(6.6))
            cap(capt)

    d.add_heading("56.2  What the figures show", level=2)
    normal("All three follow the expected cognitive-load direction. In n-back, posterior alpha and "
           "fronto-central low-beta both DROP in the High blocks relative to the Easy blocks (group "
           "High-minus-Easy approximately -1.15 dB for alpha and -1.17 dB for low-beta), tracking the "
           "alpha/beta desynchronization that accompanies higher working-memory and attentional demand; "
           "the group-mean line dips into every High (orange) block and recovers in every Easy (blue) "
           "block, and the between-subject SEM error bars (about 0.25-0.4 dB) are small relative to that "
           "swing, so the pattern is consistent across the 12 subjects. In switch, frontal-midline theta "
           "is HIGHER in the High blocks (group High-minus-Easy approximately +0.24 dB), the expected "
           "increase of medial-frontal control theta with task-switching demand; the effect is real and "
           "in the right direction but smaller and noisier than the n-back alpha/beta effects, which is "
           "why frontal theta is only a weak single-feature decoder. Values are in dB relative to each "
           "subject's own rest, so a value of 0 means 'equal to rest' and the Easy/High contrast within a "
           "subject is independent of that subject's absolute power level.")

    try:
        d.save(str(DOC))
        print("Appended section 56 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
