"""prov.py

Shared builders for the STAND-ALONE opening provenance paragraph required of every new section
(section_opening_paragraph_guide.docx): the bold "Which steps lead me..." line followed by numbered
Steps 1-5 (raw files -> preprocessing -> windowing -> features by type -> baseline). Each new section
imports this, emits Steps 1-5, then writes its own Step 6 (this section's processing) and Step 7
(splits/folds). The TEXT is fully written out in every section (no cross-references); only the
code is shared. Also provides the doc helpers (stephead/sub/table/cap/img). NON-DESTRUCTIVE.
"""
from pathlib import Path
from docx.shared import Pt, Inches

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")


def opening(d):
    p = d.add_paragraph()
    p.add_run("Which steps lead me to the results that are shown in this section:").bold = True


def stephead(d, n, t):
    p = d.add_paragraph(); p.add_run(f"Step {n} - {t}").bold = True


def sub(d, num, title, text):
    p = d.add_paragraph(); p.add_run(f"{num}  ").bold = True
    if title:
        p.add_run(f"{title}: ").bold = True
    p.add_run(text); p.paragraph_format.left_indent = Pt(20)


def table(d, h, rows):
    t = d.add_table(rows=1, cols=len(h)); t.style = "Light Grid Accent 1"
    for i, x in enumerate(h):
        t.rows[0].cells[i].text = str(x)
    for r in rows:
        c = t.add_row().cells
        for i, v in enumerate(r):
            c[i].text = str(v)


def cap(d, s):
    p = d.add_paragraph(s); p.runs[0].font.size = Pt(9); p.runs[0].italic = True


def img(d, name, w=6.4):
    fp = HERE / name
    if fp.exists():
        d.add_picture(str(fp), width=Inches(w))


def raw(d):
    stephead(d, 1, "Raw files")
    sub(d, "1.1", "Source", "BIDS-format recordings (Subjects/bids_edf/sub-0XX/ses-Y/eeg/*_eeg.edf) at "
        "1200 Hz with 69 channels - 64 EEG (including the A1/A2 ear references), 2 ECG, 2 GSR, 1 "
        "Respiration - plus their channels.tsv / events.tsv sidecars.")
    sub(d, "1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions (ses-a, ses-b) x 4 tasks "
        "(color, n-back, rotation, switch) = 96 recordings.")
    sub(d, "1.3", "Labels", "Easy/High cognitive load is fixed per block; the block order is "
        "E,H,H,E,E,H,H,E, so Easy and High blocks each average block-position 4.5 - load is therefore "
        "orthogonal to a linear within-session trend by design.")


def preprocessing(d):
    stephead(d, 2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub(d, "2.1", "Montage", "rename the g.tec 'FP*' labels to 'Fp*' and apply the standard_1020 montage.")
    sub(d, "2.2", "Drop ear references", "remove A1/A2 - they have no scalp position and would corrupt "
        "an average reference (62 EEG remain).")
    sub(d, "2.3", "EEG filtering", "a zero-phase FIR filter with a Hamming window, band-pass 0.5-40 Hz, "
        "applied to the EEG ONLY. The physiological channels (ECG/GSR/Respiration) are left UNFILTERED "
        "here so that neurokit2 can apply each signal's own signal-specific cleaning at feature "
        "extraction.")
    sub(d, "2.4", "ECG channel choice", "the raw has two ECG channels; keep the higher-quality one, "
        "scored by a neurokit2 quality metric (nk.ecg_clean followed by the mean of nk.ecg_quality).")
    sub(d, "2.5", "GSR channel choice", "the raw has two GSR channels; keep the higher-quality one, "
        "scored with neurokit2 (nk.eda_clean + eda_phasic + eda_peaks, i.e. a plausible SCR count), "
        "since neurokit2 has no single EDA quality index.")
    sub(d, "2.6", "Bad EEG channels", "detect with pyprep (NoisyChannels: NaN/flat, deviation, "
        "correlation) and interpolate them.")
    sub(d, "2.7", "Reference", "apply an average EEG reference across the clean channels.")
    sub(d, "2.8", "ICA artifact removal", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed, "
        "task-only copy (number of components = the PCA dimensions explaining 99% of EEG variance), "
        "apply it back to the full data, and exclude components matching ECG, eye and muscle templates.")
    sub(d, "2.9", "Ocular signals kept", "the top vertical (VEOG) and horizontal (HEOG) ocular ICA "
        "components are, BEFORE they are removed from the EEG, captured as their own channels "
        "EOG_vertical / EOG_horizontal (type 'eog') so ocular features can be measured; the EEG itself "
        "is still cleaned of these components.")
    sub(d, "2.10", "ECG R-peaks", "detect and correct with neurokit2 nk.ecg_peaks "
        "(correct_artifacts=True, the Kubios method).")
    sub(d, "2.11", "Resting baseline", "a task-free resting segment is saved as a separate baseline FIF "
        "per recording (used as the reference in Step 5).")


def windowing(d, levels="both the block level and the 8-second trial level"):
    stephead(d, 3, "Windowing / segmentation")
    sub(d, "3.1", "Trials", "locate the 'stimulus' annotations in the task FIF and skip the training "
        "stimuli.")
    sub(d, "3.2", "Trial epoch", "an 8-second window starting at each real-trial stimulus - the unit on "
        "which all features are computed.")
    sub(d, "3.3", "Downsample", "EEG is downsampled 1200 -> 300 Hz before the spectral features (they "
        "only need frequencies up to ~30 Hz).")
    sub(d, "3.4", "Spectral settings", "band powers use a Welch PSD with a Hamming window (0.5 s "
        "sub-segments for the per-channel powers, 2 s for the workload aggregates, 50% overlap).")
    sub(d, "3.5", "Physio rate", "the physiological features are computed at the full FIF sampling rate "
        "(not downsampled).")
    sub(d, "3.6", "Levels analysed", f"this section reports {levels}; at the block level the trials of a "
        "block are averaged into ONE block-level feature vector (about 8 blocks per recording), which "
        "cancels single-trial noise.")
    sub(d, "3.7", "Baseline windowing", "the resting baseline is tiled into 8 s windows at a 4 s step "
        "(first 3 s dropped) and averaged, so the reference is on the same 8 s window length as the "
        "trials.")


def features(d):
    stephead(d, 4, "Feature extraction per 8 s window  (191 EEG + 22 physio)")
    sub(d, "4.1", "EEG per-channel band powers (186 = 3 x 62)", "theta 4-8 Hz (slow rhythm, rises with "
        "load/drowsiness), alpha 8-13 Hz (posterior alpha falls under load/attention), beta 13-30 Hz "
        "(faster activity, alertness/motor); each expressed in dB relative to rest.")
    sub(d, "4.2", "EEG workload aggregates (5)", "frontal-midline theta over Fz/FCz/Cz; posterior alpha "
        "over Pz/P3/P4/POz/Oz/O1/O2; fronto-central low-beta 13-20 Hz over FC1/FCz/FC2/C1/Cz/C2; "
        "theta/alpha ratio (linear); Pope engagement index beta/(alpha+theta) over Cz/Pz/P3/P4/POz "
        "(linear).")
    sub(d, "4.3", "Physio ECG (6)", "mean and SD of the RR interval, mean and SD of heart rate, and HRV "
        "RMSSD and pNN50 - all from the Kubios-corrected R-peaks (100% neurokit2).")
    sub(d, "4.4", "Physio respiration (3)", "breathing rate per minute, respiration amplitude, and "
        "breathing-rate variability.")
    sub(d, "4.5", "Physio GSR (8)", "mean / SD / slope of the skin-conductance level, SCR count, mean "
        "SCR amplitude, mean SCR latency, SCR area and SCR area-under-curve (neurokit2 "
        "eda_phasic / eda_peaks).")
    sub(d, "4.6", "Ocular EOG (5)", "blink count, blink rate, mean blink amplitude, and the horizontal-"
        "EOG SD and range, from the kept EOG channels.")


def baseline(d):
    stephead(d, 5, "Baseline correction")
    sub(d, "5.1", "Express vs rest", "each power feature as 10*log10(trial / rest) in decibels, and the "
        "ratio/index and all physio features by subtraction (trial - rest); this removes the "
        "per-subject / per-session offset at the source.")
    sub(d, "5.2", "Output", "one CSV per recording in features_eeg_25062026 / features_physio_25062026, "
        "with meta columns (subject, session, task, label, block, condition, y) followed by the "
        "feature columns.")
