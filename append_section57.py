"""append_section57.py
Section 57: time-frequency spectrograms of the cognitive-load effect (frontal Fz and posterior POz).
Fully self-contained opening paragraph (raw g.tec data -> plot), no cross-references. Embeds the
latest *_rev3 spectrograms.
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
    if any(p.text.strip().startswith("57.") for p in d.paragraphs):
        raise SystemExit("Section 57 already present.")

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

    d.add_heading("57. Time-frequency spectrograms of the cognitive-load effect (single channel, single "
                  "recording)", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "the raw data are g.tec HDF5 recordings (one file per subject x "
        "session x task) acquired at 1200 Hz with 69 channels - 64 EEG in the 10-20 layout (including the "
        "A1/A2 ear references and F9/F10) plus 2 ECG, 2 GSR and 1 Respiration; the continuous signal is in "
        "RawData/Samples and the triggers (fixation, stimulus, keypress, block, relaxation) in "
        "AsynchronData.")
    sub("1.2", "BIDS conversion", "each HDF5 was converted to a BIDS recording (sub-0XX/ses-Y/eeg/"
        "*_eeg.edf, 1200 Hz, 69 channels) with channels.tsv, events.tsv (every trigger's sample, value "
        "and trial_type) and eeg.json; the triggers and signal transfer exactly from HDF5 to BIDS.")
    sub("1.3", "Dataset", "12 subjects (001-013, no 006) x 2 sessions x 4 tasks = 96 recordings. Each "
        "spectrogram in this section is a SINGLE recording (one subject, one session, one task), chosen "
        "as explained in Step 6.")
    sub("1.4", "Labels", "each task runs in 8 blocks; load is fixed per block in the order Easy, High, "
        "High, Easy, Easy, High, High, Easy.")

    stephead(2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Montage / ear refs", "rename 'FP*' to 'Fp*', apply the standard_1020 montage, and drop "
        "A1/A2 (no scalp coordinate).")
    sub("2.2", "Filtering", "ONLY the EEG is filtered - a zero-phase FIR filter (Hamming window) "
        "band-passed 0.5-40 Hz; physiology is left unfiltered (not used in this section).")
    sub("2.3", "Channel selection", "keep the better of the two ECG and the two GSR channels by neurokit2 "
        "quality (not used here). Result: 62 EEG + 1 ECG + 1 GSR + 1 Respiration.")
    sub("2.4", "Task-block extraction", "cut the task data to the 8 task blocks via the paired 'block' "
        "triggers (each block's fixation count validated), pad +/-2 s, and concatenate; inter-block rest "
        "and practice trials are excluded. The concatenated task recording stays at 1200 Hz.")
    sub("2.5", "Bad channels / reference", "detect bad EEG channels with pyprep (NaN/flat, deviation, "
        "correlation) and interpolate them, then apply an average EEG reference.")
    sub("2.6", "ICA artifact removal", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed copy "
        "(components = PCA dims explaining 99% of EEG variance, up to 3000 iterations), exclude cardiac "
        "(via the kept ECG), ocular and muscle components, and apply the cleaning back to the full 1200 Hz "
        "data; the cleaned task recording is what the spectrogram is computed on.")

    stephead(3, "The continuous single-channel signal")
    sub("3.1", "Pick one channel", "from the preprocessed task recording (the 8 blocks concatenated at "
        "1200 Hz) take a SINGLE channel and convert it to microvolts: Fz for the frontal spectrograms and "
        "POz for the posterior-alpha spectrogram.")
    sub("3.2", "No epoching", "unlike the band-power figures, the spectrogram is computed on the WHOLE "
        "continuous task recording (not 8 s epochs), so the time axis runs across all 8 blocks.")

    stephead(4, "Spectrogram computation")
    sub("4.1", "Method", "compute a time-frequency spectrogram of the channel with scipy.signal."
        "spectrogram: a Hann window of 2 s (2400 samples), 75% overlap (1.5 s step), density scaling - "
        "giving the power spectral density at each time bin and frequency.")
    sub("4.2", "To decibels", "convert the PSD to decibels as 10*log10(PSD) and display 0-35 Hz on the "
        "y-axis.")

    stephead(5, "Scaling (ABSOLUTE power, not rest-normalized)")
    sub("5.1", "Absolute", "these spectrograms show ABSOLUTE power (10*log10 of the PSD), NOT normalized "
        "to rest - so the colour shows the raw spectral structure of the recording itself (a strong "
        "posterior alpha band, the 1/f decline with frequency, etc.).")
    sub("5.2", "Common scale", "the colour scale is fixed -25 to +5 dB for all three spectrograms so they "
        "are directly comparable. Because the PSD is a density (microvolts^2 per Hz), the absolute dB "
        "values are negative; only the spatial/temporal PATTERN of power matters, not the absolute level.")

    stephead(6, "Annotations and choice of recording")
    sub("6.1", "Blocks", "the 8 blocks and their Easy/High labels are read from the stimulus annotations; "
        "block borders are drawn as black dashed vertical lines and each block is labelled easy/hard at "
        "the top.")
    sub("6.2", "Band frame", "a dark-grey rectangle frames the band of interest in each spectrogram: "
        "theta 4-8 Hz on Fz (switch), the alpha-to-lower-beta 8-22 Hz range on Fz (n-back), and posterior "
        "alpha 8-13 Hz on POz (n-back).")
    sub("6.3", "Direction check", "for each recording the mean power inside the framed band is compared "
        "between the High and Easy block time-bins, and the caption states whether the band power is "
        "'Increased' or 'Reduced' during the difficult blocks.")
    sub("6.4", "Which recording", "each spectrogram shows the recording where that band separates Easy "
        "from High most strongly across subjects (the best single-feature decoder of Step 6 in the "
        "band-power section): switch frontal-theta = sub-10 ses-a (Fz); n-back posterior alpha = sub-08 "
        "ses-a (POz); n-back frontal alpha-to-lower-beta = sub-03 ses-a (Fz). They are illustrative "
        "single-recording examples, not group averages.")

    d.add_heading("57.1  The spectrograms", level=2)
    figs = [("_spectrogram_POz_nback_sub-08_ses-a_rev3.png",
             "Figure 57.1: POz spectrogram, n-back, sub-08 ses-a (absolute power, dB; colour -25..5). "
             "Dark-grey frame = posterior alpha 8-13 Hz; black dashed lines = block borders; easy/hard "
             "labels at top. Alpha power is reduced in the High blocks."),
            ("_spectrogram_Fz_switch_sub-10_ses-a_rev3.png",
             "Figure 57.2: Fz spectrogram, switch, sub-10 ses-a (absolute power, dB; -25..5). Frame = "
             "theta 4-8 Hz. Theta power is increased in the High blocks."),
            ("_spectrogram_Fz_nback_sub-03_ses-a_rev3.png",
             "Figure 57.3: Fz spectrogram, n-back, sub-03 ses-a (absolute power, dB; -25..5). Frame = "
             "the alpha-to-lower-beta 8-22 Hz range. Power in that range is reduced in the High blocks.")]
    for png, capt in figs:
        p = HERE / png
        if p.exists():
            d.add_picture(str(p), width=Inches(6.2))
            cap(capt)

    d.add_heading("57.2  What the spectrograms show", level=2)
    normal("These are single-recording illustrations of the same effects the group band-power figures "
           "quantify, now resolved in time and frequency on one channel. On POz in n-back (Figure 57.1) "
           "the framed posterior-alpha band (8-13 Hz) is visibly warmer (more power) during the Easy "
           "blocks and cooler (less power) during the High blocks - the alpha desynchronization with "
           "working-memory load - which is why posterior alpha is the strongest single-feature load "
           "marker in n-back. On Fz in switch (Figure 57.2) the framed theta band (4-8 Hz) is slightly "
           "warmer during the High blocks, the medial-frontal control-theta increase with switching "
           "demand (a smaller, subtler effect than the alpha one). On Fz in n-back (Figure 57.3) the "
           "framed alpha-to-lower-beta range (8-22 Hz) is reduced during the High blocks. The colour is "
           "absolute power in decibels (negative because the PSD is a per-Hz density), so only the "
           "block-to-block change within each framed band should be read, not the absolute colour value; "
           "the black dashed lines mark the eight block boundaries and the easy/hard labels give each "
           "block's condition.")

    try:
        d.save(str(DOC))
        print("Appended section 57 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
