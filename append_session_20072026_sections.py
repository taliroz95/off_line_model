# -*- coding: utf-8 -*-
"""append_session_20072026_sections.py  -  document the 2026-07-16..21 session in analysis_summary.docx:
updates the top 'current pipeline scripts' list to the 15072026 clean-signal pipeline, and appends
Sections 92-95, each opening with a fully stand-alone guide-compliant 'Which steps...' provenance
paragraph (Steps 1-7, numbered sub-steps). Idempotent (removes its own 92-95 before re-adding); never
touches earlier sections. APPEND-ONLY / PermissionError-safe."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml.ns import qn

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
ISOVW = HERE / "_physio_isolated_vs_whole" / "whole_vs_isolated_summary.png"
EVFIG = HERE / "_physio_events_before_vs_after" / "events_nback_sub-005_ses-a.png"


def remove_from(doc, marker):
    body = doc.element.body; start = None
    for i, el in enumerate(list(body)):
        if el.tag == qn("w:p"):
            t = "".join(x.text or "" for x in el.findall(".//" + qn("w:t")))
            if t.strip().startswith(marker):
                start = i; break
    if start is None:
        return 0
    n = 0
    for el in list(body)[start:]:
        if el.tag == qn("w:sectPr"):
            continue
        body.remove(el); n += 1
    return n


def prov_open(doc):
    p = doc.add_paragraph(); r = p.add_run("Which steps lead me to the results that are shown in this section:")
    r.bold = True


def step(doc, header, subs):
    p = doc.add_paragraph(); r = p.add_run(header); r.bold = True; r.font.size = Pt(10.5)
    for lab, txt in subs:
        pp = doc.add_paragraph(style="List Paragraph")
        a = pp.add_run(lab); a.bold = True; a.font.size = Pt(9.5)
        b = pp.add_run(txt); b.font.size = Pt(9.5)


def shared_1_to_5(doc):
    step(doc, "Step 1 - Raw files", [
        ("1.1  Source: ", "BIDS-format EEG recordings (Subjects/bids_edf/sub-0XX/ses-Y/eeg/*_eeg.edf) at "
         "1200 Hz with 69 channels (64 EEG including the A1/A2 references, 2 ECG, 2 GSR, 1 Respiration) plus "
         "channels.tsv / events.tsv / eeg.json sidecars; the behavioural logs are Excel files in "
         "Subjects/results only/{a,b}/subj_NNN{a,b}_{task}_*.xlsx."),
        ("1.2  Dataset: ", "12 subjects (001-013, no 006) x 2 sessions (ses-a, ses-b) x 4 tasks (colour, "
         "n-back, rotation, switch) = 96 recordings."),
        ("1.3  Labels: ", "Easy/High load is fixed per block; block order E,H,H,E,E,H,H,E (early 6-block "
         "colour for subjects <=3 is E,H,H,E,E,H)."),
    ])
    step(doc, "Step 2 - Preprocessing  (preprocessing_15072026.py -> batch_preprocessed_data_15072026)", [
        ("2.1  Montage: ", "rename the g.tec FP* labels to Fp* and apply the standard_1020 montage."),
        ("2.2  Drop ear references: ", "remove A1/A2 (no scalp position; would corrupt an average reference)."),
        ("2.3  EEG filter: ", "a single MNE zero-phase FIR (Hamming) band-pass 0.5-40 Hz applied to EEG "
         "channels only, on the continuous timeline; the physiological channels are NOT put through this filter."),
        ("2.4  ECG channel: ", "keep the cleaner of ECG1/ECG2 by isoelectric-baseline R-peak SNR (R-peak "
         "height divided by the median standard deviation of the mid-diastole segment BETWEEN beats, which is "
         "unbiased by T/R-wave size), tie-broken to ECG1; ECG1 kept in 92/96."),
        ("2.5  GSR channel: ", "keep the usable of GSR1/GSR2 by a physiological amplitude band (p95-p5 range "
         "in 1e-7..1e-3 Siemens) AND onset-trimmed smoothness (5 s-lag autocorrelation >= 0.20 after dropping "
         "the first 45 s); GSR1 kept in 96/96. Seven recordings carry a recoverable per-session GSR gain "
         "error; four (the sub-003 ses-b family, a no-battery oscillation) are corrupt and have their GSR "
         "feature columns blanked."),
        ("2.6  GSR rescale (before cleaning): ", "the per-session GSR gain error is applied to the raw GSR "
         "BEFORE cleaning (sub-004b down ~1.1e-4 from an impossible ~2e-2 S railing; sub-012a up x3.06/x16.96/"
         "x6.26 for a real low-amplitude responder), so the stored clean GSR is correctly scaled; the same "
         "gain is applied to the resting baseline so baseline-correction stays consistent."),
        ("2.7  Physiology cleaning IN PREPROCESSING (neurokit2 v0.2.13, at 1200 Hz, zero-phase): ",
         "ECG -> nk.ecg_clean (0.5 Hz high-pass Butterworth order 5, then a 50 Hz powerline moving-average "
         "comb) -> ECG_clean; GSR -> nk.eda_clean (3 Hz low-pass Butterworth order 4) -> EDA_clean, then "
         "nk.eda_phasic (0.05 Hz Butterworth split) -> EDA_tonic + EDA_phasic; Respiration -> nk.rsp_process "
         "(khodadad2018: 0.05-3 Hz band-pass Butterworth order 2) -> RSP_clean + RSP_rate + RSP_amplitude; "
         "ocular ICs -> nk.eog_clean (0.25-7.5 Hz band-pass Butterworth order 6) -> EOG_vertical_clean + "
         "EOG_horizontal_clean. All cleaned continuous signals are ADDED to the FIF as new channels and the "
         "raw physio channels are KEPT alongside, so the preprocessed file is already analysis-ready."),
        ("2.8  Bad EEG channels: ", "detect with pyprep NoisyChannels and interpolate."),
        ("2.9  Reference: ", "average EEG reference across the clean channels."),
        ("2.10  ICA: ", "fit on the task data and exclude eye + cardiac components; the eye components are "
         "KEPT as EOG_vertical / EOG_horizontal channels - these are ICA-DERIVED ocular sources, not directly "
         "recorded EOG electrodes."),
        ("2.11  Baseline: ", "crop the resting segment to a separate baseline FIF, which receives the same "
         "physiology cleaning + GSR rescale as the task FIF."),
        ("2.12  Outputs: ", "per recording, a task FIF (_desc-preprocessed_eeg.fif) and a baseline FIF "
         "(_desc-baseline_eeg.fif), each carrying the 9 clean + the raw physio channels, plus an ICA file."),
    ])
    step(doc, "Step 3 - Windowing / segmentation", [
        ("3.1  Task windows: ", "one 8 s window per test stimulus (stimulus-locked); window_end = "
         "min(stimulus + 8 s, next block-boundary annotation, recording end), and a window is kept if at "
         "least 1 s remains (MIN_FEATURE_WINDOW_SEC = 1.0). Consecutive windows therefore OVERLAP when "
         "stimuli are < 8 s apart, and windows near a block end can be shorter than 8 s."),
        ("3.2  EEG downsample: ", "1200 -> 300 Hz before feature computation."),
        ("3.3  Spectral settings: ", "Welch PSD with a Hamming window - standard band powers on 0.5 s "
         "sub-segments (50% overlap); the 5 workload band powers on 2 s sub-segments (50% overlap)."),
        ("3.4  Baseline windows: ", "tile the resting baseline into 8 s windows at a 4 s step after dropping "
         "the first 3 s, then average them so the baseline reference is on the same 8 s length as the trials."),
    ])
    step(doc, "Step 4 - Feature extraction per 8 s window  (191 EEG + 22 physio; extract_eeg_15072026 / "
         "extract_physio_15072026)", [
        ("4.1  EEG per channel x62: ", "theta 4-8 Hz, alpha 8-13 Hz, beta 13-30 Hz power."),
        ("4.2  EEG workload x5: ", "frontal-midline theta (Fz/FCz/Cz), posterior alpha (Pz/P3/P4/POz/Oz/O1/"
         "O2), fronto-central low-beta 13-20 Hz (FC1/FCz/FC2/C1/Cz/C2), theta/alpha ratio, and the Pope "
         "engagement index beta/(alpha+theta)."),
        ("4.3  Physio x22: ", "ECG/HRV (mean/std RR, mean/std HR, RMSSD, pNN50), respiration (rate, rate SD, "
         "amplitude), GSR (mean/std/slope SCL, SCR count, mean SCR amplitude, SCR area, mean inter-SCR "
         "interval, phasic AUC), and ocular (blink count/rate/mean amplitude, HEOG std/range)."),
        ("4.4  Physio event computation: ", "R-peaks (nk.ecg_peaks, correct_artifacts=True), SCRs "
         "(nk.eda_peaks on EDA_phasic) and blinks (nk.eog_findpeaks) are detected ONCE over the whole-"
         "recording stored clean channels; each 8 s window then simply counts / slices the events and "
         "continuous values that fall inside it. Detection uses whole-recording context; the feature values "
         "are per-window."),
    ])
    step(doc, "Step 5 - Baseline correction", [
        ("5.1  Express vs rest: ", "each EEG power feature -> 10*log10(task_linear_power / mean-of-baseline-"
         "windows_linear_power) in dB (the baseline windows are averaged in LINEAR units, then logged - not "
         "averaged in dB); ratios/index and all physio -> subtraction (task - mean baseline). This removes "
         "the per-subject/per-session offset at the source."),
        ("5.2  Output: ", "one CSV per recording in features_eeg_15072026 and features_physio_15072026."),
    ])


def main():
    doc = Document(str(DOC))

    # --- update the top 'current pipeline scripts' list to 15072026 ---
    repl = {
        "preprocessing_10072026.py": "preprocessing_15072026.py  ->  batch_preprocessed_data_15072026   "
        "(raw EDF -> preprocessed FIFs; GSR1 + cleaner-ECG selection, GSR gain rescaled BEFORE cleaning; "
        "physiology now CLEANED IN PREPROCESSING with neurokit2 and stored as clean channels ECG_clean, "
        "EDA_clean/tonic/phasic, RSP_clean/rate/amplitude, EOG_*_clean, raw physio kept alongside)",
        "extract_eeg_10072026.py": "extract_eeg_15072026.py  ->  features_eeg_15072026   (191 EEG features, "
        "MNE Welch; reads batch_preprocessed_data_15072026)",
        "extract_physio_10072026.py": "extract_physio_15072026.py  ->  features_physio_15072026   (22 physio "
        "features; READS the pre-cleaned channels and only detects events + slices per window - no re-"
        "cleaning, no double-filtering; rescale/mask already applied in preprocessing)",
        "generalization_10072026.py": "generalization_15072026.py   (reads features_eeg_15072026 + "
        "features_physio_15072026; baseline-corrected features, pooled linear/RBF SVM, train-only scaling)",
    }
    for p in doc.paragraphs[:8]:
        for old, new in repl.items():
            if p.text.strip().startswith(old):
                for r in p.runs:
                    r.text = ""
                p.runs[0].text = new if p.runs else None
                if not p.runs:
                    p.add_run(new)

    for m in ("92.", "93.", "94.", "95."):
        remove_from(doc, m)

    # ===================== 92 =====================
    doc.add_heading("92. Clean-signal pipeline (15072026): physiology cleaned in preprocessing, verified "
                    "identical", level=1)
    prov_open(doc); shared_1_to_5(doc)
    step(doc, "Step 6 - This section's processing - relocating the physiology cleaning", [
        ("6.1  The change: ", "the neurokit2 cleaning + decomposition (ECG/EDA/RSP/EOG) was moved OUT of the "
         "feature extractor and INTO preprocessing, and the cleaned continuous signals were written into the "
         "FIF as new channels (raw physio kept). The extractor now reads those stored clean channels and "
         "performs only event detection + per-window slicing, with no re-cleaning - so a signal is never "
         "filtered twice."),
        ("6.2  Why: ", "the PI requires the preprocessing output to be already-clean, analysis-ready "
         "multimodal data so downstream analyses can consume the FIF directly."),
        ("6.3  Correctness (verified on all 96 recordings): ", "because it is the same cleaning relocated, "
         "the features are numerically identical - EEG features are BIT-IDENTICAL to the previous pipeline "
         "(max difference 0.000), physio features match to single-precision FIF storage (median per-"
         "recording max-relative difference 7e-7; single worst case 2e-3 on one SCR-latency value from a "
         "1-sample peak shift), and the decode headline is unchanged: within-recording block-CV 0.552 "
         "(n-back 0.672, colour 0.591, switch 0.501, rotation 0.444); block-level LOSO 0.587/0.581 (linear/"
         "rbf), LOTO 0.532/0.527, cross-session 0.567/0.510."),
        ("6.4  Cost: ", "the extractor now runs in about 3 minutes because it only reads + slices; the full "
         "re-run (preprocess 96 + baselines, re-extract, re-generalise) completed cleanly, writing only to "
         "fresh _15072026 folders (nothing from the 10072026 pipeline was overwritten)."),
    ])

    # ===================== 93 =====================
    doc.add_heading("93. Whole-recording vs isolated-8s physiology detection (why detection must precede "
                    "windowing)", level=1)
    prov_open(doc); shared_1_to_5(doc)
    step(doc, "Step 6 - This section's processing - two ways to compute per-window physiology", [
        ("6.1  The comparison: ", "for all 96 recordings, physiological features were computed on the same "
         "block-tiled 8 s windows in two ways - (A) WHOLE-RECORDING then slice: clean/decompose/detect once "
         "over the whole recording and read off the events falling in each window (the pipeline's method); "
         "(B) ISOLATED 8 s: re-run the neurokit2 cleaning, EDA phasic/tonic decomposition, and event "
         "detection independently inside each isolated 8 s window (a proposal that was evaluated and "
         "REJECTED)."),
        ("6.2  Feature-level result: ", "respiration is unusable isolated - nk.rsp_process fails on 8 s in "
         "99.6% of windows, and the ~0.4% that return give ~70 breaths/min versus the real ~15.6; GSR SCR is "
         "corrupted - the isolated method reports ~15x more SCRs (mean 3.9 vs 0.27 per window) that ANTI-"
         "correlate with the true counts (r = -0.23); ECG/HRV mostly survives because ~10 beats fit in 8 s "
         "(HR r = 0.996, pNN50 r = 0.96, RMSSD r = 0.80, inflated)."),
        ("6.3  Why the SCRs are spurious (the mechanism): ", "nk.eda_peaks keeps a peak only if its height "
         "is at least 10% of the MAXIMUM phasic peak IN ITS SCOPE (amplitude_min = 0.1 is RELATIVE). Over the "
         "whole recording the threshold is anchored to genuine SCRs (~5e-7), so a quiet stretch correctly "
         "yields 0 SCRs; inside an isolated quiet 8 s window the maximum is only noise (~6e-9, 10-90x below a "
         "real SCR), so the threshold collapses and the largest noise wiggle is flagged as an SCR. The "
         "isolated detections are therefore noise-level, plus some phasic edge-ramp artifacts at window "
         "seams. This is the same reason a quiet 40 s n-back stretch shows 0 real SCRs (the recording has 27 "
         "genuine SCRs elsewhere, ~2.4/min)."),
    ])
    step(doc, "Step 7 - Decoding, splits & folds", [
        ("7.1  Feature set: ", "physiology only (ECG/HRV, GSR SCR/phasic, respiration; EOG excluded)."),
        ("7.2  Test: ", "within-recording Easy/High decode - train on the first half of the blocks, test on "
         "the second half, StandardScaler fit on the training rows only, LinearSVC (C=1), balanced accuracy, "
         "averaged over all 96 recordings."),
        ("7.3  Result: ", "the isolated-8s features decode WORSE in every task - overall 0.555 -> 0.537, "
         "with the biggest drop for n-back (0.611 -> 0.565), the task where physiology carries the most load "
         "signal. Conclusion: whole-recording detection then per-window slicing (the pipeline) is correct; "
         "per-8s physiology detection is a regression, most severely for respiration and GSR."),
    ])
    if ISOVW.exists():
        doc.add_picture(str(ISOVW), width=Inches(6.5))
    if EVFIG.exists():
        doc.add_paragraph("Events detected before window extraction (green, whole recording) vs after "
                          "(red, isolated 8 s): ECG matches; EDA manufactures noise SCRs at every seam; "
                          "respiration collapses (n-back sub-005).").italic = True
        doc.add_picture(str(EVFIG), width=Inches(6.5))

    # ===================== 94 =====================
    doc.add_heading("94. Task-window construction, and the effect of an exact-8s validity rule", level=1)
    prov_open(doc); shared_1_to_5(doc)
    step(doc, "Step 6 - This section's processing - windowing facts and the exact-8s audit", [
        ("6.1  Windowing facts (audited in the four main scripts): ", "extract_eeg_15072026 and "
         "extract_physio_15072026 build exactly ONE 8 s window per test stimulus, with window_end = "
         "min(stimulus + 8 s, next block-boundary annotation, recording end) and validity if at least 1 s "
         "remains - so the windows are stimulus-locked, OVERLAPPING, and can be partial (1-8 s) near a block "
         "end. 'Next boundary' is a task-block join (an MNE 'BAD boundary'/'EDGE boundary' annotation), NOT "
         "the next stimulus. The non-overlapping fixed-grid tiling exists only in the separate window-sweep "
         "experiment script, not in these extractors; preprocessing_15072026 creates block INTERVALS (not "
         "8 s feature windows); generalization_15072026 creates NO windows (it reads the feature CSV rows)."),
        ("6.2  Validity audit (read-only, on the existing FIFs): ", "changing task-window validity from "
         "'duration >= 1 s' to 'duration == 8 s (within one sample)' removes 2,026 of 20,688 task windows "
         "(9.8%). No window is currently shorter than 1 s, so the 1 s floor removes nothing; the exact-8s "
         "rule is the only binding constraint. The removed windows are the block tails - 86% capped by a "
         "block-boundary join, 14% by the end of the recording."),
        ("6.3  Task-dependence: ", "the exact-8s rule removes a task-dependent proportion (chi-square = "
         "176.6, p = 4.9e-38): rotation 13.2% and switch 12.4% lose about twice as many as colour 6.3% and "
         "n-back 7.5%, driven by shorter blocks / fewer trials per block / longer inter-stimulus spacing "
         "(more of each block falls within 8 s of its end)."),
        ("6.4  Balance: ", "it introduces a small but significant Easy/High imbalance (10.4% of Easy vs 9.2% "
         "of High windows excluded, p = 0.003 - it removes slightly more Easy windows), while being balanced "
         "across block position (9.8% early vs 9.8% late, p = 0.97) and session (9.6% ses-a vs 10.0% ses-b, "
         "p = 0.29). Audit saved in _window_validity_audit_20072026 (per-window CSV, per-block CSV, summary)."),
    ])

    # ===================== 95 =====================
    doc.add_heading("95. Single-feature n-back load decoding: the P3b versus the five tonic EEG markers",
                    level=1)
    prov_open(doc); shared_1_to_5(doc)
    step(doc, "Step 6 - This section's processing - a target-locked P3b and single-feature decoding", [
        ("6.1  The P3b: ", "for each n-back recording, the centro-parietal (Pz/CPz/CP1/CP2/P1/P2) stimulus-"
         "locked ERP was averaged over 300-500 ms (baseline -200..0 ms) on the TARGET (2-back match, "
         "keypress) trials of each block, giving one P3b amplitude per block; an all-trial version was also "
         "computed."),
        ("6.2  The comparison: ", "the P3b and each of the five tonic workload EEG features were fed ALONE "
         "into the decoder at BLOCK level (each block = one sample). Block level was required because a P3b "
         "needs many target epochs averaged; it cannot be estimated in an 8 s window (~1-2 targets)."),
    ])
    step(doc, "Step 7 - Decoding, splits & folds", [
        ("7.1  Test: ", "within-recording, block-level, single feature -> StandardScaler + LinearSVC (C=1), "
         "4-fold StratifiedKFold on the 8 blocks; balanced accuracy averaged over the 24 n-back recordings; "
         "AUC and Cohen's dz reported as robust companions."),
        ("7.2  Result: ", "the tonic band-power markers beat the P3b. Fronto-central low-beta is the "
         "strongest single feature (0.776 balanced accuracy, AUC 0.888, dz -2.18 - low-beta drops sharply "
         "under load), then posterior alpha (0.740). The P3b is middling and, notably, the all-trial "
         "centro-parietal amplitude (0.667) beats the target-only P3b (0.594); frontal-midline theta is the "
         "weakest single n-back feature (0.521). Saved in _p3b_vs_tonic_nback.csv."),
    ])

    try:
        doc.save(str(DOC))
        print("appended Sections 92-95 and updated the top script list")
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
