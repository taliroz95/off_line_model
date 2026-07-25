"""append_section27.py

Appends section 27 (resting-baseline window-length fix) to analysis_summary.docx
via python-docx. Does NOT re-run generate_summary_doc.py (which only builds 1-14).
Run once, after the windowed-baseline re-extraction completes.
"""
from pathlib import Path
import docx

DOC = Path(r"C:\Users\USER\PycharmProjects\off_line_model\analysis_summary.docx")

d = docx.Document(str(DOC))

# guard against double-append
if any(p.text.strip().startswith("27.") for p in d.paragraphs):
    raise SystemExit("Section 27 already present - not appending again.")

d.add_heading("27. Resting-baseline window-length fix (8 s windowed, overlapping)", level=1)

d.add_paragraph(
    "Problem. Every trial feature is computed over an 8 s window after the stimulus, "
    "but the resting-baseline feature vector used for baseline correction (sections 16, 26) "
    "was computed over the WHOLE ~30 s rest as a single window. For window-length-DEPENDENT "
    "(“extensive”) features this is a unit mismatch: an 8 s trial value was being expressed "
    "relative to a 30 s baseline value.",
    style="Normal",
)

d.add_paragraph("Intensive vs extensive features.", style="Normal")
p = d.add_paragraph(
    "Intensive features are window-length-independent (their expected value does not grow with "
    "window length): all EEG band powers and workload features (Welch power spectral density), "
    "ratios/indices, gsr_mean_SCL, ecg_mean_HR / mean_RR, resp rate, and mean amplitudes. These "
    "drove every headline result, so the conclusions (posterior-alpha and GSR-SCL load effects, the "
    "decoding numbers, the cross-session drift) are UNAFFECTED by this fix.",
    style="List Bullet",
)
d.add_paragraph(
    "Extensive / variance features scale with window length and WERE biased: gsr_SCR_count, "
    "gsr_SCR_area, gsr_std_SCL, gsr_slope_SCL, ecg_std_RR, ecg_std_HR. Their 8 s trial value was "
    "being compared to a ~30 s baseline value (empirically a roughly 2-2.7x mismatch).",
    style="List Bullet",
)

d.add_paragraph("Fix.", style="Normal")
d.add_paragraph(
    "The baseline is now computed at the SAME 8 s window length as the trials. The first 3 s of the "
    "rest are dropped (noisy onset / GSR orienting response); the remaining rest is tiled into 8 s "
    "windows at a 4 s step (50% overlap); the feature vector is computed per window and AVERAGED "
    "across windows to form the single baseline reference. Fallback: if fewer than one full 8 s "
    "window fits after the 3 s trim, the whole remaining segment is used as one window, so short / "
    "stimulus-clipped rests (section 18, some only ~20 s) still yield a baseline.",
    style="List Bullet",
)
d.add_paragraph(
    "Overlap is intentional. The baseline is a single AVERAGED reference, not a set of independent "
    "samples, so overlapping windows simply make the average more stable (which matters most for the "
    "short rests). Overlap does not bias any feature, including counts: each 8 s window still counts "
    "its own SCRs, and the mean is a per-8 s quantity, directly comparable to an 8 s trial.",
    style="List Bullet",
)

d.add_paragraph("Implementation.", style="Normal")
d.add_paragraph(
    "Changed only the REST feature-extraction copies (originals untouched): compute_baseline_eeg_features "
    "in extract_eeg_features_rest.py, and compute_baseline_physio_features in "
    "extract_physio_features_rest_ecgclean.py and extract_physio_features_rest.py. Each now builds a "
    "multi-row window table (build_baseline_windows) instead of a single [0, n_times] row, and averages "
    "the resulting per-window feature rows. For the Kubios-cleaned ECG path the corrected R-peaks falling "
    "inside each window are used automatically (per-window RR/HR), so the baseline HR/HRV is now also a "
    "per-8 s quantity.",
    style="List Bullet",
)

d.add_paragraph("Empirical check (example: sub-001 ses-a n-back, a 20.6 s clipped rest -> 3 windows).", style="Normal")
d.add_paragraph(
    "Intensive features barely move: posterior alpha 2.96 -> 3.10 dB-reference, frontal theta 3.51 -> 3.76, "
    "gsr_mean_SCL -5.17e-7 -> -4.81e-7 S, ecg_mean_HR 85.7 -> 86.9 bpm. Extensive features drop to the "
    "expected per-8 s scale: gsr_SCR_count 4 -> 2, gsr_SCR_area ratio 2.05x, gsr_std_SCL 2.18x, "
    "ecg_std_HR 1.29x. These are baseline-reference values; the trial side is unchanged, so the net effect "
    "is a corrected (no longer length-mismatched) baseline subtraction for the extensive features only.",
    style="List Bullet",
)

d.add_paragraph(
    "Re-extraction. All baseline-corrected REST features were re-extracted for BOTH sessions (12 subjects x "
    "2 sessions x 4 tasks = 96 EEG CSVs and 96 physio CSVs) from "
    "batch_preprocessed_data_rest_ecgclean_20062026_1, overwriting the canonical folders features_eeg_rest "
    "and features_physio_rest_ecgclean. The previous (pre-fix, whole-rest-baseline) extraction was preserved "
    "as features_eeg_rest_prewindowfix and features_physio_rest_ecgclean_prewindowfix for comparison. "
    "Because the headline results depend only on intensive features, no headline number changes; this is a "
    "correctness fix for the extensive GSR/ECG variability features.",
    style="Normal",
)

d.save(str(DOC))
print("Appended section 27 to", DOC.name)
