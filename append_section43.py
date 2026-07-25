"""append_section43.py

Section 43: feature-by-feature comparison of the PREVIOUS vs CURRENT extraction
(EEG + physio) - what each feature is, how it was computed then vs now, and how the
underlying library functions work behind the scenes. Opens with the mandatory numbered
"which steps lead me to the results" provenance paragraph.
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
    if any(p.text.strip().startswith("43.") for p in d.paragraphs):
        raise SystemExit("Section 43 already present.")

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

    def table(headers, rows, widths=None):
        t = d.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
        for i, h in enumerate(headers):
            t.rows[0].cells[i].text = h
        for row in rows:
            c = t.add_row().cells
            for i, v in enumerate(row):
                c[i].text = str(v)
        return t

    d.add_heading("43. Feature-by-feature comparison: previous vs current extraction "
                  "(EEG + physiology)", level=1)
    bold("Which steps lead me to the results that are shown in this section:")
    stephead(1, "Sources compared")
    sub("1.1", "Previous extractors", "extract_eeg_features_rest.py (EEG; scipy.signal.welch) and "
        "extract_physio_features_rest_ecgclean.py (physio; MNE qrs_detector + Kubios sidecar R-peaks, "
        "scipy filters/peaks). These produced features_eeg_rest / features_physio_rest_ecgclean (sections "
        "27-41).")
    sub("1.2", "Current extractors", "extract_eeg_25062026.py (EEG; mne.time_frequency.psd_array_welch) "
        "and extract_physio_25062026.py (physio; 100% neurokit2 0.2.13). These produce "
        "features_eeg_25062026 / features_physio_25062026 used in section 42.")
    stephead(2, "How the comparison was built")
    sub("2.1", "Feature lists", "read both extractor versions and listed every output column, its band/"
        "definition, and the exact function call that computes it.")
    sub("2.2", "Library internals", "introspected the installed libraries (neurokit2 0.2.13, MNE, scipy) "
        "to record what each function actually does (default method, filter type and cutoffs).")
    sub("2.3", "Numeric checks", "verified on real data that scipy.welch and mne.psd_array_welch give "
        "identical EEG band powers (0.00% difference), so the EEG change is backend-only; and that the "
        "two ECG-channel selectors disagree on 70/96 recordings, which is why the cleaned EEG (and thus "
        "the EEG feature values) shift very slightly even though the EEG feature DEFINITIONS are "
        "unchanged.")

    # ---- 43.1 dropped? ----
    d.add_heading("43.1  Were any features dropped?", level=2)
    normal("No INFORMATIVE feature was dropped: EEG keeps the identical 191-feature set (same names, "
           "same bands; only the PSD backend changed), and physiology keeps all 13 previous names and "
           "ADDS 9 informative ones (=> 22). A pooled duplicate check over all 215 features x 20,688 "
           "trial-rows (section 43.5) found exactly two EXACT-DUPLICATE columns - ecg_HRV_SDNN (identical "
           "to 1000 x ecg_std_RR) and gsr_SCR_amplitude_canonical (identical to gsr_mean_SCR_amplitude) - "
           "which were REMOVED, leaving 22 unique physio features; EEG had no duplicates and no constant "
           "columns. One honest caveat remains: several physio features were REDEFINED - same column "
           "name, different algorithm - most importantly the GSR/SCR family and respiration. Separately, "
           "frequency-domain HRV (LF_power, HF_power, LF_HF_ratio) was dropped in an EARLIER round (8 s "
           "windows are too short for spectral HRV), not in this rebuild.")

    # ---- 43.2 EEG ----
    d.add_heading("43.2  EEG features (191) - identical definitions, PSD backend swapped", level=2)
    table(["Aspect", "Previous", "Current"],
          [["Feature list", "186 per-channel (theta/alpha/beta_power x 62) + 5 workload = 191",
            "identical 191"],
           ["Band powers", "theta 4-8, alpha 8-13, beta 13-30 Hz per channel", "same bands"],
           ["Workload 5", "frontal-theta (Fz,FCz,Cz); posterior-alpha (Pz,P3,P4,POz,Oz,O1,O2); "
            "low-beta 13-20 Hz (all ch); theta/alpha ratio; engagement = low-beta/(alpha+theta)", "same"],
           ["PSD estimator", "scipy.signal.welch", "mne.time_frequency.psd_array_welch"],
           ["Band integration", "np.trapezoid over the band bins", "same"],
           ["Welch settings", "standard nperseg 0.5 s / workload nperseg 2 s; 50% overlap; nfft 8 s; "
            "Hamming; @300 Hz", "same"],
           ["Net effect", "-", "band powers BIT-IDENTICAL (verified 0.00%); saved values differ only "
            "because the upstream cleaned EEG differs (different cardiac-IC removal), not the formula"]])

    # ---- 43.3 physio ----
    d.add_heading("43.3  Physiology features (13 -> 22) - several redefined, 9 added", level=2)
    normal("Status key: KEPT = same name & same idea; REDEFINED = same name, different algorithm; "
           "NEW = added in this rebuild.")
    table(["Sig", "Feature", "Previous computation", "Current computation", "Status"],
          [
           ["ECG", "ecg_mean_RR / std_RR / mean_HR / std_HR",
            "R-peaks from MNE qrs_detector (5-35 Hz BP + adaptive threshold) -> Kubios correction "
            "(sidecar); RR=diff/fs, HR=60/RR",
            "R-peaks from nk.ecg_clean + nk.ecg_peaks(correct_artifacts=True) (neurokit detector -> "
            "Kubios); same RR/HR formulas", "KEPT (detector changed)"],
           ["ECG", "ecg_HRV_RMSSD / pNN50", "-",
            "RMSSD=sqrt(mean(dRR^2)); pNN50=% |dRR|>50 ms  (SDNN dropped: == 1000 x ecg_std_RR)", "NEW"],
           ["RESP", "resp_rate_per_min",
            "count scipy.find_peaks cycles (>=2 s apart) on raw resp, /duration x60",
            "mean of nk.rsp_process instantaneous breathing rate (Khodadad cycle detection)", "REDEFINED"],
           ["RESP", "resp_respiration_amplitude", "mean(peak - trough) of raw resp",
            "mean of nk per-breath RSP_Amplitude", "REDEFINED"],
           ["RESP", "resp_rate_std", "-", "SD of the instantaneous breathing rate", "NEW"],
           ["GSR", "gsr_mean_SCL / std_SCL", "mean/SD of the 5 Hz low-passed GSR",
            "mean/SD of nk.eda_clean (3 Hz low-pass)", "KEPT"],
           ["GSR", "gsr_slope_SCL", "slope of an extra 1 Hz Butterworth low-pass",
            "slope of the nk.eda_phasic TONIC component", "REDEFINED"],
           ["GSR", "gsr_SCR_count",
            "scipy.find_peaks local maxima (>=0.5 s) of the 1 Hz low-pass = any bump in the LEVEL (proxy)",
            "genuine SCRs: nk.eda_peaks on the PHASIC component", "REDEFINED"],
           ["GSR", "gsr_mean_SCR_amplitude", "absolute conductance value AT the peak (proxy)",
            "canonical trough-to-peak phasic amplitude (nk)", "REDEFINED"],
           ["GSR", "gsr_mean_SCR_latency", "mean inter-peak interval of the proxy peaks",
            "mean inter-peak interval of the nk SCRs", "KEPT (peak set changed)"],
           ["GSR", "gsr_SCR_area", "sum of the absolute peak levels",
            "sum of the canonical SCR amplitudes", "REDEFINED"],
           ["GSR", "gsr_SCR_area_AUC", "-",
            "np.trapezoid of the phasic signal (area under the phasic curve)", "NEW"],
           ["EOG", "eog_blink_count / blink_rate / blink_mean_amplitude", "- (eye ICs were deleted)",
            "blinks from nk.eog_clean + nk.eog_findpeaks on the KEPT EOG_vertical channel", "NEW"],
           ["EOG", "eog_heog_std / heog_range", "- (eye ICs were deleted)",
            "spread of the cleaned EOG_horizontal channel", "NEW"],
          ])

    # ---- 43.4 behind the scenes ----
    d.add_heading("43.4  Behind the scenes: what each library function computes", level=2)
    table(["Function", "What it does internally"],
          [
           ["Welch PSD (scipy.welch / mne.psd_array_welch)",
            "split the segment into overlapping sub-windows (nperseg), apply a Hamming window, take "
            "|FFT|^2 (the periodogram, zero-padded to nfft), then AVERAGE the periodograms; density "
            "scaling divides by fs*sum(w^2) so units are power/Hz. Averaging lowers variance at the cost "
            "of frequency resolution."],
           ["np.trapezoid", "integrates the PSD across a band's frequency bins by the trapezoidal rule "
            "-> band power."],
           ["MNE qrs_detector (old ECG)", "band-pass 5-35 Hz, square the signal, moving-average, and mark "
            "QRS where the smoothed energy crosses an adaptive threshold."],
           ["nk.ecg_clean(method='neurokit')", "0.5 Hz high-pass Butterworth (order 5) + 50 Hz powerline "
            "smoothing."],
           ["nk.ecg_peaks(method='neurokit')", "marks R-peaks from the steep QRS upslopes (smoothed "
            "squared gradient + threshold)."],
           ["correct_artifacts=True (Kubios; Lipponen & Tarvainen 2019)",
            "classifies each RR interval as normal / ectopic / missed / extra / long-short from the LOCAL "
            "RR distribution (dRR + median absolute deviation), then inserts, deletes or interpolates "
            "beats to repair the series."],
           ["nk.eda_clean(method='neurokit')", "3 Hz low-pass Butterworth (order 4)."],
           ["nk.eda_phasic(method='highpass')", "Biopac approach: a 0.05 Hz high-pass isolates the fast "
            "PHASIC (SCR) part; the complementary low-pass is the slow TONIC (SCL) part."],
           ["nk.eda_peaks(method='neurokit', amplitude_min=0.1)",
            "finds SCR onset->peak pairs in the phasic signal; amplitude = rise from the preceding trough "
            "to the peak, kept only if >= 0.1 uS."],
           ["nk.rsp_clean(method='khodadad2018') + rsp_rate",
            "2nd-order 0.05-3 Hz band-pass Butterworth; detect breath troughs; convert trough-to-trough "
            "intervals into an instantaneous rate, interpolated (monotone-cubic) per sample."],
           ["nk.eog_clean(method='neurokit') + nk.eog_findpeaks(method='mne')",
            "band-pass that emphasises the blink waveform, then MNE's blink detector marks peaks where "
            "the cleaned vertical EOG exceeds an amplitude threshold from its own statistics."],
           ["scipy butter+filtfilt / find_peaks / polyfit (old GSR & RESP)",
            "zero-phase (forward-backward) Butterworth filtering; local-maxima detection with a minimum "
            "distance; least-squares line whose slope is the drift."],
          ])

    normal("Bottom line: the EEG definitions are unchanged (only the PSD function was swapped for an "
           "equivalent one). The largest conceptual change is the GSR - the previous SCR features were "
           "peaks on the smoothed LEVEL (a documented proxy, sections 17/31), whereas the current ones "
           "are TRUE phasic SCRs decomposed by neurokit2 - a more correct definition, despite the "
           "matching column names.")

    # ---- 43.5 duplicate check + removal ----
    d.add_heading("43.5  Duplicate check and removal", level=2)
    normal("All 215 features (191 EEG + the original 24 physio) were pooled across every recording "
           "(20,688 trial-rows) and screened for exact linear dependence (|correlation| > 0.99999, then "
           "verified by fitting y = a*x + b). Exactly two exact-duplicate pairs were found, both in "
           "physio; EEG had none, and there were no constant/zero-variance columns. The redundant column "
           "in each pair was removed, leaving 22 unique physio features.")
    table(["Removed column", "Identical to", "Relationship (verified)"],
          [["ecg_HRV_SDNN", "ecg_std_RR", "SDNN = 1000 x std_RR (same SD of RR, ms vs s); corr = 1.000"],
           ["gsr_SCR_amplitude_canonical", "gsr_mean_SCR_amplitude",
            "both = mean neurokit SCR amplitude; identical; corr = 1.000"]])
    normal("eog_blink_count vs eog_blink_rate were NOT duplicates (rate = count / window-minutes, and "
           "window length varies with truncation), so both were kept. Removing the two duplicates left "
           "the section-42 decoding essentially unchanged - expected, because the per-fold StandardScaler "
           "already collapses a duplicated column. Block-level linear balanced accuracy, with vs without "
           "the duplicates:")
    table(["Regime", "physio (with dups)", "physio (removed)", "both (with dups)", "both (removed)"],
          [["within (block-CV)", "0.557", "0.558", "0.550", "0.550"],
           ["cross-subject LOSO", "0.531", "0.539", "0.579", "0.579"],
           ["cross-task LOTO", "0.508", "0.513", "0.532", "0.530"],
           ["cross-session", "0.537", "0.532", "0.548", "0.549"]])
    normal("All section-42 tables in this document use the cleaned 22-feature physiology.")

    try:
        d.save(str(DOC))
        print("Appended section 43 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
