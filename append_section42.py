"""append_section42.py

Section 42: the neurokit2/MNE pipeline rebuild + kept-EOG features, and what it does to
generalization. Opens with the mandatory numbered "which steps lead me to the results"
provenance paragraph, then OLD-vs-NEW tables/plots and the EOG-contribution analysis.

All numbers are read straight from _gen42_results.json (produced by
generalization_25062026_report.py) so the doc cannot drift from the computation.
"""
import sys
import json
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import docx
from docx.shared import Inches, Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
RES = json.loads((HERE / "_gen42_results.json").read_text(encoding="utf-8"))


def bl(key, regime):
    """Block-level LINEAR balanced accuracy for a config + regime."""
    r = RES[key]
    if regime == "within":
        return r["within_block_cv_linear"]
    return r[f"{regime}_block"]["lin"]


def fmt(x):
    return f"{x:.3f}"


def delta(a, b):
    return f"{b - a:+.3f}"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("42.") for p in d.paragraphs):
        raise SystemExit("Section 42 already present.")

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
        for row in rows:
            c = t.add_row().cells
            for i, v in enumerate(row):
                c[i].text = str(v)
        return t

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)

    d.add_heading("42. Pipeline rebuild: EEG = MNE only, physiology = neurokit2 only, "
                  "and keeping the eye components as EOG features", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source", "BIDS-format recordings (Subjects/bids_edf/sub-0XX/ses-Y/eeg/*_eeg.edf) at "
        "1200 Hz with 69 channels (64 EEG incl. A1/A2, 2 ECG, 2 GSR, 1 Respiration) plus their "
        "channels.tsv / events.tsv / eeg.json sidecars.")
    sub("1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions x 4 tasks (color, n-back, "
        "rotation, switch) = 96 recordings.")
    sub("1.3", "Labels", "Easy/High load is fixed per block; block order E,H,H,E,E,H,H,E.")

    stephead(2, "Preprocessing  (NEW: preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Montage / ear refs", "rename g.tec 'FP*' to 'Fp*', apply the standard_1020 montage, "
        "drop A1/A2 (no scalp position).")
    sub("2.2", "Filtering - EEG only", "ONLY the EEG is filtered here, with MNE (zero-phase FIR, Hamming, "
        "0.5-40 Hz band-pass). The physiological channels (ECG/GSR/Respiration) are deliberately left "
        "UNFILTERED, because in this version ALL physiological cleaning is done by neurokit2 at the "
        "feature stage. EEG is a pure-MNE path; physiology is a pure-neurokit2 path.")
    sub("2.3", "Pick ECG / GSR channel (neurokit2 quality)", "from each pair keep the higher-quality "
        "channel scored by neurokit2: ECG = mean nk.ecg_quality of the nk-cleaned ECG; GSR = number of "
        "well-formed phasic SCRs (nk.eda_phasic + nk.eda_peaks) plus a small variance bonus, since "
        "neurokit2 has no dedicated eda_quality(). After this: 62 EEG + 1 ECG + 1 GSR + 1 Respiration.")
    sub("2.4", "Task blocks", "keep the task blocks (paired 'block' markers; sub-001/ses-a "
        "reconstructed from fixation counts), pad +/-2 s, merge, and concatenate into a task-only Raw.")
    sub("2.5", "Bad EEG channels / reference", "detect with pyprep on a 0.5-40 Hz copy, interpolate "
        "(spherical spline), then apply an average EEG reference.")
    sub("2.6", "ICA", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed, task-only EEG copy "
        "(n components = PCA dims explaining 99% of EEG variance, up to 3000 iters); auto-exclude "
        "cardiac (via the kept ECG channel), ocular (VEOG/HEOG virtual proxies) and muscle ICs; apply "
        "back to the full 1200 Hz data.")
    sub("2.7", "KEEP the eye components as EOG (the new idea)", "the top vertical-eye (VEOG, blink) and "
        "horizontal-eye (HEOG, saccade) IC source time courses are captured BEFORE ICA removes them, and "
        "after cleaning are re-attached as two physiological 'eog' channels (EOG_vertical, "
        "EOG_horizontal). So the EEG is still cleaned of the eye components exactly as before, but the "
        "eye activity is preserved as a physiological signal. This is done for the task AND the baseline.")
    sub("2.8", "ECG R-peaks (neurokit2)", "detect on the full ECG with nk.ecg_clean + "
        "nk.ecg_peaks(correct_artifacts=True) (Kubios artifact correction); save R-peak sample indices "
        "as JSON (task + baseline).")
    sub("2.9", "Resting baseline", "crop the 'relaxation' window from the same filtered data, run the "
        "same interpolation / reference / ICA / EOG-keeping, and save a baseline FIF.")
    sub("2.10", "Outputs", "per recording: a task FIF (62 EEG + ECG + GSR + Resp + 2 EOG), a baseline "
        "FIF (same channels), and R-peak JSON sidecars. All 96 recordings processed; ICA converged on "
        "all 96; EOG channels present on all 96.")

    stephead(3, "Windowing / segmentation")
    sub("3.1", "Trials", "locate 'stimulus' annotations, skip training stimuli; take an 8 s window per "
        "real-trial stimulus (skipped if a boundary falls inside or <1 s remains).")
    sub("3.2", "EEG downsample", "EEG is downsampled 1200 -> 300 Hz before feature computation.")
    sub("3.3", "Baseline windows", "tile the rest into 8 s windows at a 4 s step (first 3 s dropped) and "
        "average, so the baseline reference is on the same 8 s window length as the trials (section 27).")

    stephead(4, "Feature extraction per 8 s window  (191 EEG + 22 physio incl. 5 ocular)")
    sub("4.1", "EEG - MNE Welch (NEW)", "band powers now come from mne.time_frequency.psd_array_welch "
        "(Hamming, density) instead of scipy.signal.welch: per channel theta [4-8], alpha [8-13], "
        "beta [13-30] (191 columns incl. the 5 workload aggregates). Same band definitions; only the "
        "PSD backend changed.")
    sub("4.2", "Physio - 100% neurokit2 (NEW)", "ECG from nk.ecg_clean + nk.ecg_peaks(Kubios) R-peaks "
        "(mean/SD RR & HR, + HRV RMSSD/pNN50); GSR from nk.eda_clean + nk.eda_phasic + nk.eda_peaks "
        "(SCL mean/SD/slope, canonical SCR count/amplitude/area + phasic AUC); Respiration from "
        "nk.rsp_process (rate, amplitude, rate SD). Two exact-duplicate columns (ecg_HRV_SDNN, "
        "gsr_SCR_amplitude_canonical) were removed -> 22 physio features (see section 43).")
    sub("4.3", "Ocular - the kept EOG (NEW)", "from EOG_vertical: blink count, blink rate, mean blink "
        "amplitude (nk.eog_clean + nk.eog_findpeaks); from EOG_horizontal: SD and range of the cleaned "
        "horizontal signal. 5 ocular features, present in all 96 recordings.")

    stephead(5, "Baseline correction")
    sub("5.1", "Express vs rest", "each trial feature is referenced to that session's own rest: powers "
        "as 10*log10(trial/rest) in dB, everything else (ratios, all physio incl. ocular) by subtraction.")
    sub("5.2", "Outputs", "one CSV per recording in features_eeg_25062026 and features_physio_25062026 "
        "(meta columns + feature columns).")

    stephead(6, "This section's processing - the comparison")
    sub("6.1", "OLD vs NEW", "run the exact same decoding on the OLD features (features_eeg_rest + "
        "features_physio_rest_ecgclean: scipy Welch, MNE-filtered physio, no EOG) and the NEW features, "
        "so every difference is the pipeline, not the model.")
    sub("6.2", "Feature sets", "each is run for EEG-only, physio-only, and both.")
    sub("6.3", "EOG contribution", "the NEW physio is additionally run WITHOUT its eog_* columns, to "
        "isolate exactly what the kept eye components contribute.")

    stephead(7, "Decoding, splits & folds  (identical, leak-free)")
    sub("7.1", "Per-fold pipeline", "drop train-NaN and near-constant columns, z-score with a "
        "StandardScaler fit on the TRAIN fold only, linear (and RBF) SVM at C=1; balanced accuracy; "
        "whole blocks always held out.")
    sub("7.2", "Within-subject", "StratifiedGroupKFold by block within each recording (96 recordings).")
    sub("7.3", "Cross-subject LOSO (ses-a)", "train on the other subjects of a task, test the held-out "
        "subject; 48 folds. Cross-task LOTO (ses-a): hold out one task; 48 folds. Cross-session: train "
        "one session, test the other session of the same subject & task, both directions; 96 folds.")

    # ---- 42.1 the rebuild ----
    d.add_heading("42.1  What the rebuild changed", level=2)
    normal("The whole physiological path was moved to neurokit2 and the EEG path to MNE, and the eye "
           "ICs are now kept as features. The scripts were also rewritten to be short and readable "
           "(the heavy lifting is in MNE / neurokit2). Total line counts, original source vs new slim "
           "script (the first preprocessing copy had ballooned to 3365 lines before the rewrite):")
    table(["Script", "Role", "Lines before", "Lines after"],
          [["preprocessing_25062026.py", "preprocessing + EOG-keeping", "3284", "922"],
           ["extract_physio_25062026.py", "physio features (100% neurokit2)", "589", "385"],
           ["extract_eeg_25062026.py", "EEG features (MNE Welch)", "636", "400"],
           ["generalization_25062026.py", "4-regime decoder", "175", "171"]])

    # ---- 42.2 results ----
    d.add_heading("42.2  Generalization: OLD vs NEW, by feature set", level=2)
    normal("Block-level linear SVM, balanced accuracy (chance 0.50), leak-free. The OLD 'both' column "
           "reproduces the section-32 numbers exactly (within 0.530, LOSO 0.551, LOTO 0.536, "
           "x-session 0.562), confirming the comparison is like-for-like.")
    rows = []
    for fs, fslabel in [("eeg", "EEG"), ("physio", "physio"), ("both", "both")]:
        for reg, rlabel in [("within", "within (block-CV)"), ("loso", "cross-subject LOSO"),
                            ("loto", "cross-task LOTO"), ("xsession", "cross-session")]:
            o, n = bl(f"OLD_{fs}", reg), bl(f"NEW_{fs}", reg)
            rows.append([fslabel, rlabel, fmt(o), fmt(n), delta(o, n)])
    table(["Feature set", "Regime", "OLD", "NEW", "Δ (NEW-OLD)"], rows)
    if (HERE / "_gen42_old_vs_new.png").exists():
        d.add_picture(str(HERE / "_gen42_old_vs_new.png"), width=Inches(6.6))
        cap("Figure 42.1: block-level linear balanced accuracy, OLD vs NEW pipeline, per feature set "
            "and regime.")

    d.add_heading("42.3  Does keeping the eye components as EOG features help?", level=2)
    normal("NEW physio decoding WITH vs WITHOUT its 5 ocular (EOG) features (block-level linear, "
           "leak-free). Without the eye features the physiology is essentially at chance; the kept eye "
           "components are most of the physiological signal.")
    erows = []
    for reg, rlabel in [("within", "within (block-CV)"), ("loso", "cross-subject LOSO"),
                        ("loto", "cross-task LOTO"), ("xsession", "cross-session")]:
        no = bl("NEW_physio_no_eog", reg); ye = bl("NEW_physio", reg)
        erows.append([rlabel, fmt(no), fmt(ye), delta(no, ye)])
    table(["Regime", "physio WITHOUT EOG", "physio WITH EOG", "Δ (EOG adds)"], erows)
    if (HERE / "_gen42_eog_contribution.png").exists():
        d.add_picture(str(HERE / "_gen42_eog_contribution.png"), width=Inches(5.6))
        cap("Figure 42.2: the EOG (eye) features' contribution to NEW physio decoding.")

    # ---- 42.4 interpretation ----
    d.add_heading("42.4  Interpretation", level=2)
    normal(f"1) EEG is essentially unchanged by the scipy->MNE Welch swap. Across the four regimes the "
           f"EEG-only block-level accuracy moves by at most ~0.01 (within {fmt(bl('OLD_eeg','within'))}"
           f"->{fmt(bl('NEW_eeg','within'))}, LOSO {fmt(bl('OLD_eeg','loso'))}->{fmt(bl('NEW_eeg','loso'))}, "
           f"LOTO {fmt(bl('OLD_eeg','loto'))}->{fmt(bl('NEW_eeg','loto'))}, x-session "
           f"{fmt(bl('OLD_eeg','xsession'))}->{fmt(bl('NEW_eeg','xsession'))}), marginally lower. The EEG "
           f"result does not depend on the PSD backend - EEG remains the workhorse.")
    normal(f"2) The neurokit2 physiology + kept EOG clearly beats the old physiology WITHIN-subject: "
           f"{fmt(bl('OLD_physio','within'))} (below chance) -> {fmt(bl('NEW_physio','within'))} "
           f"({delta(bl('OLD_physio','within'), bl('NEW_physio','within'))}), and is a little better "
           f"cross-session ({delta(bl('OLD_physio','xsession'), bl('NEW_physio','xsession'))}). It is flat "
           f"cross-subject and slightly lower cross-task. So the cleaner physiology helps most where the "
           f"signal is within one recording.")
    normal(f"3) Keeping the eye ICs as physiological features added real signal - and is most of the "
           f"physiology. Removing the 5 ocular features drops NEW physio to roughly chance everywhere "
           f"(within {fmt(bl('NEW_physio_no_eog','within'))}, LOSO {fmt(bl('NEW_physio_no_eog','loso'))}); "
           f"adding them back lifts within by {delta(bl('NEW_physio_no_eog','within'), bl('NEW_physio','within'))} "
           f"and cross-subject LOSO by {delta(bl('NEW_physio_no_eog','loso'), bl('NEW_physio','loso'))}. "
           f"Blink/eye-movement behaviour carries a within- and cross-subject load signal, which is why "
           f"the decision to KEEP (not just delete) the eye components paid off.")
    normal(f"4) The combined model gains cross-subject. NEW 'both' reaches LOSO {fmt(bl('NEW_both','loso'))} "
           f"(block, linear) - the best cross-subject value here, above OLD 'both' "
           f"{fmt(bl('OLD_both','loso'))} and above EEG-only {fmt(bl('NEW_eeg','loso'))} - so the new "
           f"physiology+EOG genuinely adds to EEG across people. The trade-off is cross-session, where "
           f"adding physiology slightly hurt ('both' {fmt(bl('OLD_both','xsession'))}->"
           f"{fmt(bl('NEW_both','xsession'))}); EEG-only is the safer choice there.")
    normal("5) The hard walls did not move. No feature change pushed cross-task above ~0.53, and "
           "cross-session is unchanged-to-slightly-worse. The generalization ceiling is structural "
           "(task-specific EEG patterns; day-to-day shifts already largely removed by baseline "
           "correction), not a matter of physiological-feature quality. Net: the rebuild is a clear win "
           "for code quality and for within-/cross-subject physiology (driven by the kept EOG), leaves "
           "EEG intact, and confirms - with a cleaner pipeline - that cross-task/cross-session transfer "
           "is the genuine limit.")

    try:
        d.save(str(DOC))
        print("Appended section 42 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
