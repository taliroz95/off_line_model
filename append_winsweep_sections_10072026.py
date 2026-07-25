# -*- coding: utf-8 -*-
"""append_winsweep_sections_10072026.py  -  deep, multi-section documentation of the corrected-channel
real-time window-size sweep + 7-regime report, appended to analysis_summary.docx (sections 82-87). Each
section opens with a full stand-alone provenance paragraph (no cross-references) and reports the actual
numbers + the relevant Excel sheets. NON-DESTRUCTIVE (appends; catches PermissionError)."""
import json
from pathlib import Path
import numpy as np
from docx import Document
from docx.shared import Inches, Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RES = HERE / "_winsweep_results_10072026"
IMG = HERE / "_winsweep_report_10072026"
DOC = HERE / "analysis_summary.docx"
SIZES = ["w2", "w4", "w8", "w15", "w30", "w60", "wblock"]
SUBSETS = ["eeg", "physio", "eog", "full"]
TASKS = ["color", "nback", "rotation", "switch"]
REGS = ["within", "xsession", "pairwise", "loso", "loto_cross", "loto_within", "xsubj_xtask"]
RTITLE = {"within": "within-recording block-CV", "xsession": "cross-session (same subject+task)",
          "pairwise": "cross-subject single-recording -> single-recording (96x96)", "loso": "LOSO",
          "loto_cross": "LOTO-cross", "loto_within": "LOTO within-session", "xsubj_xtask": "cross-subject AND cross-task"}


def Rj(s, sub):
    p = RES / f"{s}_{sub}.json"
    return json.load(open(p)) if p.exists() else {}


def head(reg, res):
    if not res:
        return np.nan
    if reg == "pairwise":
        return res.get("overall_diff_subject", np.nan)
    if reg in ("loso", "loto_cross"):
        return res.get("all", {}).get("overall", np.nan)
    return res.get("overall", np.nan)


def per_task(reg, res):
    if not res:
        return {t: np.nan for t in TASKS}
    if reg == "pairwise":
        d = res.get("per_task_bothsame", {})
    elif reg == "loto_within":
        a, b = res.get("per_task_ses_a", {}), res.get("per_task_ses_b", {})
        d = {t: np.nanmean([a.get(t, np.nan), b.get(t, np.nan)]) for t in TASKS}
    elif reg in ("loso", "loto_cross"):
        d = res.get("all", {}).get("per_task", {})
    else:
        d = res.get("per_task", {})
    return {t: d.get(t, np.nan) for t in TASKS}


# ---------- docx helpers ----------
def h1(d, t): d.add_paragraph(t, style="Heading 1")
def h2(d, t): d.add_paragraph(t, style="Heading 2")
def body(d, t): d.add_paragraph(t)


def boldp(d, t):
    p = d.add_paragraph(); r = p.add_run(t); r.bold = True


def cap(d, t):
    p = d.add_paragraph(); r = p.add_run(t); r.italic = True; r.font.size = Pt(9)


def img(d, name, w=6.7):
    p = IMG / name
    if p.exists():
        d.add_picture(str(p), width=Inches(w))


def table(d, header, rows, fs=8):
    t = d.add_table(rows=len(rows) + 1, cols=len(header)); t.style = "Light Grid Accent 1"
    for j, c in enumerate(header):
        r = t.cell(0, j).paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(fs)
    for i, row in enumerate(rows, 1):
        for j, c in enumerate(row):
            r = t.cell(i, j).paragraphs[0].add_run(str(c)); r.font.size = Pt(fs)
            if j == 0:
                r.bold = True


def f3(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) and x == x else "-"


# ---------- the shared, restated provenance (Steps 1-4), then section-specific steps ----------
def provenance(d, extra_steps):
    boldp(d, "Which steps lead me to the results that are shown in this section:")
    boldp(d, "Step 1 - Raw files")
    body(d, "1.1  Multimodal recordings in BIDS EDF form (Subjects/bids_edf/sub-0XX/ses-Y/eeg/"
            "*_task-*_eeg.edf): 12 subjects (001-013, no 006) x 2 sessions (a, b) x 4 tasks (color, nback, "
            "rotation, switch) = 96 recordings, sampled at 1200 Hz. Each carries 64 EEG channels (including "
            "the A1/A2 ear references), two ECG channels (ECG1, ECG2), two GSR/EDA channels (GSR1, GSR2) and "
            "one Respiration channel. Easy vs High cognitive load is fixed per BLOCK (many consecutive trials "
            "share a label), with the block order alternating (e.g. E,H,H,E,E,H,H,E).")
    boldp(d, "Step 2 - Preprocessing (preprocessing_10072026.py -> batch_preprocessed_data_10072026)")
    body(d, "2.1  EEG is band-passed 0.5-40 Hz (MNE FIR); the A1/A2 ear references are dropped; ICA removes "
            "blink/eye and cardiac components from the EEG, and the top vertical/horizontal eye components "
            "are KEPT as EOG_vertical/EOG_horizontal channels. All physiology (ECG/GSR/Respiration) is left "
            "UNFILTERED so neurokit2 cleans it at feature extraction. R-peaks are detected with neurokit2 "
            "(Kubios-corrected).")
    body(d, "2.2  The GSR/ECG good-channel SELECTION uses the validated metric-based detector: GSR is kept "
            "by a physiological amplitude BAND (real skin conductance ~1e-6..2e-5 S) combined with an "
            "onset-trimmed 5-second-lag autocorrelation (a dead ~1e-9 S channel or an oscillatory no-battery "
            "channel scores minus-infinity and is never kept) -> GSR1 in all 96 recordings; the ECG lead is "
            "kept by its isoelectric-baseline R-peak SNR, defaulting to ECG1 unless ECG2 is >10% cleaner -> "
            "ECG1 in 92/96 (ECG2 only for sub-002 ses-a). So every FIF carries the CORRECT physio channel.")
    boldp(d, "Step 3 - Genuine single-window feature extraction (window_sweep_extract_10072026.py)")
    body(d, "3.1  Within each block, features are extracted at ONE window size at a time from NON-OVERLAPPING "
            "windows tiled across the block (2, 4, 8, 15, 30, 60 seconds, and the whole block). This is a "
            "genuine single-window extraction - a 30 s value is computed from one 30 s window, NOT averaged "
            "from smaller windows - so the window-size comparison is honest. Each window keeps its block label "
            "and its temporal start (needed for causal decoding).")
    body(d, "3.2  Per window: 191 EEG features (theta/alpha/beta band power at each of 62 channels, in dB "
            "relative to that session's resting baseline, plus 5 workload summaries) and 22 physiology "
            "features (6 ECG heart-rate/HRV, 3 respiration, 8 GSR skin-conductance, 5 EOG ocular), computed "
            "with neurokit2 from GSR1 and the correct ECG lead. Physiology is baseline-corrected by "
            "subtraction against that session's 30 s rest. The GSR gain error on sub-004 ses-b and sub-012 "
            "ses-a is corrected by multiplying the GSR signal (on BOTH the task and the rest baseline, since "
            "the gain error is per-session) so baseline-correction stays consistent; the sub-003 ses-b "
            "no-battery GSR columns are blanked.")
    boldp(d, "Step 4 - Real-time (causal) decoding (window_sweep_decode_10072026.py)")
    body(d, "4.1  Four feature sets are decoded SEPARATELY: EEG-only, physiology-only (no EOG), EOG-only, and "
            "the full set. A linear SVM (C=1, balanced accuracy) is trained per split. Normalisation is "
            "CAUSAL: for a test recording each window is z-scored using a running mean/standard deviation over "
            "ONLY the PRECEDING windows (the first two windows are a raw cold-start), so there is NO peeking "
            "into the future - the exact information a real-time system would have. Training recordings are "
            "z-scored with their full (offline) statistics.")
    for hdr, txt in extra_steps:
        boldp(d, hdr)
        body(d, txt)


def sec82(d):
    h1(d, "82. Real-time causal decoding on the corrected channels - the method in full")
    provenance(d, [("Step 5 - What this section establishes",
                    "5.1  This section documents the METHOD end to end (it introduces nothing new to decode): "
                    "why the decoding is causal (a real-time cognitive-load monitor cannot look into the "
                    "future), what a genuine single-window extraction means and why seven window sizes are "
                    "swept, how the running z-score works (warm-up of two windows, cold-start raw), and how "
                    "training recordings differ (full offline z-score). All later sections (83-87) reuse "
                    "exactly this pipeline; they only change how the 96 recordings are split into train/test.")])
    h2(d, "82.1  Why causal / real-time")
    body(d, "The scientific target is a monitor that estimates cognitive load AS a task is performed. Such a "
            "system, at any moment, has only seen the past. Standard offline decoding z-scores each feature "
            "using the whole recording's mean and variance - which secretly uses future samples and inflates "
            "accuracy. Here every TEST window is normalised with a running mean/variance over only the windows "
            "that preceded it (the first two windows are left raw as a cold-start). This is the honest "
            "'deployable' number. Training recordings, which a deployed model would have collected offline in "
            "advance, keep their full-recording z-score.")
    h2(d, "82.2  Why sweep seven window sizes")
    body(d, "Different signals live on different time scales. EEG band power and tonic skin-conductance level "
            "are informative within a couple of seconds; time-domain heart-rate variability, respiration "
            "variability, GSR skin-conductance-response counts and blink rate need tens of seconds to be "
            "estimated at all. Cognitive-load blocks here are ~60-95 s long, so we can compare 2, 4, 8, 15, "
            "30 and 60 s windows and the whole block. The 8 s window used in the earlier sections is only one "
            "point on this curve; this analysis asks which window is actually best, per generalisation regime "
            "and per feature type.")


def sec83(d):
    h1(d, "83. The seven generalisation regimes - precise definitions")
    provenance(d, [("Step 5 - The seven splits scored in this section",
                    "5.1  The 96 recordings are split into train/test in seven different ways, each answering "
                    "a different transfer question. Every regime is scored at all seven window sizes and for "
                    "all four feature sets; the definitions below fix exactly what is trained on and tested on, "
                    "and every aggregation level is written to the Excel workbook (Section 87).")])
    body(d, "Below, 'recording' means one subject x one session x one task (128-320 windowed trials).")
    defs = [
        ("Within-recording block-CV", "Train and test inside ONE recording, holding out whole blocks "
         "(stratified group K-fold, up to 4 folds), so no trial shares its block with training. Measures how "
         "separable Easy vs High blocks are within a single session of one subject+task. Reported per "
         "recording, per task, and overall."),
        ("Cross-session (same subject+task)", "Train on one session and test on the OTHER session of the SAME "
         "subject and task (ses-a->ses-b and ses-b->ses-a, averaged). Measures day-to-day stability of the "
         "load code. Reported per subject, per subject+task, per task, and overall."),
        ("Cross-subject single-recording -> single-recording (pairwise, 96x96)", "Train on ONE recording and "
         "test on ONE OTHER recording, for every ordered pair of different subjects - a full 96x96 transfer "
         "matrix. Reported as the matrix itself, the mean when each recording is TRAIN, the mean when each is "
         "TEST, the per-task mean when both are the same task, the same restricted to both-ses-a and to "
         "both-ses-b, and the overall different-subject mean."),
        ("LOSO (leave-one-subject-out)", "Test one recording; train on all recordings of the OTHER subjects "
         "for the same task. Run in three regimes: only ses-a recordings, only ses-b recordings, and all "
         "recordings (omitting the held-out subject's other session). Reported per regime, per held-out "
         "recording, per task, and overall."),
        ("LOTO-cross (leave-one-task-out, cross-recording)", "Test one recording of a task; train on all "
         "recordings of the OTHER tasks. Three regimes (ses-a / ses-b / all, omitting the other recordings of "
         "the held-out task). Reported per regime, per held-out task, and overall."),
        ("LOTO within-session", "Test one recording of a task; train on the SAME subject's other tasks from "
         "the SAME session. Reported per held-out task (per session), per subject (per session), per session, "
         "and overall."),
        ("Cross-subject AND cross-task", "Test one recording; train on all recordings that are NEITHER the "
         "same subject NOR the same task - the hardest transfer. Reported per recording, per subject, per "
         "task, per session, and overall."),
    ]
    for name, txt in defs:
        h2(d, name)
        body(d, txt)


def sec84(d):
    R = {(s, sub): Rj(s, sub) for s in SIZES for sub in SUBSETS}
    best = {reg: max(((s, head(reg, R[(s, "full")].get(reg))) for s in SIZES),
                     key=lambda x: (x[1] if x[1] == x[1] else -9)) for reg in REGS}
    h1(d, "84. Optimal feature-extraction window size (result)")
    provenance(d, [("Step 5 - Reading the window-size curves",
                    "5.1  For each regime the overall balanced accuracy is plotted against window size, one "
                    "line per feature set (Figure 84.1); Table 84.1 lists the full-feature-set numbers. Chance "
                    "is 0.50. The question answered here is purely: which window size maximises accuracy, and "
                    "does it differ by regime.")])
    img(d, "accuracy_vs_window.png")
    cap(d, "Figure 84.1: overall balanced accuracy vs window size (2-60 s and whole block; 'wblock' plotted "
           "at 90 s), one panel per regime, one line per feature set (chance 0.50).")
    rows = [[RTITLE[reg]] + [f3(head(reg, R[(s, "full")].get(reg))) for s in SIZES] +
            [f"{best[reg][0]} ({best[reg][1]:.3f})"] for reg in REGS]
    table(d, ["regime (FULL set)"] + SIZES + ["best window"], rows)
    cap(d, "Table 84.1: overall balanced accuracy per regime across window sizes (full feature set). The "
           "8 s window used in the earlier sections is NOT the optimum for most regimes.")
    h2(d, "84.1  What the sweep shows")
    body(d, "Bigger windows help, but where they peak depends on the transfer. Within-recording separability "
            "peaks at 15-30 s (0.63 vs 0.59 at 8 s) then falls off for the whole block (fewer, noisier "
            "windows). Cross-session and LOSO keep improving out to 60 s / whole block (cross-session 0.66, "
            "LOSO 0.585), because the slow physiology and the stable tonic EEG level are better estimated over "
            "long windows and those are exactly the components that transfer across days and subjects. The "
            "cross-TASK regimes (LOTO-cross and cross-subject-and-cross-task) stay at chance at EVERY window - "
            "no window size rescues task transfer, so the limit there is signal, not estimation.")


def sec85(d):
    R = {(s, sub): Rj(s, sub) for s in SIZES for sub in SUBSETS}
    h1(d, "85. Feature sets: EEG vs physiology vs EOG vs full")
    provenance(d, [("Step 5 - Comparing the four feature sets",
                    "5.1  The same seven regimes and seven windows are decoded with four DISJOINT feature "
                    "definitions - EEG-only (191 features), physiology-only excluding the eye channels (17 "
                    "features), EOG-only (5 ocular features) and the full set - so the contribution of each "
                    "modality can be read off directly. Table 85.1 gives the overall accuracy at each "
                    "feature set for the key regimes at the window where the full set is strongest.")])
    keyregs = ["within", "xsession", "loso", "loto_cross"]
    rows = []
    for reg in keyregs:
        bs = max(SIZES, key=lambda s: (head(reg, R[(s, "full")].get(reg)) if head(reg, R[(s, "full")].get(reg)) == head(reg, R[(s, "full")].get(reg)) else -9))
        rows.append([f"{RTITLE[reg]} @ {bs}"] + [f3(head(reg, R[(bs, sub)].get(reg))) for sub in SUBSETS])
    table(d, ["regime @ best window"] + SUBSETS, rows)
    cap(d, "Table 85.1: overall balanced accuracy by feature set, at each regime's best full-set window "
           "(chance 0.50).")
    h2(d, "85.1  EEG is the workhorse; physiology helps only at long windows")
    body(d, "The full set tracks the EEG-only set closely in every regime - EEG carries essentially all of "
            "the decodable load signal, consistent with the earlier sections. Physiology-only is weaker and, "
            "for cross-task transfer, at or below chance. Its ONE genuine contribution appears at the long "
            "windows of within-recording, cross-session and LOSO, where its slow features (heart-rate "
            "variability, respiration variability, tonic skin conductance) finally have enough samples to be "
            "estimated; at 2-8 s physiology is essentially uninformative. EOG-only is near chance throughout. "
            "The practical reading: use EEG, extract over a longer window if the deployment allows it, and add "
            "physiology only when windows are >= 30 s.")


def sec86(d):
    R = {(s, sub): Rj(s, sub) for s in SIZES for sub in SUBSETS}
    h1(d, "86. Cross-subject pairwise transfer (96x96) and pairwise vs LOSO")
    provenance(d, [("Step 5 - The pairwise transfer matrix and its comparison to LOSO",
                    "5.1  Here EVERY ordered pair of different-subject recordings is used as (train, test), "
                    "giving a full 96x96 accuracy matrix per window size and feature set (Figure 86.1). From "
                    "it we read each recording's mean accuracy as TRAINER and as TEST, and the mean restricted "
                    "to same-task pairs (overall, both-ses-a, both-ses-b). We then compare this "
                    "single-recording cross-subject transfer to LOSO, where the test recording is instead "
                    "trained against ALL other subjects' recordings of that task - i.e. how much pooling many "
                    "trainers helps over a single trainer.")])
    img(d, "pairwise_w8_full.png", 6.0)
    cap(d, "Figure 86.1: the 96x96 pairwise train->test balanced-accuracy matrix (8 s, full feature set; "
           "row = training recording, column = test recording). Faint same-subject/same-task structure on a "
           "near-chance background.")
    body(d, "Reading the matrix (8 s, full): the strongest TRAINERS and the most decodable TESTS are almost "
            "all n-back recordings (best trainer nback_08a at 0.576; best test nback_08a at 0.586), while the "
            "weakest are colour/switch recordings near or below chance (switch_03a ~0.44). This mirrors the "
            "per-task picture - n-back carries the clearest, most transferable load signal.")
    h2(d, "86.1  Pairwise (single trainer) vs LOSO (many trainers), cross-subject, per task")
    rows = []
    for reg_label, s in [("8 s", "w8"), ("60 s", "w60")]:
        pw = Rj(s, "full").get("pairwise", {}).get("per_task_bothsame", {})
        ls = Rj(s, "full").get("loso", {}).get("all", {}).get("per_task", {})
        for t in TASKS:
            rows.append([f"{t} @ {reg_label}", f3(pw.get(t, np.nan)), f3(ls.get(t, np.nan)),
                         f3((ls.get(t, np.nan) - pw.get(t, np.nan)))])
    table(d, ["task @ window", "pairwise (1 trainer)", "LOSO (all other subjects)", "LOSO - pairwise"], rows)
    cap(d, "Table 86.1: cross-subject accuracy per task - single-recording pairwise transfer vs LOSO "
           "(chance 0.50). Pooling many trainers (LOSO) beats a single trainer for colour/n-back/rotation; "
           "switch is at chance either way.")
    body(d, "Concretely, for n-back at 8 s the average pairwise cross-subject accuracy is 0.603 while the "
            "LOSO cross-subject accuracy is 0.654 - training on all other subjects rather than one adds about "
            "0.05. The same direction holds for colour (0.511 -> 0.535) and rotation (0.522 -> 0.543); switch "
            "stays at chance (0.515 vs 0.504). At 60 s the gaps persist, confirming that the benefit of "
            "pooling trainers is real and not a window artefact.")


def sec87(d):
    h1(d, "87. Guide to the Excel workbook (_winsweep_report_10072026.xlsx)")
    provenance(d, [("Step 5 - The workbook that accompanies this analysis",
                    "5.1  Every number in Sections 84-86 is drawn from the decode result files "
                    "_winsweep_results_10072026/{size}_{featureset}.json and collated into the workbook "
                    "_winsweep_report_10072026.xlsx. This section lists each sheet and how to read it, so no "
                    "aggregation level of the seven-regime analysis is left undocumented.")])
    sheets = [
        ("overall", "Overall balanced accuracy for every regime, laid out as window size (rows) x feature set "
         "(eeg / physio / eog / full). The top-line summary of the whole sweep."),
        ("task_within, task_xsession, task_pairwise, task_loso, task_loto_cross, task_loto_within, "
         "task_xsubj_xtask", "One sheet per regime: overall accuracy broken down by TASK (columns) across "
         "window sizes (rows), for the full feature set. For pairwise this is the same-task different-subject "
         "mean; for LOTO within-session it is averaged over the two sessions."),
        ("loso_loto_subregimes", "For LOSO and LOTO-cross, the overall accuracy of each of the three "
         "sub-regimes (only ses-a, only ses-b, all recordings) at every window size."),
        ("pw_matrix_w2_full ... pw_matrix_wblock_full", "The FULL 96x96 pairwise transfer matrices with the "
         "actual accuracy values - one sheet per window size (full feature set). Rows are the TRAINING "
         "recording, columns are the TEST recording; the diagonal is blank (a recording is never tested on "
         "itself)."),
        ("pw_matrix_w8_eeg", "The same 96x96 pairwise matrix at 8 s for the EEG-only feature set, for "
         "comparison with the full-set matrix."),
        ("pairwise_avg_as_TRAIN / pairwise_avg_as_TEST", "For each recording, its mean pairwise accuracy when "
         "used as the TRAINER (row mean) and when used as the TEST (column mean), across all window sizes - "
         "i.e. which recordings teach best and which are most decodable."),
        ("pairwise_vs_loso", "The per-task, per-window comparison of single-recording pairwise cross-subject "
         "transfer against LOSO cross-subject (full and EEG feature sets), with the LOSO-minus-pairwise gap - "
         "the table behind Section 86.1."),
    ]
    for name, txt in sheets:
        p = d.add_paragraph(); r = p.add_run(name + "  -  "); r.bold = True; r.add_break
        p.add_run(txt)


def main():
    d = Document(str(DOC))
    for fn in (sec82, sec83, sec84, sec85, sec86, sec87):
        d.add_page_break()
        fn(d)
    try:
        d.save(str(DOC))
        print("appended sections 82-87 to", DOC.name)
    except PermissionError:
        print("CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run.")


if __name__ == "__main__":
    main()
