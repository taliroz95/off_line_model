# -*- coding: utf-8 -*-
"""build_pi_presentation.py  -  cogload_PI_presentation.pptx. Pipeline-first, PI-facing deck. Every
result is preceded by a DETAILED step-by-step 'how this was produced' slide (provenance depth: raw ->
preprocessing decisions -> windowing -> exact features/channels/functions -> baseline -> this analysis
-> decoding/splits). Includes a full EEG + physiology feature catalogue (exact channels + the mne/
neurokit2 function used for each) and the per-block band-power figures. Ends with reasoned future
directions + references. Less-central themes are HIDDEN appendix slides. 16:9."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
WSR = HERE / "_winsweep_report_10072026"
SUBR = HERE / "_pairwise_submatrices_10072026_redhigh"
OUT = HERE / "cogload_PI_presentation.pptx"

NAVY = RGBColor(0x1F, 0x3A, 0x5F); AMBER = RGBColor(0xB9, 0x6A, 0x00); GREEN = RGBColor(0x1A, 0x7F, 0x37)
GRAY = RGBColor(0x2B, 0x2B, 0x2B); LGRAY = RGBColor(0x5A, 0x5A, 0x5A); WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xEF, 0xF2, 0xF6)

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]; SW, SH = prs.slide_width, prs.slide_height


def _run(p, text, size, color, bold=False, italic=False):
    r = p.add_run(); r.text = text; f = r.font
    f.size = Pt(size); f.bold = bold; f.italic = italic; f.color.rgb = color; f.name = "Calibri"
    return r


def _tf(box, text, size, color=GRAY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    p = tf.paragraphs[0]; p.alignment = align; _run(p, text, size, color, bold)
    return tf


def rect(slide, l, t, w, h, fill):
    s = slide.shapes.add_shape(1, l, t, w, h); s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.fill.background(); s.shadow.inherit = False
    return s


def new(hidden=False):
    s = prs.slides.add_slide(BLANK)
    if hidden:
        s._element.set("show", "0")
    return s


def header(slide, title, tag=None, tagcolor=NAVY):
    rect(slide, 0, 0, SW, Inches(1.02), NAVY)
    if tag:
        tb = rect(slide, Inches(0.32), Inches(0.27), Inches(1.85), Inches(0.48), tagcolor)
        _tf(tb, tag, 12.5, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        tx = slide.shapes.add_textbox(Inches(2.35), Inches(0.12), SW - Inches(2.7), Inches(0.82))
        _tf(tx, title, 23, WHITE, True, PP_ALIGN.LEFT, MSO_ANCHOR.MIDDLE)
    else:
        tx = slide.shapes.add_textbox(Inches(0.42), Inches(0.12), SW - Inches(0.8), Inches(0.82))
        _tf(tx, title, 25, WHITE, True, PP_ALIGN.LEFT, MSO_ANCHOR.MIDDLE)


def notes(slide, text):
    if text:
        slide.notes_slide.notes_text_frame.text = text


def image_fit(slide, path, l, t, w, h):
    from PIL import Image
    p = Path(path)
    if not p.exists():
        ph = rect(slide, l, t, w, h, LIGHT); _tf(ph, "(figure missing)", 12, LGRAY, False, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE); return
    iw, ih = Image.open(p).size; ar = iw / ih; boxar = w / h
    if ar >= boxar:
        nw = w; nh = int(w / ar); nl = l; nt = t + (h - nh) // 2
    else:
        nh = h; nw = int(h * ar); nt = t; nl = l + (w - nw) // 2
    slide.shapes.add_picture(str(p), nl, nt, nw, nh)


def bullet_box(slide, items, l, t, w, h, size, gap, bullet="▪  "):
    tb = slide.shapes.add_textbox(l, t, w, h); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        lead, txt, col, bold = bullet, it, GRAY, False
        if isinstance(it, tuple):                      # (text, kind)
            txt, kind = it
            if kind == "sub":
                lead, col, size2 = "     - ", LGRAY, size - 1
            elif kind == "hd":
                lead, col, bold, size2 = "", NAVY, True, size
            else:
                size2 = size
        else:
            size2 = size
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(gap)
        _run(p, lead + txt, size2 if 'size2' in dir() else size, col, bold)
    return tb


# ---------- slide types ----------
def title_slide(title, subtitle, foot):
    s = new(); rect(s, 0, 0, SW, SH, NAVY); rect(s, 0, Inches(2.7), SW, Inches(0.06), AMBER)
    _tf(s.shapes.add_textbox(Inches(0.8), Inches(1.45), SW - Inches(1.6), Inches(1.2)), title, 38, WHITE, True)
    _tf(s.shapes.add_textbox(Inches(0.8), Inches(2.95), SW - Inches(1.6), Inches(1.4)), subtitle, 19, RGBColor(0xCF, 0xDB, 0xE8))
    _tf(s.shapes.add_textbox(Inches(0.8), Inches(6.55), SW - Inches(1.6), Inches(0.6)), foot, 13.5, RGBColor(0xAF, 0xC0, 0xD2))


def divider(title, subtitle=""):
    s = new(); rect(s, 0, 0, SW, SH, LIGHT); rect(s, 0, Inches(3.2), SW, Inches(0.95), NAVY)
    _tf(s.shapes.add_textbox(Inches(0.8), Inches(3.25), SW - Inches(1.6), Inches(0.85)), title, 29, WHITE, True, PP_ALIGN.LEFT, MSO_ANCHOR.MIDDLE)
    if subtitle:
        _tf(s.shapes.add_textbox(Inches(0.8), Inches(4.25), SW - Inches(1.6), Inches(0.8)), subtitle, 16, NAVY)
    return s


def plain(title, items, note="", hidden=False, tag=None, tagcolor=NAVY):
    s = new(hidden); header(s, title, tag, tagcolor)
    bullet_box(s, items, Inches(0.55), Inches(1.3), SW - Inches(1.1), Inches(5.9), 16.5, 8)
    notes(s, note); return s


def result(title, items, image, note="", hidden=False, big=False):
    s = new(hidden); header(s, title, "RESULT", GREEN)
    bw = Inches(5.35 if not big else 4.7)
    bullet_box(s, items, Inches(0.45), Inches(1.25), bw - Inches(0.15), Inches(5.95), 14.5, 7)
    image_fit(s, image, bw + Inches(0.05), Inches(1.2), SW - bw - Inches(0.3), Inches(6.0))
    notes(s, note); return s


SHARED = [
    ("1  Raw files: CogLoad (BIDS). 12 subjects x 2 sessions x 4 tasks (colour, n-back, rotation, "
     "switch) = 96 recordings @ 1200 Hz; 64 EEG + ECG1/2 + GSR1/2 + respiration. Load is fixed per BLOCK "
     "(blocks alternate Easy/High); each session has a ~30 s resting baseline.", "sub"),
    ("2  Preprocessing (preprocessing_10072026.py): EEG band-passed 0.5-40 Hz (MNE FIR), A1/A2 dropped; "
     "ICA removes eye + cardiac components, the eye components KEPT as EOG_vertical/EOG_horizontal; "
     "ECG/GSR/respiration left UNFILTERED (neurokit2 cleans them at extraction); GSR -> GSR1 and the "
     "cleaner ECG lead selected by the metric detector; R-peaks via neurokit2 (Kubios).", "sub"),
    ("3  Windowing: features computed per NON-OVERLAPPING window inside each block (genuine single-window; "
     "this result uses the window size stated below).", "sub"),
    ("4  Features (extract_eeg_10072026.py, extract_physio_10072026.py): EEG = 62-channel theta/alpha/beta "
     "band power (mne psd_array_welch) + 5 workload summaries; physiology = 22 neurokit2 features. "
     "Full catalogue on the feature slides.", "sub"),
    ("5  Baseline: EEG band powers in dB vs that session's 30 s rest (10*log10(trial/baseline)); ratios "
     "and physiology baseline-subtracted (removes fixed per-person offsets).", "sub"),
]


def methods(title, specific, note="", hidden=False):
    s = new(hidden); header(s, title, "PIPELINE", AMBER)
    _tf(s.shapes.add_textbox(Inches(0.5), Inches(1.12), SW - Inches(1.0), Inches(0.35)),
        "How this result is produced - the full path:", 14, AMBER, True)
    items = list(SHARED) + [("This analysis:", "hd")] + [(t, "sub") for t in specific]
    bullet_box(s, items, Inches(0.55), Inches(1.55), SW - Inches(1.1), Inches(5.7), 12.5, 4)
    notes(s, note); return s


# =====================================================================================
# DECK
# =====================================================================================
title_slide("Decoding cognitive load from multimodal EEG + physiology",
            "How well does an Easy-vs-High load signal generalise across subjects, tasks and sessions - "
            "and can it run in real time?",
            "CogLoad dataset  |  12 subjects x 2 sessions x 4 tasks = 96 recordings  |  EEG + ECG + GSR + respiration")

plain("The question and the plan", [
    "Goal: detect cognitive load (Easy vs High) from brain + body signals and test whether the signal is "
    "GENERAL (transfers across people, tasks, days) or specific.",
    "Why it matters: a general, real-time load index enables adaptive interfaces, training and safety "
    "monitoring; a task-specific one only works where it was trained.",
    "Order of this talk: (1) the full pipeline and its decisions; (2) results, each preceded by the exact "
    "steps and choices behind it; (3) reasoned future directions.",
    ("Pipeline at a glance:  raw recordings -> preprocessing (EEG + physiology) -> feature extraction -> "
     "leak-free decoding -> generalisation tests.", "sub")],
    note="Headline: a modest but real, low-dimensional EEG load signal generalises across subjects "
         "(with per-subject normalisation) but not across tasks; data-handling choices (channel selection, "
         "window size, causal normalisation) materially shape the honest numbers.")

# ---------------- PART 1: PIPELINE ----------------
divider("Part 1 - The pipeline", "Dataset, data handling, preprocessing, features (full catalogue), decoding, generalisation")

plain("Dataset: CogLoad", [
    "12 subjects (IDs 001-013, no 006), 2 sessions each (a, b), 4 tasks per session (colour, n-back, "
    "rotation, switch) -> 96 recordings.",
    "Simultaneous EEG (64 channels), ECG (2 leads), GSR/EDA (2 sensors), respiration; 1200 Hz.",
    "Cognitive load is set per BLOCK: long runs of trials share one label (Easy or High); blocks "
    "alternate within a recording (e.g. E,H,H,E,E,H,H,E).",
    "Each session includes a ~30 s resting baseline, used as a per-session reference for every feature."],
    tag="PIPELINE", tagcolor=AMBER)

plain("Data handling: labels, blocks and splits", [
    "Load is fixed per block, so neighbouring trials are correlated -> ALL evaluation holds out WHOLE "
    "BLOCKS (block-grouped, stratified cross-validation).",
    "Two analysis levels: single 8 s trial windows, and block level (a block summarised by its windows).",
    "Generalisation splits are leak-free by construction: cross-subject, cross-task and cross-session "
    "never let train and test share the held-out unit.",
    "Behaviour (per-trial accuracy + reaction time) kept alongside, to validate the design label against "
    "how hard each block actually was."], tag="PIPELINE", tagcolor=AMBER)

plain("Preprocessing", [
    "EEG (MNE): band-pass 0.5-40 Hz (FIR); drop A1/A2 ear references; ICA removes eye + cardiac "
    "components. The eye components are KEPT as EOG_vertical / EOG_horizontal channels (blinks become a "
    "usable signal, not just noise).",
    "Physiology (ECG / GSR / respiration): NOT filtered in preprocessing - each is cleaned by neurokit2 "
    "AT feature extraction (that is where their band-pass / low-pass happens).",
    "R-peaks detected with neurokit2 (Kubios-corrected).",
    "GSR and ECG each have two sensors - only the good one is kept (metric-based detector; see the "
    "channel-integrity result)."], tag="PIPELINE", tagcolor=AMBER,
    note="Be precise on filtering: EEG filtered in preprocessing; physiology filtered only inside "
         "neurokit's clean functions at extraction.")

plain("Feature catalogue - EEG (191 features)", [
    ("All EEG features: mne.time_frequency.psd_array_welch on EEG downsampled 1200 -> 300 Hz; expressed "
     "in dB relative to the session's 30 s rest (10*log10(trial/baseline)).", "hd"),
    "Per channel, for all 62 EEG channels (after dropping A1/A2): theta_power (4-8 Hz), alpha_power "
    "(8-13 Hz), beta_power (13-30 Hz)  ->  62 x 3 = 186 features. Welch config n_per_seg = 0.5*fs.",
    "5 workload summaries (workload PSD: Welch n_per_seg = 2*fs, 50% overlap, n_fft = 8*fs):",
    ("workload_frontal_theta_power = mean theta over Fz, FCz, Cz.", "sub"),
    ("workload_posterior_alpha_power = mean alpha over Pz, P3, P4, POz, Oz, O1, O2.", "sub"),
    ("workload_low_beta_power = mean 13-20 Hz over FC1, FCz, FC2, C1, Cz, C2 (fronto-central).", "sub"),
    ("workload_theta_alpha_ratio = frontal_theta / posterior_alpha (linear ratio).", "sub"),
    ("workload_engagement_index = Pope (1995) beta/(alpha+theta) over Cz, Pz, P3, P4, POz (linear).", "sub")],
    tag="PIPELINE", tagcolor=AMBER,
    note="This is the 'reconstruct it yourself' slide for EEG: exact channels, bands, function and PSD config.")

plain("Feature catalogue - physiology + ocular (22 features)", [
    ("All neurokit2 (extract_physio_10072026.py); each signal processed once over the recording, then "
     "sliced per window; baseline-subtracted vs the session rest.", "hd"),
    "ECG - nk.ecg_clean -> nk.ecg_peaks(correct_artifacts=True) R-peaks; RR = diff(R-peaks)/fs, HR = "
    "60/RR:  ecg_mean_RR, ecg_std_RR, ecg_mean_HR, ecg_std_HR, ecg_HRV_RMSSD (rms of successive RR diffs), "
    "ecg_HRV_pNN50 (% |RR diff| > 50 ms).",
    "Respiration - nk.rsp_process:  resp_rate_per_min, resp_rate_std, resp_respiration_amplitude.",
    "GSR/EDA - nk.eda_clean -> nk.eda_phasic (tonic + phasic) -> nk.eda_peaks (SCRs):  gsr_mean_SCL, "
    "gsr_std_SCL, gsr_slope_SCL (linear slope of tonic), gsr_SCR_count, gsr_mean_SCR_amplitude "
    "(trough-to-peak), gsr_SCR_area (sum of amplitudes), gsr_mean_SCR_latency (mean inter-peak), "
    "gsr_SCR_area_AUC (integral of the phasic signal).",
    "Ocular - from the kept eye ICs; nk.eog_clean -> nk.eog_findpeaks on EOG_vertical for blinks:  "
    "eog_blink_count, eog_blink_rate (blinks/min), eog_blink_mean_amplitude; and from EOG_horizontal:  "
    "eog_heog_std, eog_heog_range."], tag="PIPELINE", tagcolor=AMBER,
    note="Physiology 'reconstruct it yourself' slide: exact neurokit function per signal and per feature; "
         "EOG_vertical drives blinks, EOG_horizontal drives lateral eye movement.")

plain("Decoding framework and its three decisions", [
    "Model: linear SVM (C = 1), BALANCED accuracy (chance = 0.50); whole blocks held out.",
    "Decision 1 - normalisation: pooled z-score barely generalises; PER-SUBJECT normalisation (z-score "
    "each recording by its own statistics) or resting-baseline correction unlocks cross-subject transfer.",
    "Decision 2 - real time: each test window z-scored using ONLY past windows (causal, no peeking); "
    "training recordings use full offline statistics.",
    "Decision 3 - window size: swept 2 s -> whole block to find the best per regime."],
    tag="PIPELINE", tagcolor=AMBER)

plain("Generalisation regimes we test", [
    "Within-recording: train and test inside one recording (whole blocks held out).",
    "Cross-subject (LOSO): test one subject, train on the others (same task).",
    "Cross-task (LOTO): test one task, train on the others.",
    "Cross-session: train one day, test the other day (same subject + task).",
    "Pairwise 96x96: train on ONE recording, test on ONE other - a full transfer matrix, later sliced by "
    "the subject / task / session relationship."], tag="PIPELINE", tagcolor=AMBER)

# ---------------- PART 2: RESULTS ----------------
divider("Part 2 - Results", "Each result is preceded by the full step-by-step path that produced it")

methods("Group-level load markers", [
    "6  For every feature, High vs Easy is compared within each recording and paired across the "
    "session-a subjects (paired statistics, effect sizes).",
    "7  The EEG spectrum is split into periodic vs aperiodic (1/f) parts with FOOOF, to prove the alpha "
    "effect is genuinely oscillatory and to read the aperiodic exponent.",
    "8  Each canonical workload marker is tested in its expected region (channels as in the EEG "
    "catalogue)."],
    note="'Is there any real load signal, and is it physiologically genuine' - before any decoding.")

result("Load has a robust, textbook neurophysiology", [
    "Posterior alpha DECREASES with load (strongest effect; genuinely periodic by FOOOF).",
    "Fronto-central low-beta DECREASES; theta rises for the switch task.",
    "The aperiodic 1/f exponent STEEPENS with load (broadband, arousal-related).",
    "Skin-conductance level (tonic GSR) RISES with load.",
    "=> a real but LOW-DIMENSIONAL signal - a few interpretable features carry most of it."],
    image=str(HERE / "_fooof_periodic_4panel.png"),
    note="Robust but literature-known; the novelty is how well this DECODES and GENERALISES (next).")

result("Load band-power across the session, per block (posterior alpha)", [
    "Per-block posterior-alpha (dB vs rest), one line per subject, session a; Easy (blue) / High (orange) "
    "blocks shaded.",
    "n-back: alpha is clearly LOWER on High blocks (2,3 and 6,7) and higher on Easy - the load effect is "
    "visible block by block.",
    "There is also a slow within-session drift on top of the Easy/High swing (addressed later)."],
    image=str(HERE / "_drift_blocks_workload_posterior_alpha_power.png"),
    note="This is the requested per-block band-power figure. Point at the n-back panel: alpha tracks the "
         "Easy/High shading.")

result("Same, for frontal-midline theta and fronto-central low-beta", [
    "Frontal-midline theta (Fz/FCz/Cz) and fronto-central low-beta (FC1/FCz/FC2/C1/Cz/C2), per block.",
    "The workload bands move with the Easy/High shading in the same block-by-block way, most clearly for "
    "n-back and switch.",
    "Together with posterior alpha, these are the three canonical load markers tracked here."],
    image=str(HERE / "_drift_blocks_workload_frontal_theta_power.png"),
    note="Show frontal theta; the low-beta figure (_drift_blocks_workload_low_beta_power.png) is the "
         "companion - flip to it if she wants all three.")

methods("Decoding load and the normalisation choice", [
    "6  Within-recording: leak-free block-CV (StratifiedGroupKFold, whole blocks held out) gives the "
    "single-recording ceiling; block level, balanced accuracy.",
    "7  Cross-subject (LOSO): the SAME model is run with pooled features vs per-subject normalisation vs "
    "resting-baseline correction - only the normalisation changes.",
    "8  All features (EEG + physiology), 8 s windows, linear SVM."],
    note="Why the naive cross-subject number is near chance and what fixes it.")

result("Load decodes - modestly - and per-subject normalisation unlocks transfer", [
    "Within-recording: ~0.53-0.55 overall; n-back strongest (~0.66).",
    "Cross-subject, POOLED features: ~0.50-0.55 (near chance).",
    "Cross-subject, PER-SUBJECT normalisation / baseline: up to ~0.65 at block level - the key gain.",
    "Cross-task: ~chance regardless - the hard wall.",
    "Reading: the load code sits on a per-person scale; remove the person offset and it transfers across "
    "people, but not across tasks."], image=str(HERE / "_gen_loso.png"),
    note="0.65 block-level cross-subject is the clean headline; the further first-block boost is a time "
         "confound and is NOT claimed.")

methods("What carries the signal", [
    "6  The same regimes are decoded with EEG-only, physiology-only, EOG-only and the full set, "
    "separately.",
    "7  Each single workload feature is then fed to the same model, and feature selection (mRMR / LASSO) "
    "is tested - to ask whether more features or a fancier model would help.",
    "8  8 s windows, block level, leak-free."],
    note="Answers 'do we need physiology / all 191 features / a more complex model?'")

result("EEG carries it; the signal is low-dimensional", [
    "EEG-only matches or beats the full set in every regime; physiology-only is ~chance at 8 s.",
    "A SINGLE feature (posterior-alpha suppression) rivals the full 191-feature model.",
    "Feature selection is neutral for accuracy - it argues for a SIMPLER model, not a better one.",
    "=> the ceiling is signal strength, not model or feature count."],
    image=str(HERE / "_feat_individual.png"),
    note="Physiology's contribution appears only at long windows (window-size result).")

methods("Choosing the right GSR / ECG channel", [
    "6  Each modality has two sensors. The OLD selector scored GSR by counting skin-conductance peaks, "
    "which rewards noise - so it kept the noisy sensor (GSR2 in 92/96).",
    "7  New detector: GSR by a physiological amplitude band + smoothness (onset-trimmed autocorrelation); "
    "ECG by R-peak SNR above the resting noise, tie-broken to ECG1.",
    "8  Per recording, a gain-error recording is rescaled (task + baseline) and reused; a truly dead one "
    "is masked. The pipeline was then re-preprocessed and re-decoded on the corrected channels."],
    note="A data-quality result: it changes which physiology we trust.")

result("The channel fix: real GSR recovered, honest physiology", [
    "GSR1 (the real sensor) now kept in all 96 recordings; the cleaner ECG lead chosen by SNR (92/96).",
    "4 recordings truly corrupt (masked); the gain-error recordings rescaled and reused.",
    "Left: the chosen GSR1 is real skin conductance; the discarded GSR2 is ~1000x smaller noise (shown "
    "on an identical y-axis).",
    "All downstream physiology now uses the corrected channels."],
    image=str(HERE / "_chosen_vs_discarded" / "switch_01a.png"),
    note="This is why the physiology conclusions are now trustworthy.")

methods("Real-time decoding and the window-size sweep", [
    "6  Features re-extracted at a SINGLE window size at a time (2, 4, 8, 15, 30, 60 s and whole block) - "
    "a genuine single-window value, never averaged from smaller windows.",
    "7  Decoding is CAUSAL: each test window normalised using only PRECEDING windows (no peeking) - the "
    "exact information a live monitor would have; training recordings use full offline statistics.",
    "8  Every regime x feature set scored at every window size (window_sweep_decode_10072026.py)."],
    note="The deployable, honest setting; also reveals the physiology's time scale.")

result("Optimal window: 15-30 s within, 60 s+ across days; task transfer stays flat", [
    "Within-recording peaks at 15-30 s (~0.63); cross-session and cross-subject keep improving to 60 s / "
    "whole block (~0.66 / ~0.585).",
    "8 s (the default) is NOT the optimum for most regimes.",
    "Physiology only becomes useful at long windows (its slow HRV / GSR features need >= 30 s).",
    "Cross-task stays at chance at EVERY window."], image=str(WSR / "accuracy_vs_window.png"),
    note="Guidance: use EEG, longer window if allowed, physiology only for >= 30 s.")

methods("Generalisation dissected: the 96x96 pairwise matrix", [
    "6  Train on ONE recording, test on ONE other, for every ordered pair -> a full 96x96 matrix (rows = "
    "TRAIN, columns = TEST; diagonal undefined).",
    "7  The matrix is sliced by the (task, session, subject) relationship WITHOUT averaging: cross-session, "
    "cross-subject (per session and both), cross-task (by train task and by test task), within-recording.",
    "8  Colour is diverging, centred on chance (white = 0.50), full range (no clipping); fMRI convention "
    "(red = above chance)."],
    note="Most granular view - individual recordings.")

result("Pairwise transfer: n-back carries and transfers best", [
    "The n-back block is clearly above chance (red) as both trainer and test; colour / switch hover at "
    "chance; rotation weakest.",
    "Cross-subject: training on all other subjects (LOSO) beats a single-recording trainer.",
    "Cross-task blocks are at chance for every pairing - the load code is largely task-specific.",
    "n-back transfers better within session a (the first day)."],
    image=str(WSR / "pairwise_w8_full_redhigh.png"), big=True,
    note="Red = above chance (fMRI convention). n-back rows/columns stand out; cross-task blocks pale.")

result("Sub-matrices: where transfer lives (and where it doesn't)", [
    "Cross-session (shown): only n-back transfers across days (its cross-session quadrants are red).",
    "Within-recording: n-back 0.66, colour 0.62, switch 0.60, rotation 0.49 - rotation is barely "
    "separable even within one recording.",
    "The task with the cleanest within-recording signal (n-back) is the one that transfers across "
    "subjects and days - a consistent ordering."],
    image=str(SUBR / "1_crosssession_bytask.png"),
    note="Red = above chance. The within-recording bars figure is the diagonal made visible.")

methods("Is it load, or just time-on-task / fatigue?", [
    "6  Later High blocks fall later in a session, so a 'load' effect could be fatigue - we test the "
    "markers against block POSITION and time.",
    "7  Each block is expressed vs THAT session's rest (removes per-session offset) and session a vs "
    "session b are compared; the neural change is correlated with behaviour (accuracy drop, RT change) "
    "per recording.",
    "8  Robust (median) group statistics."],
    note="A scientific-validity check the PI will probe.")

result("Load dissociates from fatigue; within-session drift RESETS each day", [
    "The alpha / low-beta load effects separate cleanly from time-on-task; the design label is a valid "
    "(noisy) proxy for load.",
    "There IS a within-session drift (habituation), but it RESETS at the start of session b and re-runs "
    "(dampened) - a within-day process, not across-day accumulation.",
    "The late-block change is mostly time / position, not learning-driven load - so we do not over-claim "
    "the matched-first-block boost."], image=str(HERE / "_cross_session_restref.png"),
    note="Why we report the ALL-blocks cross-subject number, not the time-confounded first-block one.")

methods("Can we push cross-task transfer?", [
    "6  Cross-task is at chance for a LINEAR model. Test whether a NON-LINEAR model captures a shared, "
    "task-general load representation.",
    "7  Extra-Trees (randomised-tree ensemble) vs the linear SVM, same features, same leak-free splits; "
    "also compared against domain-adaptation (TJM, optimal transport).",
    "8  Cross-task and cross-subject-and-cross-task regimes."],
    note="The one method that moved the hard cross-task wall.")

result("A non-linear model rescues cross-task transfer", [
    "Extra-Trees lifts cross-task from ~0.52 to ~0.62 (significant); the linear model and "
    "domain-adaptation methods stayed at chance.",
    "Interpretation: a task-general load representation EXISTS but is non-linear across tasks.",
    "The most promising lead for the general-load goal."], image=str(HERE / "_fig68_extratrees.png"),
    note="Bridge to future work on task-invariant representations.")

# ---------------- SUMMARY + FUTURE ----------------
plain("Summary of findings", [
    "Load has a robust, low-dimensional EEG signature (posterior alpha down, fronto-central low-beta down, "
    "steeper 1/f); GSR rises but adds little at short windows.",
    "It decodes modestly and GENERALISES ACROSS SUBJECTS with per-subject normalisation (~0.65 block), but "
    "NOT across tasks (chance) - a non-linear model recovers ~0.62 cross-task.",
    "EEG carries essentially all of it; the ceiling is signal strength, not model complexity.",
    "Window size and channel selection materially change the honest numbers; the whole pipeline now runs "
    "CAUSALLY (real-time) on corrected channels.",
    "n-back is the most decodable and transferable task; rotation the least."])

divider("Future directions", "Reasoned from the results above, with literature")

plain("Future directions (1/2)", [
    "1. Crack cross-task transfer with task-INVARIANT representations: the non-linear rescue "
    "(0.52 -> 0.62) shows a shared code exists - pursue domain-adversarial / representation learning that "
    "removes task-specific variance, and test the aperiodic 1/f exponent as a task-general arousal index "
    "[Gao et al. 2017; Waschke et al. 2021; Wu et al. 2022].",
    "2. Replace the block-position label with a GRADED, behaviour- or pupil-driven load target (RT, "
    "accuracy, pupil diameter) to avoid circularity and expose graded structure "
    "[Beatty 1982; van der Wel & van Steenbergen 2018].",
    "3. Multi-timescale fusion: physiology only helped at >= 30 s - combine fast EEG with slow HRV / GSR "
    "in a hierarchical model rather than one window [Thayer et al. 2009; Borghini et al. 2014]."])

plain("Future directions (2/2)", [
    "4. Light per-task calibration: cross-subject WITHIN a task works, cross-task does not - a short "
    "per-task calibration (few-shot) is the pragmatic route to a deployable monitor [Zanini et al. 2018].",
    "5. Real-time online adaptation: the causal pipeline is deployable; add within-session drift "
    "correction and validate on a trial-by-trial random-difficulty n-back (not block-wise).",
    "6. Better physiology: compute EDA phasic / SCR and cardio-respiratory coupling properly, now that "
    "the correct GSR channel is used.",
    "7. Explain the task ordering: why n-back transfers and rotation does not (engagement, motor "
    "confounds) - guides which tasks a general model should train on."])

plain("References", [
    "Gao, Peterson & Voytek (2017), NeuroImage - inferring E:I balance from the 1/f slope.",
    "Waschke et al. (2021), eLife - aperiodic EEG tracks arousal / behavioural variability.",
    "Wu et al. (2022), IEEE TPAMI - transfer learning for EEG-based BCIs (review).",
    "Zanini et al. (2018), IEEE TBME - Riemannian alignment for cross-session / subject EEG.",
    "Beatty (1982), Psychological Bulletin - pupillometry and processing load.",
    "van der Wel & van Steenbergen (2018), Psychon. Bull. Rev. - pupil dilation and cognitive control.",
    "Thayer et al. (2009), Neurosci. Biobehav. Rev. - neurovisceral integration (HRV and cognition).",
    "Borghini et al. (2014), Neurosci. Biobehav. Rev. - EEG / physiology of mental workload and fatigue.",
    "Pope, Bogart & Bartolome (1995), Biol. Psychology - the engagement index; Klimesch (1999); "
    "Gevins & Smith (2003); Cavanagh & Frank (2014) - alpha / theta workload markers."])

# ---------------- APPENDIX (HIDDEN) ----------------
divider("Appendix", "Supporting analyses (hidden in the main flow)")._element.set("show", "0")
result("Appendix: fronto-central low-beta per block", [
    "Companion to the posterior-alpha and frontal-theta per-block figures.",
    "Low-beta (FC1/FCz/FC2/C1/Cz/C2) decreases on High blocks, most clearly for n-back."],
    image=str(HERE / "_drift_blocks_workload_low_beta_power.png"), hidden=True)
plain("Appendix: pipeline validated on simulated ground-truth", [
    "Independent 1200 Hz biosignal simulations with known feature values run BLIND through the extractor: "
    "204/204 features matched ground truth to machine precision.",
    "Confirms extraction correctness; small spectral-leakage deviations are expected, not bugs."],
    hidden=True, tag="PIPELINE", tagcolor=AMBER)
result("Appendix: feature selection is neutral", [
    "mRMR / LASSO / workload-5 vs no selection: no method dominates for accuracy; selection stability is "
    "low. Confirms the low-dimensional, simple-model reading."],
    image=str(HERE / "_feat_individual.png"), hidden=True)
result("Appendix: domain-adaptation did not help", [
    "TJM (MMD + reweighting), baseline-similarity voting and optimal transport all stayed at chance for "
    "cross-task - only the non-linear model moved it. Motivates representation learning."],
    image=str(HERE / "_fig70_tjm.png"), hidden=True)
result("Appendix: within-session detrend", [
    "Per-recording linear detrend vs block position helps within / cross-subject a little (+0.09 / +0.03), "
    "not cross-task; consistent with drift being a within-day process."],
    image=str(HERE / "_detrend_generalization.png"), hidden=True)

prs.save(str(OUT))
print("saved", OUT.name, "with", len(prs.slides._sldIdLst), "slides")
