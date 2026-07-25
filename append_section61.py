"""append_section61.py
Section 61: separating cognitive-load EEG markers (posterior alpha, frontal-midline theta,
fronto-central low-beta) from time-on-task / fatigue. Fully self-contained opening paragraph with
NO cross-references to other sections. Reads _fatigue_all_results.json; embeds the 4 figures.
NON-DESTRUCTIVE: appends only; guards if already present.
"""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
from docx.shared import Pt, Inches

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.load(open(HERE / "_fatigue_all_results.json"))
CN = {0: "Easy", 1: "High"}


def gfmt(g, direction):
    """direction 'neg' (load lowers marker) or 'pos' (load raises marker)."""
    k = g["n_neg"] if direction == "neg" else g["n_pos"]
    return f"{g['gap']:+.3f} dB (p={g['p']:.3f}; {k}/{g['n']})"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("61.") for p in d.paragraphs):
        raise SystemExit("Section 61 already present.")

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
        for r in rows:
            c = t.add_row().cells
            for i, v in enumerate(r):
                c[i].text = str(v)
        return t

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9); p.runs[0].italic = True

    def img(name, w=6.0):
        f = HERE / name
        if f.exists():
            d.add_picture(str(f), width=Inches(w))

    d.add_heading("61. Separating cognitive-load EEG markers from time-on-task / fatigue: "
                  "posterior alpha, frontal-midline theta and fronto-central low-beta", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "BIDS-format EEG recordings (Subjects/bids_edf/sub-0XX/ses-Y/"
        "eeg/*_eeg.edf) at 1200 Hz with 69 channels - 64 EEG in the 10-20 layout (including the "
        "A1/A2 ear references and F9/F10) plus 2 ECG, 2 GSR and 1 Respiration; only the EEG is used.")
    sub("1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions (ses-a, ses-b) x 4 tasks "
        "(color, n-back, rotation, switch) = 96 recordings, all used here.")
    sub("1.3", "Labels", "Easy/High cognitive load is fixed per block; the block order is "
        "E,H,H,E,E,H,H,E. Easy blocks fall at positions 1,4,5,8 and High blocks at 2,3,6,7, so each "
        "condition averages to block-position 4.5 - i.e. condition is balanced against LINEAR "
        "time-on-task by design, so a monotonic session drift cannot by itself create an Easy/High "
        "difference.")

    stephead(2, "Preprocessing  (preprocessing_25062026.py -> batch_preprocessed_data_25062026)")
    sub("2.1", "Montage / ear references", "rename the g.tec 'FP*' labels to 'Fp*', apply the "
        "standard_1020 montage, and drop the A1/A2 ear references (no scalp position); 62 EEG "
        "channels remain.")
    sub("2.2", "Filtering", "the EEG is band-pass filtered 0.5-40 Hz with a zero-phase FIR "
        "(Hamming-window) filter; the physiological channels are left unfiltered and are not used here.")
    sub("2.3", "Bad channels", "detect noisy EEG channels with pyprep (NaN/flat, deviation, "
        "correlation) and interpolate them.")
    sub("2.4", "Reference", "apply an average EEG reference across the clean channels.")
    sub("2.5", "ICA artifact removal", "fit FastICA on a 300 Hz-downsampled, 1 Hz high-passed copy "
        "(components = the PCA dimensions explaining 99% of EEG variance, up to 3000 iterations), "
        "automatically exclude cardiac, ocular and muscle components, and apply back to the full-rate EEG.")

    stephead(3, "Windowing / segmentation")
    sub("3.1", "Trials", "an 8-second window starts at each test stimulus (practice stimuli dropped); "
        "a window is skipped if a block boundary falls inside it, so no window spans two blocks. EEG "
        "downsampled 1200 -> 300 Hz.")
    sub("3.2", "Region-mean signals", "two region-mean time series per window - a posterior region "
        "(Pz, P3, P4, POz, Oz, O1, O2) and a frontal-midline region (Fz, FCz, Cz) - for the sub-band, "
        "peak-frequency and complexity measures below.")
    sub("3.3", "Spectra", "band powers use a Welch PSD with a 2 s Hamming sub-segment, 50% overlap "
        "and an 8 s FFT length.")

    stephead(4, "Feature extraction")
    sub("4.1", "The three workload markers (dB vs rest)", "posterior alpha = mean 8-13 Hz over "
        "Pz/P3/P4/POz/Oz/O1/O2 (falls under load); frontal-midline theta = mean 4-8 Hz over Fz/FCz/Cz "
        "(rises under load); fronto-central low-beta = mean 13-20 Hz over FC1/FCz/FC2/C1/Cz/C2 (falls "
        "under load).")
    sub("4.2", "Alpha sub-bands", "posterior LOWER alpha (8-10 Hz) and UPPER alpha (10-13 Hz) power, "
        "computed by integrating the posterior region-mean PSD over each sub-band (dB), to separate "
        "alertness-related (lower) from task-related (upper) alpha.")
    sub("4.3", "Individual alpha frequency (IAF)", "the posterior alpha peak in 7-13 Hz summarised by "
        "its centre-of-gravity (sum f*P / sum P), a robust estimate of the alpha peak frequency.")
    sub("4.4", "Complexity (fatigue covariates)", "sample entropy (embedding m=2, tolerance r=0.2xSD) "
        "and Higuchi fractal dimension (kmax=10) of the posterior and frontal region-mean signals - "
        "used ONLY as fatigue/time covariates in the residualization, since EEG complexity decreases "
        "with drowsiness.")

    stephead(5, "Baseline / normalization")
    sub("5.1", "Powers vs rest", "the three band-power markers and the two alpha sub-bands are "
        "expressed as 10*log10(trial / rest) in decibels, relative to that session's own resting "
        "baseline; the IAF and complexity measures are not baseline-corrected.")

    stephead(6, "This section's processing - the dissociation analyses")
    sub("6.1", "Parallel-drift", "for each marker, the mean per block position (1..8) split by "
        "condition; the SESSION DRIFT is the slope of the marker against block position and the LOAD "
        "effect is the High-vs-Easy gap. If both conditions drift together while the gap persists, "
        "load and time-on-task are separable.")
    sub("6.2", "IAF slowing", "the posterior alpha peak frequency across the 8 blocks; a DOWNWARD "
        "slope over the session is the classic drowsiness signature (alpha peak slowing).")
    sub("6.3", "Alpha sub-band split", "the load gap and the session drift computed separately for "
        "lower (8-10) and upper (10-13) alpha.")
    sub("6.4", "Residualization", "per recording, regress each marker on the fatigue/time axis - "
        "first block position alone (a leak-free detrend), then block position PLUS the four "
        "complexity features - and re-test whether the High-Easy gap survives on the residual.")
    sub("6.5", "Frontal theta in switch only", "repeat the theta load gap, its drift and a "
        "single-feature decoding restricted to the SWITCH task, where frontal-midline theta is "
        "expected to be most informative, to check whether it is useful there despite any drift.")

    stephead(7, "Statistics, decoding & folds")
    sub("7.1", "Group statistics", "for every gap, each subject's mean(High) - mean(Easy) is taken "
        "(after removing each recording's own mean) and the 12 per-subject differences are tested with "
        "a Wilcoxon signed-rank test; between-subject SEM = SD across the 12 subjects / sqrt(12).")
    sub("7.2", "Decoding (theta-switch)", "within-subject block-CV, StratifiedGroupKFold by block "
        "(n_splits = min(4, #Easy, #High)) inside each switch recording, frontal theta alone into a "
        "linear SVM (C=1) z-scored on the training fold only; balanced accuracy (chance 0.50), run both "
        "raw and with a LEAK-FREE per-fold block detrend (slope fit on the training blocks only).")

    # ---- 61.1 literature basis ----
    d.add_heading("61.1  The literature basis: predicted direction of each marker under load vs fatigue",
                  level=2)
    normal("Each marker was tested against a SPECIFIC prediction from the literature. A marker "
           "dissociates load from fatigue cleanly when the two push it in OPPOSITE directions.")
    table(["Marker", "Under cognitive LOAD", "Under FATIGUE / drowsiness", "Opposite dirs?"],
          [["Posterior alpha 8-13 Hz",
            "DOWN - desynchronization with attention/engagement (Pfurtscheller & Lopes da Silva 1999; Klimesch 1999)",
            "UP power + peak SLOWING (Oken et al. 2006; Craig et al. 2012)", "Yes"],
           ["Frontal-midline theta 4-8 Hz",
            "UP - working-memory load / cognitive control (Gevins et al. 1997; Jensen & Tesche 2002; Cavanagh & Frank 2014)",
            "UP - mental fatigue / drowsiness (Wascher et al. 2014; Craig et al. 2012)", "No (confounded)"],
           ["Fronto-central low-beta 13-20 Hz",
            "DOWN - beta ERD; active engagement suppresses 'status-quo' beta (Engel & Fries 2010; Pfurtscheller & Lopes da Silva 1999)",
            "classically DOWN with drowsiness (Oken et al. 2006) - but see the measured drift below",
            "Depends on the drift"]])
    cap("Table 61.1: the predicted-direction basis for the tests. This is also why posterior alpha "
        "was probed three ways: its power rising over the session (the fatigue axis; Oken 2006, "
        "Craig 2012) against the High<Easy gap (load desynchronization; Pfurtscheller & Lopes da "
        "Silva 1999, Klimesch 1999); its peak-frequency slowing (the drowsiness hallmark; Klimesch "
        "1999, Craig 2012, Angelakis et al. 2004); and the lower-vs-upper split (lower alpha = "
        "alertness, upper alpha = task-specific; Klimesch 1999).")

    # ---- 61.2 posterior alpha ----
    d.add_heading("61.2  Posterior alpha: power drift, alpha frequency, sub-bands and residualization",
                  level=2)
    ad = R["alpha_drift"]
    rows = [[str(b), CN[ad["profile"][str(b)]["cond"]],
             f"{ad['profile'][str(b)]['mean']:+.3f} +/- {ad['profile'][str(b)]['sem']:.3f}"]
            for b in range(1, 9)]
    table(["Block", "Condition", "Posterior alpha (dB vs rest)"], rows)
    cap(f"Table 61.2a: posterior alpha per block. Easy trend {ad['easy_slope']:+.3f}, High trend "
        f"{ad['high_slope']:+.3f}, overall drift {ad['overall_slope']:+.3f} dB/block (both drift UP). "
        f"Load gap (High-Easy) {gfmt(R['residual']['alpha']['raw'],'neg')}.")
    img("_fatigue_parallel_drift.png")
    cap("Figure 61.2a: posterior alpha across the session, Easy vs High blocks (a load 'sawtooth' "
        "riding on an upward fatigue ramp).")

    iaf = R["iaf"]
    table(["", "IAF (Hz)"],
          [["overall slope", f"{iaf['slope']:+.4f} Hz/block (no slowing)"],
           ["Easy", f"{iaf['easy']:.3f}"], ["High", f"{iaf['high']:.3f}"]])
    cap("Table 61.2b: individual alpha frequency (posterior 7-13 Hz centre-of-gravity). The slope is "
        "essentially flat - the drowsiness hallmark (alpha peak slowing) is ABSENT.")
    img("_fatigue_iaf.png")
    cap("Figure 61.2b: alpha peak frequency across the session (flat).")

    sbl, sbu = R["subband"]["lower"], R["subband"]["upper"]
    table(["Alpha sub-band", "Load gap (High-Easy)", "Session drift"],
          [["lower 8-10 Hz", gfmt(sbl, "neg"), f"{sbl['drift']:+.3f} dB/block"],
           ["upper 10-13 Hz", gfmt(sbu, "neg"), f"{sbu['drift']:+.3f} dB/block"]])
    cap("Table 61.2c: the load gap is present in both sub-bands but stronger/cleaner in UPPER alpha "
        "(the task-related band); the drift is broadband (not confined to lower alpha).")
    img("_fatigue_subband.png")
    cap("Figure 61.2c: load gap and session drift by alpha sub-band.")

    ra = R["residual"]["alpha"]
    table(["Removed from posterior alpha", "Load gap (High-Easy)"],
          [["nothing (raw)", gfmt(ra["raw"], "neg")],
           ["block position (leak-free detrend)", gfmt(ra["detrend"], "neg")],
           ["block + complexity (sampen, fd)", gfmt(ra["time_complexity"], "neg")]])
    cap("Table 61.2d: the alpha load gap is UNCHANGED by removing the linear session drift and "
        "SURVIVES the over-strict time+complexity control (complexity shares variance with alpha, so "
        "that regression removes some genuine load variance too).")

    # ---- 61.3 theta + low-beta ----
    d.add_heading("61.3  Frontal-midline theta and fronto-central low-beta", level=2)
    td, ld = R["theta_drift"], R["lowbeta_drift"]
    rows = [[str(b), CN[td["profile"][str(b)]["cond"]],
             f"{td['profile'][str(b)]['mean']:+.3f} +/- {td['profile'][str(b)]['sem']:.3f}",
             f"{ld['profile'][str(b)]['mean']:+.3f} +/- {ld['profile'][str(b)]['sem']:.3f}"]
            for b in range(1, 9)]
    table(["Block", "Condition", "Frontal theta (dB)", "Fronto-central low-beta (dB)"], rows)
    cap(f"Table 61.3a: theta drift {td['overall_slope']:+.3f} dB/block (flat); low-beta drift "
        f"{ld['overall_slope']:+.3f} dB/block (UP).")
    img("_fatigue_theta_beta.png", w=6.8)
    cap("Figure 61.3: frontal-midline theta (left) and fronto-central low-beta (right) across the "
        "session, Easy vs High blocks.")

    rt, rb = R["residual"]["theta"], R["residual"]["lowbeta"]
    table(["Marker", "raw load gap", "after detrend", "after time+complexity"],
          [["frontal theta (High-Easy)", gfmt(rt["raw"], "pos"), gfmt(rt["detrend"], "pos"),
            gfmt(rt["time_complexity"], "pos")],
           ["fronto-central low-beta (High-Easy)", gfmt(rb["raw"], "neg"), gfmt(rb["detrend"], "neg"),
            gfmt(rb["time_complexity"], "neg")]])
    cap("Table 61.3b: low-beta shows a strong, UNANIMOUS load suppression (all 12 subjects) that is "
        "completely independent of the session drift - the cleanest dissociation of the three. "
        "Frontal theta shows the predicted direction (High>Easy) but weakly and non-significantly "
        "overall; because theta rises under BOTH load and fatigue it is intrinsically the hardest to "
        "dissociate, though its drift here is flat so fatigue is not inflating it.")

    # ---- 61.4 theta for switch ----
    d.add_heading("61.4  Frontal-midline theta in the switch task only", level=2)
    ts = R["theta_switch"]
    table(["Test (switch task, frontal theta)", "Result"],
          [["load gap High-Easy (raw)", gfmt(ts["gap_raw"], "pos")],
           ["load gap High-Easy (after detrend)", gfmt(ts["gap_detrend"], "pos")],
           ["session drift", f"{ts['drift_slope']:+.3f} dB/block (flat)"],
           ["within-subject decoding, theta alone (raw)", f"{ts['acc_raw']:.3f}"],
           ["within-subject decoding, theta alone (leak-free detrend)", f"{ts['acc_detrend']:.3f}"]])
    cap("Table 61.4: in the switch task, frontal-midline theta IS a significant group-level load "
        "marker (High>Easy) and it is drift-independent (the switch theta drift is flat, and detrending "
        "leaves the gap identical). But it does NOT decode single trials (theta alone ~ chance). So it "
        "is useful for group-level inference in switch, not for single-trial decoding.")

    # ---- 61.5 synthesis ----
    d.add_heading("61.5  Interpretation", level=2)
    normal(
        "Across four analyses, the two POWER-SUPPRESSION markers dissociate cognitive load from "
        "time-on-task cleanly, and the balanced block design (Easy and High both average to "
        "block-position 4.5) already prevents a monotonic drift from creating an Easy/High "
        "difference. (1) Posterior alpha: both conditions drift UP over the session (a mild "
        "time-on-task rise; Oken et al. 2006, Craig et al. 2012) while High stays below Easy "
        f"throughout ({gfmt(ra['detrend'],'neg')}); removing the drift changes the gap by nothing, "
        "and the alpha PEAK FREQUENCY is flat, so the drift is NOT drowsiness (which would slow the "
        "peak; Klimesch 1999, Craig et al. 2012). The load effect is mildly concentrated in UPPER "
        "alpha, matching the alertness(lower)/task(upper) distinction (Klimesch 1999). (2) "
        "Fronto-central low-beta gives the cleanest dissociation: a strong, unanimous suppression "
        f"under load ({gfmt(rb['detrend'],'neg')}, all 12 subjects), consistent with beta ERD / "
        "suppression of 'status-quo' beta by active engagement (Engel & Fries 2010), while it drifts "
        "UP over the session (the opposite direction, and NOT the classic drowsiness-beta decrease), "
        "so the two are fully separable. (3) Frontal-midline theta is the hardest case because load "
        "and fatigue both raise it (Gevins et al. 1997; Jensen & Tesche 2002; Wascher et al. 2014); "
        "pooled over tasks its load effect is in the right direction but weak and non-significant. (4) "
        "Restricted to the SWITCH task, however, frontal theta becomes a significant, drift-"
        f"independent group-level load marker ({gfmt(ts['gap_detrend'],'pos')}) - useful for "
        "inference there - even though it still does not decode single trials (~0.51). The overall "
        "conclusion: the posterior-alpha and low-beta load effects are genuinely load-related and not "
        "explained by time-on-task or drowsiness; frontal theta is a weak, task-specific marker that "
        "is informative in switch. The one honest nuance is that the load response partially "
        "habituates as the session progresses (the High-Easy alpha gap narrows from the first to the "
        "second half), so load and time interact mildly rather than being wholly independent.")
    normal(
        "References: Pfurtscheller & Lopes da Silva 1999 (Clin Neurophysiol); Klimesch 1999 (Brain "
        "Res Rev); Jensen & Mazaheri 2010 (Front Hum Neurosci); Gevins et al. 1997 (Cereb Cortex); "
        "Jensen & Tesche 2002 (Eur J Neurosci); Cavanagh & Frank 2014 (Trends Cogn Sci); Wascher et "
        "al. 2014 (Biol Psychol); Craig et al. 2012 (Psychophysiology); Oken et al. 2006 (Clin "
        "Neurophysiol); Engel & Fries 2010 (Curr Opin Neurobiol); Pope et al. 1995 (Biol Psychol); "
        "Angelakis et al. 2004 (Clin Neurophysiol).")

    try:
        d.save(str(DOC))
        print("Appended section 61 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
