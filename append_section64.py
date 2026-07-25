"""append_section64.py
Section 64: stimulus-locked event-related potentials (ERPs), Easy vs High. Fully self-contained,
explicit opening paragraph (NO cross-references). Reads _erp_data.npz (per-subject region ERPs) and
computes windowed-amplitude Wilcoxon stats; embeds _erp_parietal.png / _erp_frontal.png.
NON-DESTRUCTIVE (appends; guards if present).
"""
import sys
import numpy as np
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from scipy.stats import wilcoxon
import docx
from docx.shared import Pt, Inches

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
TASKS = ["color", "nback", "rotation", "switch"]
TDISP = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
REGIONS = ["centro-parietal (P300)", "frontal-midline"]
WINDOWS = [("P300 300-500 ms", 300, 500), ("late 500-800 ms", 500, 800)]


def load_erp():
    d = np.load(HERE / "_erp_data.npz", allow_pickle=True)
    times = d["times"]; keys = d["keys"]; vals = d["vals"]
    rec = {}
    for i in range(len(keys)):
        k = tuple(keys[i]) if np.ndim(keys[i]) else keys[i]
        rec[(str(k[0]), str(k[1]), str(k[2]), int(k[3]))] = np.asarray(vals[i], float)
    return times, rec


def win_stat(times, rec, task, region, lo, hi):
    m = (times * 1000 >= lo) & (times * 1000 <= hi)
    easy = [rec[k][m].mean() for k in rec if k[1] == task and k[2] == region and k[3] == 0]
    high = [rec[k][m].mean() for k in rec if k[1] == task and k[2] == region and k[3] == 1]
    n = min(len(easy), len(high))
    if n < 2:
        return None
    e = np.array(easy[:n]); h = np.array(high[:n]); diff = h - e
    p = float(wilcoxon(diff)[1]) if np.any(diff) else 1.0
    return round(e.mean(), 2), round(h.mean(), 2), round(diff.mean(), 2), round(p, 3), int((diff > 0).sum()), n


def main():
    times, rec = load_erp()
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("64.") for p in d.paragraphs):
        raise SystemExit("Section 64 already present.")

    def bold(t): p = d.add_paragraph(); p.add_run(t).bold = True
    def normal(t): d.add_paragraph(t, style="Normal")
    def stephead(n, t): p = d.add_paragraph(); p.add_run(f"Step {n} - {t}").bold = True
    def sub(num, title, text):
        p = d.add_paragraph(); p.add_run(f"{num}  ").bold = True
        if title: p.add_run(f"{title}: ").bold = True
        p.add_run(text); p.paragraph_format.left_indent = Pt(20)
    def table(h, rows):
        t = d.add_table(rows=1, cols=len(h)); t.style = "Light Grid Accent 1"
        for i, x in enumerate(h): t.rows[0].cells[i].text = x
        for r in rows:
            c = t.add_row().cells
            for i, v in enumerate(r): c[i].text = str(v)
    def cap(s): p = d.add_paragraph(s); p.runs[0].font.size = Pt(9); p.runs[0].italic = True
    def img(name, w=6.2):
        fp = HERE / name
        if fp.exists(): d.add_picture(str(fp), width=Inches(w))

    d.add_heading("64. Stimulus-locked event-related potentials (ERPs): is there an evoked Easy-vs-High "
                  "difference (e.g. a P300 change)?", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "BIDS-format EEG recordings (Subjects/bids_edf/sub-0XX/ses-Y/eeg/"
        "*_eeg.edf) at 1200 Hz, 64 EEG (10-20 layout) + 2 ECG + 2 GSR + 1 Respiration.")
    sub("1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions x 4 tasks = 96 recordings, both "
        "sessions pooled per subject to increase the number of averaged epochs.")
    sub("1.3", "Labels", "Easy/High load is fixed per block (order E,H,H,E,E,H,H,E); every test "
        "stimulus inherits its block's load level, so each stimulus is an Easy or a High trial.")

    stephead(2, "Preprocessing  (batch_preprocessed_data_25062026)")
    sub("2.1", "EEG cleaning", "standard_1020 montage, drop A1/A2 (62 EEG); zero-phase FIR (Hamming) "
        "band-pass 0.5-40 Hz; pyprep bad-channel interpolation; average reference; FastICA removal of "
        "cardiac/ocular/muscle components. The ocular ICs are removed from the EEG (blinks would "
        "otherwise dominate a frontal ERP).")
    sub("2.2", "Filter caveat", "the 0.5 Hz high-pass is fine for the mid-latency components analysed "
        "here (P2/N2/P300) but attenuates the slowest components (CNV, late positive potential); a "
        "faithful slow-component ERP would need a 0.1 Hz high-passed re-preprocess.")

    stephead(3, "Windowing / segmentation - the ERP epoch")
    sub("3.1", "Epoch", "the EEG is downsampled 1200 -> 300 Hz, then for each test stimulus a "
        "stimulus-locked epoch from -200 ms to +800 ms is cut (this stays inside the ~2-4 s "
        "inter-stimulus interval, so the next stimulus's response never overlaps).")
    sub("3.2", "Practice", "practice/training stimuli are excluded; only test-block stimuli are epoched.")

    stephead(4, "Feature extraction - the region ERP")
    sub("4.1", "What an ERP is", "the event-related potential is the average of the stimulus-locked "
        "epochs; averaging cancels activity that is not phase-locked to the stimulus and reveals the "
        "evoked response (the sequence of components P1/N1, P2, N2, P300, ...).")
    sub("4.2", "Regions", "two region-mean ERPs are formed by averaging channels: CENTRO-PARIETAL "
        "(Pz/CPz/CP1/CP2/P1/P2) - the site of the P300/P3b - and FRONTAL-MIDLINE (Fz/FCz/Cz) - the site "
        "of frontal negativities (N2). The P300 is the classic amplitude-graded index of "
        "stimulus-evaluation/resource allocation (Polich 2007; Kok 2001; Donchin & Coles 1988).")
    sub("4.3", "All stimuli", "every test stimulus is averaged (not target-vs-standard), so this is a "
        "stimulus-general ERP, not a rare-target P3b.")

    stephead(5, "Baseline / normalization")
    sub("5.1", "Pre-stimulus baseline", "each epoch is baseline-corrected by subtracting its own mean "
        "over the -200 -> 0 ms pre-stimulus period, so amplitudes are expressed relative to the moment "
        "just before the stimulus.")

    stephead(6, "This section's processing - Easy vs High ERPs")
    sub("6.1", "Per condition", "for each subject the epochs are averaged SEPARATELY for Easy and for "
        "High blocks, per region, giving one Easy ERP and one High ERP per subject.")
    sub("6.2", "Group waveform + SEM", "the group waveform is the mean across the 12 subjects, and the "
        "shaded band is +/-1 BETWEEN-SUBJECT SEM (the SD of the 12 subjects' ERPs at each time point "
        "divided by sqrt(12)) - the correct error for a group ERP (a trial-level SEM would be "
        "misleadingly tiny).")
    sub("6.3", "Windowed amplitude test", "to quantify the waveforms, each subject's mean amplitude is "
        "taken in a P300 window (300-500 ms) and a late window (500-800 ms), and High-minus-Easy is "
        "tested across the 12 subjects with a Wilcoxon signed-rank test, per task and region.")

    stephead(7, "Statistics")
    sub("7.1", "No decoding here", "this is a group-level evoked-response analysis (waveforms + a "
        "windowed Wilcoxon), not a single-trial classifier; chance is not defined by an accuracy but by "
        "the null of no Easy/High amplitude difference.")

    d.add_heading("64.1  The waveforms", level=2)
    img("_erp_parietal.png"); cap("Figure 64.1a: centro-parietal (P300) ERP by task, Easy vs High, "
                                  "shaded +/-1 between-subject SEM.")
    img("_erp_frontal.png"); cap("Figure 64.1b: frontal-midline ERP by task, Easy vs High.")

    d.add_heading("64.2  Windowed amplitude, Easy vs High (uV; Wilcoxon across 12 subjects)", level=2)
    for region in REGIONS:
        d.add_paragraph().add_run(region + ":").bold = True
        rows = []
        for task in TASKS:
            row = [TDISP[task]]
            for _, lo, hi in WINDOWS:
                r = win_stat(times, rec, task, region, lo, hi)
                row.append(f"E {r[0]} / H {r[1]} / d {r[2]:+} (p={r[3]})" if r else "-")
            rows.append(row)
        table(["Task", "P300 300-500 ms", "late 500-800 ms"], rows)
    cap("Table 64.2: mean amplitudes (E=Easy, H=High, d=High-Easy) and the Wilcoxon p of the "
        "per-subject High-Easy difference. A negative d in the P300 window would be the classic "
        "load-related P300 REDUCTION; a positive sustained d is a larger evoked/sustained positivity "
        "under load.")

    d.add_heading("64.3  Interpretation", level=2)
    normal(
        "The evoked responses are clean (a clear centro-parietal positivity peaking ~300-500 ms in "
        "every task), and the windowed tests reveal a consistent - but NOT textbook - pattern. The "
        "classic prediction, a SMALLER P300 under higher load (Polich 2007; Kok 2001), does not appear "
        "anywhere: no task shows a significant P300 reduction. Instead, every SIGNIFICANT effect is a "
        "High-GREATER-than-Easy SUSTAINED POSITIVITY, concentrated in the LATE window (500-800 ms) "
        "rather than at the P300 peak. It is clearest in n-back, significant in both windows "
        "(centro-parietal P300 +0.66 uV p=0.007; late +0.92 uV p=0.001; frontal late +0.41 uV "
        "p=0.002); colour shows a significant late frontal positivity (+0.56 uV p=0.012) and a "
        "near-significant late centro-parietal one (+0.54 uV p=0.052); switch is marginal late (+0.39 "
        "uV p=0.064); and rotation is flat in every window, matching its lack of any decodable load "
        "signal. The key observation is the TIMING: the load-related differences are late and "
        "sustained, not sharpened or reduced early evoked peaks. This converges with the rest of the "
        "study - the decodable load signal behaves like a sustained (tonic) LEVEL that persists across "
        "the trial rather than a phasic, stimulus-locked event; even time-locked to the stimulus, what "
        "differs by load is a slow positivity within the epoch, not the P300 component itself. Two "
        "caveats bound the claim: the 0.5 Hz high-pass attenuates genuinely slow potentials (a 0.1 Hz "
        "re-preprocess would render the late/sustained component more faithfully and might strengthen "
        "exactly these late effects), and averaging ALL stimuli (not rare targets) makes this a "
        "stimulus-general ERP, not an oddball P3b. Net: there IS a real, significant evoked-window load "
        "effect, but it is a LATE SUSTAINED POSITIVITY (largest in n-back), not the classic P300 "
        "amplitude change - again pointing to a tonic rather than phasic load signal. (References: "
        "Polich 2007 Clin Neurophysiol; Kok 2001 Psychophysiology; Donchin & Coles 1988 Behav Brain "
        "Sci.)")

    try:
        d.save(str(DOC)); print("Appended section 64.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
