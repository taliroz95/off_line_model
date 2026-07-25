"""append_section65.py
Section 65: block-level phase-amplitude coupling (PAC) - frontal-theta phase -> parietal amplitude
(low-beta, high-beta, low-gamma), Tort MI + surrogate z, Easy vs High. Fully self-contained, explicit
opening paragraph (NO cross-references). Reads _pac_block_{lowbeta,highbeta,lowgamma}_results.json;
embeds the 3 plots. NON-DESTRUCTIVE (appends; guards if present).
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
TASKS = ["color", "nback", "rotation", "switch", "ALL"]
TDISP = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch", "ALL": "all tasks"}
BANDS = [("lowbeta", "low-beta 13-20 Hz"), ("highbeta", "high-beta 20-30 Hz"),
         ("lowgamma", "low-gamma 30-40 Hz")]


def load(band):
    fp = HERE / f"_pac_block_{band}_results.json"
    return json.load(open(fp)) if fp.exists() else None


def main():
    res = {b: load(b) for b, _ in BANDS}
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("65.") for p in d.paragraphs):
        raise SystemExit("Section 65 already present.")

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
    def img(name, w=5.6):
        fp = HERE / name
        if fp.exists(): d.add_picture(str(fp), width=Inches(w))

    d.add_heading("65. Cross-frequency coupling: does frontal-theta phase couple to parietal amplitude "
                  "more under load? (phase-amplitude coupling)", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "BIDS-format EEG recordings at 1200 Hz, 64 EEG (10-20) + physiology; "
        "12 subjects (001-013, no 006) x 2 sessions x 4 tasks = 96 recordings.")
    sub("1.2", "Labels", "Easy/High load fixed per block (order E,H,H,E,E,H,H,E); the coupling is "
        "computed per block, so each block is an Easy or a High observation.")

    stephead(2, "Preprocessing  (batch_preprocessed_data_25062026)")
    sub("2.1", "EEG", "standard_1020 montage, drop A1/A2 (62 EEG); zero-phase FIR (Hamming) band-pass "
        "0.5-40 Hz; pyprep bad-channel interpolation; average reference; FastICA removal of "
        "cardiac/OCULAR/MUSCLE components. The ICA muscle removal matters here: high-frequency amplitude "
        "(beta/gamma) is otherwise contaminated by EMG, so a coupling analysis needs muscle-cleaned data.")
    sub("2.2", "Band-limit caveat", "the 0.5-40 Hz low-pass means only up to ~40 Hz survives, so the "
        "low-gamma amplitude band tested here is 30-40 Hz (its top ~38-40 Hz is attenuated by the "
        "filter roll-off); full low-gamma (30-45) and true gamma (>45) - where the theta-gamma "
        "working-memory prediction is strongest - would need a wideband (e.g. 0.5-80 Hz) re-preprocess.")

    stephead(3, "Windowing / segmentation - BLOCK level")
    sub("3.1", "Why block level", "phase-amplitude coupling needs many cycles of the slow (theta) "
        "rhythm to estimate stably; a block (~48-95 s) contains hundreds of theta cycles, whereas an 8 s "
        "trial gives only ~32 and a noisy estimate. So coupling is computed over each whole block's "
        "continuous EEG (first stimulus to last trial's window-end, capped at the block boundary).")
    sub("3.2", "Rate", "EEG downsampled 1200 -> 300 Hz (theta and beta/low-gamma are well under the "
        "150 Hz Nyquist).")

    stephead(4, "Feature extraction - phase and amplitude time series")
    sub("4.1", "Phase (frontal-midline theta)", "the region-mean signal over Fz/FCz/Cz is band-passed to "
        "4-8 Hz (4th-order zero-phase Butterworth) and its instantaneous PHASE is taken as the angle of "
        "the Hilbert analytic signal.")
    sub("4.2", "Amplitude (parietal)", "the region-mean signal over Pz/P3/P4/POz/Oz/O1/O2 is band-passed "
        "to the amplitude band and its instantaneous AMPLITUDE is the magnitude of its Hilbert analytic "
        "signal. Three amplitude bands are tested in order: LOW-BETA 13-20, then HIGH-BETA 20-30, then "
        "LOW-GAMMA 30-40 Hz.")

    stephead(5, "Normalization - the surrogate-corrected Modulation Index")
    sub("5.1", "Tort Modulation Index (MI)", "within a block the theta phase is binned into 18 bins, the "
        "mean parietal amplitude is computed per bin, and the MI is the Kullback-Leibler divergence of "
        "that amplitude-by-phase distribution from a uniform distribution (Tort et al. 2010): MI = 0 if "
        "amplitude is independent of theta phase, larger if amplitude concentrates at particular phases.")
    sub("5.2", "Surrogate z (essential)", "raw MI is BIASED upward (finite data, non-sinusoidal theta, "
        "spectral leakage all inflate it), so each block gets its OWN null: the amplitude series is "
        "circularly shifted by a random offset N=200 times (this keeps each signal's own spectrum but "
        "destroys the cross-frequency timing), MI is recomputed for each, and the reported value is the "
        "z-score z = (MI_real - mean(MI_surrogate)) / SD(MI_surrogate). z~0 means no coupling beyond "
        "chance; z large means genuine coupling (Canolty et al. 2006; Aru et al. 2015).")
    sub("5.3", "Leak-free", "the entire phase/amplitude/MI/surrogate pipeline uses ONLY the two signals "
        "within one block and never sees the Easy/High label, so the PAC value cannot encode the label; "
        "the label enters only at the group statistic below.")

    stephead(6, "This section's processing - Easy vs High")
    sub("6.1", "Per subject", "each subject's mean surrogate-z PAC for Easy blocks and for High blocks "
        "is taken, and High-minus-Easy is tested across the 12 subjects with a Wilcoxon signed-rank "
        "test, per task and overall, separately for each amplitude band.")

    stephead(7, "Statistics")
    sub("7.1", "Hypothesis", "working-memory theory (theta-gamma coupling; Lisman & Jensen 2013; "
        "Axmacher et al. 2010) predicts STRONGER frontal-theta -> parietal high-frequency coupling under "
        "higher load, most in n-back; a positive High-Easy difference would support it.")

    d.add_heading("65.1  Results - surrogate-z PAC, Easy vs High, by amplitude band", level=2)
    for band, blab in BANDS:
        r = res.get(band)
        if r is None:
            continue
        d.add_paragraph().add_run(f"Frontal-theta -> parietal {blab}:").bold = True
        rows = []
        for t in TASKS:
            s = r[t]
            rows.append([TDISP[t], f"{s['easy']:+.3f}", f"{s['high']:+.3f}",
                         f"{s['high_minus_easy']:+.3f}", f"{s['wilcoxon_p']:.3f}",
                         f"{s['n_pos']}/{s['n']}"])
        table(["Task", "Easy z", "High z", "High-Easy", "Wilcoxon p", "n up"], rows)
    cap("Table 65.1: surrogate-normalized PAC (z) for Easy and High, their difference, and the "
        "per-subject Wilcoxon p. A z near 0 means little coupling beyond chance in EITHER condition.")

    d.add_heading("65.2  The coupling maps", level=2)
    img("_pac_block_lowbeta.png"); cap("Figure 65.2a: frontal-theta -> parietal low-beta, by task.")
    img("_pac_block_highbeta.png"); cap("Figure 65.2b: high-beta.")
    img("_pac_block_lowgamma.png"); cap("Figure 65.2c: low-gamma 30-40 Hz.")

    d.add_heading("65.3  Interpretation", level=2)
    normal(
        "Frontal-theta -> parietal phase-amplitude coupling does NOT index cognitive load here, in any "
        "amplitude band the current data can reach. Two things stand out. First, the coupling is WEAK to "
        "begin with: the surrogate-z values sit near 0 (typically 0.0-0.3) in both Easy and High, i.e. "
        "the real coupling barely exceeds its own chance null - so there is little theta-parietal PAC to "
        "modulate. Second, there is NO significant Easy-vs-High difference in low-beta, high-beta OR "
        "low-gamma (all Wilcoxon p >= 0.11), and where trends appear they are inconsistent - n-back and "
        "rotation even trend NEGATIVE for low-gamma (High < Easy), the opposite of the theta-gamma "
        "working-memory prediction (Lisman & Jensen 2013). This is a clean negative. It is also not "
        "surprising: the theoretically strongest coupling is theta-GAMMA, and the 0.5-40 Hz preprocessing "
        "removes the gamma range - the accessible 30-40 Hz band is only the attenuated lower edge, and it "
        "is null. A definitive theta-gamma test would require a wideband (e.g. 0.5-80 Hz) re-preprocess "
        "with ICA; given the low-gamma null and the wrong-direction n-back trend, that is a low-value "
        "next step. Finally, this converges with the rest of the study: the decodable load signal behaves "
        "like a sustained band-power LEVEL, not a phase/coupling or phasic phenomenon - so the "
        "cross-frequency-coupling angle, like the evoked-ERP angle, does not carry the load signal. "
        "(References: Tort et al. 2010 J Neurophysiol; Canolty et al. 2006 Science; Lisman & Jensen 2013 "
        "Neuron; Axmacher et al. 2010 PNAS; Aru et al. 2015 Curr Opin Neurobiol.)")

    try:
        d.save(str(DOC)); print("Appended section 65.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
