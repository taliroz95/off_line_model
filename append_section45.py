"""append_section45.py

Section 45: FOOOF spectral parameterization - separating the periodic (oscillatory) from
the aperiodic (1/f) component to test whether the load effect is in the oscillations, the
1/f, or both. Opens with the mandatory numbered provenance paragraph. Numbers are read from
_fooof_results.json (computed by fooof_decomposition.py).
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
R = json.loads((HERE / "_fooof_results.json").read_text(encoding="utf-8"))
TASKS = [("color", "color"), ("nback", "n-back"), ("rotation", "rotation"), ("switch", "switch")]


def pf(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("45.") for p in d.paragraphs):
        raise SystemExit("Section 45 already present.")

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

    d.add_heading("45. Parameterizing the spectrum (FOOOF): is the load effect periodic, "
                  "aperiodic, or both?", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files & preprocessing")
    sub("1.1", "Source", "the same 96 section-42 preprocessed recordings "
        "(batch_preprocessed_data_25062026): 62 clean EEG channels, EEG band-passed 0.5-40 Hz (MNE), "
        "ICA-cleaned, average-referenced; 12 subjects x 2 sessions x 4 tasks.")
    sub("1.2", "Labels", "Easy/High fixed per block (E,H,H,E,E,H,H,E).")

    stephead(2, "Windowing & PSD (identical to section 44)")
    sub("2.1", "Windows", "8 s window after each real-trial stimulus, labelled Easy/High by block; "
        "EEG downsampled 1200 -> 300 Hz; only full-length windows used.")
    sub("2.2", "Welch PSD", "per window, a Hamming Welch PSD (2 s sub-segments, 50% overlap) averaged "
        "across the 62 EEG channels, then averaged across that condition's windows, then pooled across "
        "both sessions per subject (window-weighted) -> one Easy and one High PSD per subject per task.")

    stephead(3, "Spectral parameterization (this section's core - FOOOF)")
    sub("3.1", "Model", "FOOOF (Donoghue et al. 2020) fits each subject's PSD over 2-35 Hz (avoiding the "
        "40 Hz filter edge) as APERIODIC background + a set of Gaussian PERIODIC peaks. Aperiodic mode "
        "'fixed' (offset + exponent, no knee); peak width 1-8 Hz; up to 6 peaks; min peak height 0.05.")
    sub("3.2", "Why per subject on raw PSD", "the exponent is a slope and each periodic peak is measured "
        "as height ABOVE that subject's own aperiodic background, so both are amplitude-invariant - no "
        "cross-subject normalization is needed (unlike the shape plot of section 44).")
    sub("3.3", "Aperiodic exponent", "the peak-removed 1/f steepness - the proper version of the simple "
        "log-log slope reported in section 44 (which was inflated by the alpha peak).")
    sub("3.4", "Periodic (flattened) spectrum", "data minus the aperiodic fit (in log10), i.e. the "
        "oscillatory power ABOVE the 1/f background; per-band oscillatory power = its mean over "
        "theta (4-8), alpha (8-13) and low-beta (13-20) Hz.")

    stephead(4, "Comparison & stats")
    sub("4.1", "Paired Easy vs High", "for each task and each measure (aperiodic exponent; theta/alpha/"
        "low-beta oscillatory power), a paired Wilcoxon signed-rank test across the 12 subjects "
        "(Easy vs High of the same subject).")
    sub("4.2", "Scripts", "fooof_decomposition.py -> _fooof_periodic_4panel.png + _fooof_results.json.")

    # ---- 45.1 the periodic figure (the requested 4-panel) ----
    d.add_heading("45.1  Periodic (aperiodic-removed) spectra: Easy vs High, per task", level=2)
    normal("The requested view: for each task, the group-mean FLATTENED spectrum (the oscillatory peaks "
           "with the 1/f background removed) for Easy and High, with theta / alpha / low-beta highlighted. "
           "Where the High (orange) curve sits below Easy (blue) in a band, that oscillation is "
           "SUPPRESSED by load; above means enhanced.")
    if (HERE / "_fooof_periodic_4panel.png").exists():
        d.add_picture(str(HERE / "_fooof_periodic_4panel.png"), width=Inches(6.6))
        cap("Figure 45.1: FOOOF flattened (aperiodic-removed) spectra, group mean of 12 subjects, "
            "shaded +/-1 SEM. Blue = Easy, orange = High. Green = theta, grey = alpha, purple = low-beta.")

    # ---- 45.2 periodic band power table ----
    d.add_heading("45.2  Oscillatory (periodic) band power, Easy vs High", level=2)
    normal("Mean oscillatory power above the 1/f background (log10 units), per band, Easy vs High, with "
           "the direction under load and the paired Wilcoxon p-value (n=12). Positive High-Easy = the "
           "oscillation goes UP with load; negative = DOWN.")
    rows = []
    for key, band in [("theta", "theta 4-8"), ("alpha", "alpha 8-13"), ("lowbeta", "low-beta 13-20")]:
        for task, tlabel in TASKS:
            b = R["bands"][f"{task}|{key}"]
            arrow = "UP" if b["delta"] > 0 else "DOWN"
            rows.append([band, tlabel, f"{b['easy']:+.3f}", f"{b['high']:+.3f}",
                         f"{b['delta']:+.3f} ({arrow})", f"{pf(b['p'])} {star(b['p'])}"])
    table(["Band", "Task", "Easy", "High", "High - Easy", "p (Wilcoxon)"], rows)

    # ---- 45.3 aperiodic exponent table ----
    d.add_heading("45.3  Aperiodic (1/f) exponent, Easy vs High", level=2)
    normal("Peak-removed aperiodic exponent (larger = steeper 1/f). This is the proper version of the "
           "section-44 simple slope.")
    erows = []
    for task, tlabel in TASKS:
        e = R["exponent"][task]
        erows.append([tlabel, f"{e['easy']:.3f}", f"{e['high']:.3f}",
                      f"{e['delta']:+.3f}", f"{pf(e['p'])} {star(e['p'])}"])
    table(["Task", "Easy exponent", "High exponent", "High - Easy", "p (Wilcoxon)"], erows)

    # ---- 45.4 interpretation ----
    al_n = R["bands"]["nback|alpha"]; th_s = R["bands"]["switch|theta"]
    lb_n = R["bands"]["nback|lowbeta"]; ex_n = R["exponent"]["nback"]
    d.add_heading("45.4  Interpretation", level=2)
    normal(f"This directly answers the earlier question - is the load effect periodic or aperiodic? - "
           f"and the answer is BOTH, and they are separable. (1) The alpha effect is a GENUINE OSCILLATORY "
           f"(periodic) suppression, not a 1/f artifact: after removing the aperiodic background, alpha "
           f"oscillatory power still falls with load in three of the four tasks, strongly in n-back "
           f"(High-Easy = {al_n['delta']:+.3f}, p {pf(al_n['p'])}), a trend in rotation, and weakly in "
           f"switch; color is the exception (slightly up, n.s.). So the headline 'posterior-alpha "
           f"suppression with load' (sections 13/36) is a real alpha-oscillation change that survives "
           f"removing the 1/f.")
    normal(f"(2) Theta oscillatory power goes UP with load in all four tasks (significant in switch, "
           f"High-Easy = {th_s['delta']:+.3f}, p {pf(th_s['p'])}; a trend in n-back) - the classic "
           f"frontal-midline theta increase. (3) Low-beta oscillatory power falls with load, clearly in "
           f"n-back (High-Easy = {lb_n['delta']:+.3f}, p {pf(lb_n['p'])}). (4) Separately, the APERIODIC "
           f"exponent STEEPENS with load in three of four tasks, significantly in n-back "
           f"(High-Easy = {ex_n['delta']:+.3f}, p {pf(ex_n['p'])}) - a distinct, simultaneous flattening "
           f"of the excitation/inhibition-related 1/f background. So load shifts BOTH the oscillations "
           f"and the aperiodic slope at the same time.")
    normal("n-back - the task that decodes best (section 28) - shows the full textbook signature: theta "
           "up, alpha down (***), low-beta down (**), and a steeper 1/f (**). color is the consistent "
           "outlier (everything slightly up, nothing significant), in keeping with it being the least "
           "cognitively demanding / most perceptual task. Practical implication: the total-band-power "
           "features used for decoding (sections 42-43) mix the periodic and aperiodic changes shown "
           "here; that is fine for classification, but this section is what licenses the mechanistic "
           "claim that the alpha effect is a true oscillation. A peak-removed exponent (this section) "
           "also supersedes the simple log-log slope of section 44 - same direction (High steeper in "
           "3/4 tasks), now measured correctly.")

    try:
        d.save(str(DOC))
        print("Appended section 45 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
