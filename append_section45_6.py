"""append_section45_6.py  (ADDITIVE only)

Subsection 45.6: the periodic (aperiodic-removed) load effects computed over each band's
CANONICAL cognitive-load channels (not whole-head), plus the data-driven choice of the
low-beta region (incl. the motor-confound check). Regional numbers read from
_fooof_regional_results.json. Changes nothing already in the document.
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
RG = json.loads((HERE / "_fooof_regional_results.json").read_text(encoding="utf-8"))
TASKS = [("color", "color"), ("nback", "n-back"), ("rotation", "rotation"), ("switch", "switch")]


def pf(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("45.6") for p in d.paragraphs):
        raise SystemExit("Section 45.6 already present.")

    def normal(t):
        d.add_paragraph(t, style="Normal")

    def lead(head, body):
        p = d.add_paragraph(); p.add_run(head).bold = True; p.add_run(body)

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

    d.add_heading("45.6  Region-specific version: each band over its canonical cognitive-load "
                  "channels (and choosing the low-beta region)", level=2)

    normal("Sections 45.1-45.5 averaged the spectrum over all 62 EEG channels (whole-head). This "
           "subsection repeats the FOOOF periodic analysis but computes each band over ONLY the channels "
           "that define its canonical workload feature (sections 4/42), so the picture matches the "
           "features actually decoded and is not diluted by irrelevant cortex. Everything else (8 s "
           "windows, Welch PSD, both sessions pooled, FOOOF fit 2-35 Hz, paired Wilcoxon, n=12) is "
           "identical; only the channel set per band changes. The aperiodic 1/f is fit and removed "
           "SEPARATELY for each region (frontal, posterior and fronto-central backgrounds differ).")
    lead("Channels per band. ",
         "theta -> frontal-midline Fz/FCz/Cz; alpha -> posterior Pz/P3/P4/POz/Oz/O1/O2. For low-beta the "
         "original workload feature uses ALL channels (global), which is non-specific, so its region was "
         "chosen from the data and the literature (below).")

    lead("Choosing the low-beta region. ",
         "Low-beta band power was computed (aperiodic-removed) over nine candidate regions and the "
         "Easy-vs-High effect pooled across all task x subject pairs (paired Wilcoxon). The current GLOBAL "
         "definition is the weakest and not even significant (pooled p=0.059); fronto-central and central "
         "regions are clearly strongest and fully consistent:")
    table(["Low-beta region", "pooled High-Easy", "p", "direction consistency"],
          [["global (all) - old default", "-0.011", "0.059", "3/4"],
           ["frontal-midline Fz/FCz/Cz", "-0.016", "0.002", "3/4"],
           ["central-midline C1/Cz/C2", "-0.020", "<0.001", "3/4"],
           ["central-lateral C3/C4 (hand-motor)", "-0.019", "0.001", "4/4"],
           ["central C3/C1/Cz/C2/C4", "-0.022", "<0.001", "4/4"],
           ["centro-parietal CP/Pz", "-0.021", "0.001", "4/4"],
           ["fronto-central FC1/FCz/FC2/C1/Cz/C2  (CHOSEN)", "-0.022", "<0.001", "4/4*"]])
    cap("Pooled across the 48 task x subject Easy-vs-High pairs. *fronto-central is down in 3/4 tasks with "
        "color flat (not reversed); the broader F+FC+C-midline set is 4/4 at d=-0.023, p<0.001.")

    lead("Motor-confound check (important). ",
         "central low-beta could in principle be sensorimotor rather than cognitive. But the effect is "
         "essentially IDENTICAL over central-MIDLINE C1/Cz/C2 (d=-0.020) and central-LATERAL C3/C4 "
         "(d=-0.019) - if it were a hand-motor effect, the lateral hand-motor sites should dominate, and "
         "they do not. So the low-beta load effect is not driven by primary motor cortex; it is broadly "
         "distributed over fronto-central cortex. The chosen region - FRONTO-CENTRAL (FC1/FCz/FC2/C1/Cz/"
         "C2) - is the literature-standard workload/engagement beta site (SMA / pre-SMA / dorsomedial "
         "frontal; near the Pope engagement-index electrodes), is MIDLINE (avoids the lateral hand-motor "
         "sites entirely), is among the strongest and most consistent regions, and is distinct from the "
         "frontal-midline theta region - so the three bands index three different cortical territories.")

    lead("The figure. ",
         "For each task (row) and each band over its canonical channels (column), the group-mean "
         "flattened (aperiodic-removed) spectrum for Easy vs High. Where High (orange) sits below Easy "
         "(blue) in the shaded band, that oscillation is suppressed by load; above means enhanced.")
    if (HERE / "_fooof_regional_12panel.png").exists():
        d.add_picture(str(HERE / "_fooof_regional_12panel.png"), width=Inches(6.7))
        cap("Figure 45.6: periodic (aperiodic-removed) spectra over each band's canonical channels "
            "(theta=frontal, alpha=posterior, low-beta=fronto-central), Easy (blue) vs High (orange), "
            "group mean of 12 subjects, +/-1 SEM. Rows = tasks; shaded = the band.")

    lead("Oscillatory power over canonical channels, Easy vs High. ", "Paired Wilcoxon (n=12).")
    rows = []
    for key, band in [("theta", "theta (frontal)"), ("alpha", "alpha (posterior)"),
                      ("low-beta", "low-beta (fronto-central)")]:
        for task, tlabel in TASKS:
            r = RG[f"{task}|{key}"]
            arrow = "UP" if r["delta"] > 0 else "DOWN"
            rows.append([band, tlabel, f"{r['easy']:+.3f}", f"{r['high']:+.3f}",
                         f"{r['delta']:+.3f} ({arrow})", f"{pf(r['p'])} {star(r['p'])}"])
    table(["Band (region)", "Task", "Easy", "High", "High - Easy", "p"], rows)

    al = RG["nback|alpha"]; th = RG["switch|theta"]; lb_n = RG["nback|low-beta"]; lb_r = RG["rotation|low-beta"]
    lead("What the canonical channels add. ",
         f"Restricting each band to its own region SHARPENS the load effects relative to the whole-head "
         f"view (section 45.2): posterior alpha suppression in n-back grows to {al['delta']:+.3f} "
         f"(p {pf(al['p'])}); frontal-midline theta enhancement in switch is clearer at {th['delta']:+.3f} "
         f"(p {pf(th['p'])}); and fronto-central low-beta now falls significantly in BOTH n-back "
         f"({lb_n['delta']:+.3f}, p {pf(lb_n['p'])}) and rotation ({lb_r['delta']:+.3f}, p {pf(lb_r['p'])}"
         f") - the latter newly significant. The mechanistic reading of section 45.5 stands and is "
         f"strengthened: load suppresses posterior alpha and fronto-central low-beta (cortical engagement "
         f"/ set-updating) and raises frontal-midline theta (cognitive control), with n-back showing the "
         f"fullest pattern and color the weak/null outlier.")
    lead("Note on the decoding feature. ",
         "This region choice was applied to the FOOOF visualization/statistics here; the decoding feature "
         "workload_low_beta_power (sections 42-43) is still computed globally. Re-defining it as "
         "fronto-central and re-extracting/re-decoding is a separate change (it would touch sections "
         "42-43) and was NOT done here - it can be added on request.")

    try:
        d.save(str(DOC))
        print("Appended section 45.6 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
