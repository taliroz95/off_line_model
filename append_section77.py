"""append_section77.py - Section 77: does the drift exist during REST? (can the within-task drift be
taken from the resting baseline instead of from future data?). Reads _rest_drift.json, embeds
_rest_drift.png. Stand-alone opening paragraph. NON-DESTRUCTIVE."""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import prov

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.load(open(HERE / "_rest_drift.json"))
TASKS = [("color", "color"), ("nback", "n-back"), ("rotation", "rotation"), ("switch", "switch")]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("77.") for p in d.paragraphs):
        raise SystemExit("Section 77 already present.")

    d.add_heading("77. Does the drift exist during rest? Testing whether the within-task drift can be "
                  "measured from the resting baseline instead of from future data", level=1)
    prov.opening(d)
    prov.raw(d)
    prov.preprocessing(d)

    prov.stephead(d, 3, "Windowing / segmentation - the resting baseline")
    prov.sub(d, "3.1", "Segment", "the task-free RESTING baseline saved per recording (about 30 s; a "
             "few n-back rests are ~20 s), for the 24 n-back plus the color, rotation and switch "
             "recordings (24 each).")
    prov.sub(d, "3.2", "Sliding windows", "a 3-second window slid in 1-second steps over the rest, with "
             "the first 3 s dropped (to avoid the noisy rest onset / settling).")
    prov.sub(d, "3.3", "Power envelope", "each region's channels are band-pass filtered (zero-phase "
             "FIR) and Hilbert-transformed to instantaneous power, averaged across the region and then "
             "within each 3 s window.")

    prov.stephead(d, 4, "Feature extraction - the two workload bands")
    prov.sub(d, "4.1", "Fronto-central low-beta", "13-20 Hz over FC1/FCz/FC2/C1/Cz/C2 (the marker that "
             "falls with load and is the primary signal for change detection).")
    prov.sub(d, "4.2", "Posterior alpha", "8-13 Hz over Pz/P3/P4/POz/Oz/O1/O2 (also falls with load).")

    prov.stephead(d, 5, "Normalization")
    prov.sub(d, "5.1", "Centred within the rest", "each window's power is expressed as "
             "10*log10(window / that rest's OWN mean power), so the trace is centred on 0 and any "
             "systematic trend across the rest is the drift itself; no external reference is needed "
             "because we are measuring the SHAPE of the rest, not its level.")

    prov.stephead(d, 6, "This section's processing - the rest drift and why it matters")
    prov.sub(d, "6.1", "The motivation", "the causal change detector must cope with the slow "
             "time-on-task drift without looking at future samples. One idea is to characterise the "
             "drift from the resting baseline and subtract it. That only works if a consistent drift "
             "actually exists at rest, which this section measures.")
    prov.sub(d, "6.2", "Per-recording slope", "for each recording a straight line is fit to its centred "
             "rest trace against time, giving a drift slope in dB per second for low-beta and for alpha.")
    prov.sub(d, "6.3", "Per-task test", "within each task the slopes are averaged and tested against "
             "zero with a Wilcoxon signed-rank across the 24 recordings; the group mean trace (+/-1 "
             "SEM) is plotted per task.")

    prov.stephead(d, 7, "Statistics")
    prov.sub(d, "7.1", "Multiple comparisons", "eight tests are run (4 tasks x 2 bands); a nominal "
             "p-value of 0.031 therefore corresponds to about 0.25 after a Bonferroni correction, so a "
             "single nominally-significant slope is expected by chance and is not treated as real.")
    prov.sub(d, "7.2", "No decoding", "this is a descriptive drift measurement, not a classifier.")

    d.add_heading("77.1  Rest-baseline drift slopes (dB per second; + = power rises over the rest)",
                  level=2)
    prov.table(d, ["Task", "low-beta slope", "low-beta p", "alpha slope", "alpha p"],
               [[lab, f"{R[t]['beta']['mean_slope_dB_per_s']:+.4f}", R[t]["beta"]["p_vs_0"],
                 f"{R[t]['alpha']['mean_slope_dB_per_s']:+.4f}", R[t]["alpha"]["p_vs_0"]]
                for t, lab in TASKS])
    prov.cap(d, "Table 77.1: the fronto-central LOW-BETA (the detector's signal) does NOT drift "
             "reliably during rest in any task (all p >= 0.23, and the direction even flips - rotation "
             "is negative). Alpha is nominally significant only in color (p=0.031), which does not "
             "survive the eight-comparison correction and is in any case an eyes-open relaxation effect, "
             "not the task drift.")

    prov.img(d, "_rest_drift.png")
    prov.cap(d, "Figure 77.1: mean low-beta (red) and alpha (blue) trajectory during the ~30 s rest, "
             "per task, centred on each recording's own mean (ribbons = +/-1 SEM across 24 recordings). "
             "The traces are essentially flat/noisy; only color shows a clear alpha rise.")

    d.add_heading("77.2  Interpretation", level=2)
    d.add_paragraph(
        "The question was whether the slow within-task drift could be measured from the resting baseline "
        "and subtracted, so that a real-time detector would not need future data to cope with it. The "
        "measurement says no. The fronto-central low-beta - the very signal the difficulty detector runs "
        "on - shows no reliable drift at rest in any task (all Wilcoxon p >= 0.23), and its sign is not "
        "even consistent across tasks (rotation trends downward while the others trend weakly upward), "
        "so there is simply no stable rest-beta trend to estimate and remove. Alpha reaches nominal "
        "significance only in color (p=0.031), but that is one hit out of eight tests and does not "
        "survive correction; moreover an alpha increase during a task-free rest is the classic "
        "relaxation / disengagement effect as the subject settles, which is a property of resting rather "
        "than a preview of the task drift. The deeper reason the idea cannot work is that the within-task "
        "drift is a TIME-ON-TASK habituation - the brain adapting to the demands of the task over about "
        "eleven minutes - whereas during rest there is no task to habituate to, so the mechanism that "
        "produces the drift is not operating; and the rest is only about thirty seconds at the very "
        "start, far too short and too early to characterise an eleven-minute trajectory even if a slope "
        "were present. The practical conclusion is therefore clean: the drift cannot be taken from rest, "
        "and the correct causal handle is the one already used by the online detector - a slowly-adapting "
        "reference estimated from the task stream itself as it arrives, which tracks whatever drift is "
        "actually happening without needing future samples or a rest model. This also agrees with the "
        "earlier finding that the drift is subject- and recording-specific and cannot be modelled from "
        "outside the recording; here it is shown to be absent from the rest as well, i.e. genuinely "
        "task-induced.")

    try:
        d.save(str(DOC)); print("Appended section 77.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
