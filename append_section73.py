"""append_section73.py - Section 73: is the within-session drift symmetric or an asymmetric
habituation of the High condition? Reads _drift_symmetry.json. Stand-alone opening paragraph; no
decoding, so Step 7 is statistics. NON-DESTRUCTIVE."""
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
R = json.load(open(HERE / "_drift_symmetry.json"))
FEATS = [("posterior_alpha", "posterior alpha"), ("low_beta", "fronto-central low-beta")]
SCOPES = [("all", "all tasks"), ("nback", "n-back"), ("rotation", "rotation"), ("switch", "switch")]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("73.") for p in d.paragraphs):
        raise SystemExit("Section 73 already present.")

    d.add_heading("73. Is the within-session drift symmetric, or does the High-load condition "
                  "habituate toward Easy? A condition-by-time decomposition", level=1)
    prov.opening(d)
    prov.raw(d); prov.preprocessing(d)
    prov.windowing(d, "the block level")
    prov.features(d); prov.baseline(d)

    prov.stephead(d, 6, "This section's processing - splitting the session and separating the conditions")
    prov.sub(d, "6.1", "The question", "the load signal is posterior-alpha (and fronto-central low-"
             "beta) suppression under High load. Over a session both conditions drift; the question is "
             "whether they drift TOGETHER (symmetric - the High-minus-Easy gap is preserved) or whether "
             "High relaxes toward Easy (asymmetric habituation - the gap ERODES late), because only the "
             "second actively reduces class separability and cannot be removed by a common detrend.")
    prov.sub(d, "6.2", "Session halves", "each recording's blocks are ordered in time and split into a "
             "FIRST half and a SECOND half; under the E,H,H,E,E,H,H,E order each half contains both Easy "
             "and High blocks, so a within-half Easy-vs-High contrast is available in each half.")
    prov.sub(d, "6.3", "Per-condition drift & gap", "using the absolute dB feature values (not "
             "z-normed, so real drift is visible): the High-minus-Easy GAP in the first half and in the "
             "second half, and each condition's own drift - dEasy = Easy(late) - Easy(early) and "
             "dHard = High(late) - High(early).")

    prov.stephead(d, 7, "Statistics")
    prov.sub(d, "7.1", "Test", "each quantity is computed per recording and tested across recordings "
             "with a Wilcoxon signed-rank test (dEasy and dHard against zero; the change in gap "
             "magnitude, late vs early, for narrowing), overall and per task.")
    prov.sub(d, "7.2", "Scope", "96 recordings overall (24 per task); no decoding is performed in this "
             "section, so it is a descriptive/inferential drift analysis, not a classifier.")

    d.add_heading("73.1  Gap early vs late, and each condition's drift (dB)", level=2)
    rows = []
    for fk, fl in FEATS:
        for sk, sl in SCOPES:
            if sk not in R[fk]:
                continue
            x = R[fk][sk]
            rows.append([f"{fl} - {sl}", x["gap_early"], x["gap_late"], x["dEasy"], x["dHard"],
                         x["p_gap_narrow"]])
    prov.table(d, ["Feature - task", "gap early", "gap late", "Easy drift", "High drift",
                   "p (gap narrows)"], rows)
    prov.cap(d, "Table 73.1: High-minus-Easy gap (negative = High suppressed) early vs late, and each "
             "condition's own drift. Both conditions drift UP (suppression relaxes), but in n-back High "
             "drifts about twice as much as Easy (alpha +0.778 vs +0.360; low-beta +0.514 vs +0.192), "
             "narrowing the gap (n-back alpha -1.200 -> -0.783); rotation and switch drift symmetrically "
             "and have almost no gap to begin with.")

    prov.img(d, "_fig73_drift.png")
    prov.cap(d, "Figure 73.1: late-minus-early drift for Easy (blue) and High (red), per task, for "
             "posterior alpha (left) and low-beta (right). Both conditions drift up; in n-back High "
             "drifts about twice as much as Easy, narrowing the gap; the other tasks are symmetric.")
    d.add_heading("73.2  Interpretation", level=2)
    d.add_paragraph(
        "Decomposing the within-session drift by condition shows that it is mostly symmetric at first "
        "order but carries a genuine asymmetric component concentrated in n-back. Both conditions' "
        "posterior-alpha (and low-beta) suppression RELAXES over the session - alpha climbs back up in "
        "Easy and High alike - which on its own would preserve the High-minus-Easy gap. But the relaxation "
        "is not equal: in n-back the High condition drifts up about twice as fast as Easy (alpha +0.778 "
        "vs +0.360 dB; low-beta +0.514 vs +0.192), so the strong early gap (alpha -1.200) shrinks to "
        "about two-thirds of itself by the end of the session (-0.783). In other words the High-load "
        "response habituates more than the Easy one, and the two conditions converge - exactly the "
        "'hard becomes more easy-like late' pattern. Three qualifications keep it in proportion: the "
        "narrowing is only marginally significant across subjects (Wilcoxon p ~ 0.06 for n-back alpha, "
        "0.83 pooled), it is essentially confined to n-back (rotation and switch drift symmetrically and "
        "have no meaningful gap), and even late in n-back the gap remains clearly open (-0.78 dB), so "
        "load is still decodable. The consequence for decoding is specific and important. This asymmetry "
        "does NOT inflate any result - it erodes rather than manufactures the class difference, which is "
        "why label-permutation controls elsewhere return chance - so it cannot create spurious accuracy. "
        "What it does is modestly CAP separability late in a session, and a simple linear detrend cannot "
        "remove it: a common detrend subtracts the SHARED slope (the average of the Easy and High "
        "drift), whereas this effect is a condition-by-time interaction, and removing it would require "
        "the labels one is trying to predict. Group-level markers of load and time-on-task were "
        "characterised elsewhere in this document; the specific new result here is the side-by-side "
        "Easy-drift versus High-drift decomposition that identifies the gap erosion as a genuine but "
        "modest, mostly-n-back, condition-specific habituation.")

    try:
        d.save(str(DOC)); print("Appended section 73.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
