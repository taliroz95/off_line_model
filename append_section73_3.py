"""append_section73_3.py - subsection 73.3: does the last Easy block (position 8) revert, and does it
explain away the High-vs-Easy asymmetry? Reads _block8_reversion.json, embeds _block8_reversion.png.
Appended after 73.2. NON-DESTRUCTIVE."""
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
R = json.load(open(HERE / "_block8_reversion.json"))
ORD = [("posterior alpha", "posterior alpha"), ("fronto-central low-beta", "fronto-central low-beta"),
       ("frontal-midline theta", "frontal-midline theta")]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("73.3") for p in d.paragraphs):
        raise SystemExit("Section 73.3 already present.")
    d.add_heading("73.3  Is the asymmetry an artifact of the last Easy block? (a position/task-order "
                  "check)", level=2)
    d.add_paragraph(
        "A concern about the condition asymmetry above is that under the E,H,H,E,E,H,H,E order the LAST "
        "block (position 8) is an Easy block, and if that last Easy block dips back down toward the "
        "first Easy block - against the rising trend of the middle Easy blocks - it would drag the "
        "second-half Easy mean down and could MANUFACTURE the appearance that High drifts more than "
        "Easy. This subsection tests, per recording (the standard 90 eight-block recordings, each "
        "feature z-scored within the recording so trajectories are comparable), whether the last Easy "
        "block falls below the trend extrapolated from the first three Easy blocks, and whether the "
        "asymmetry survives when block 8 is removed.", style="Normal")
    rows = []
    for k, lab in ORD:
        x = R[k]
        rows.append([lab, f"{x['resid_mean']:+.2f}", f"{x['resid_frac_negative']*100:.0f}%",
                     x["p_resid"], f"{x['asym_incl8']:+.3f}", f"{x['asym_excl8']:+.3f}"])
    prov.table(d, ["Feature", "block-8 residual (z)", "% recordings revert", "p",
                   "asymmetry WITH block 8", "asymmetry WITHOUT block 8"], rows)
    prov.cap(d, "Table 73.3: the last Easy block DOES fall below the extrapolated Easy trend in a "
             "majority of INDIVIDUAL recordings for alpha (62%, p=0.033) and low-beta (66%, p=0.002) - "
             "a real per-recording end-of-session plateau, not an averaging artifact. But removing "
             "block 8 leaves the High-vs-Easy asymmetry unchanged (alpha +0.169 -> +0.192), so the "
             "asymmetry is NOT a block-8 / task-order artifact.")
    prov.img(d, "_block8_reversion.png")
    prov.cap(d, "Figure 73.3: TOP - the per-block trajectory of each feature (grey = individual "
             "recordings, black = group mean; blue markers = Easy positions 1/4/5/8, red = Hard "
             "2/3/6/7). BOTTOM - the distribution across recordings of the last Easy block's residual "
             "from the extrapolated Easy trend; the mass left of zero (alpha 62%, low-beta 66%) shows "
             "the plateau is a genuine per-recording effect.")
    d.add_paragraph(
        "Two things are true and separable. The block-8 plateau is REAL at the individual-recording "
        "level - in most recordings the last Easy block stops climbing and sits below where the earlier "
        "Easy blocks' trend points (posterior alpha 62% of recordings, p=0.033; low-beta 66%, "
        "p=0.002; frontal theta shows no such effect) - so it is not merely a feature of the group "
        "average. But it is a PLATEAU rather than a full return to the first-block level (the last Easy "
        "block still sits marginally above the previous Easy block), and, decisively, it does NOT "
        "generate the condition asymmetry: recomputing the High-minus-Easy drift asymmetry with block 8 "
        "excluded leaves it unchanged or slightly larger (posterior alpha +0.169 -> +0.192; low-beta "
        "-0.035 -> -0.025). The High-drifts-more-than-Easy effect therefore stands on its own and is "
        "not an artifact of the last Easy block or of the task order.", style="Normal")
    try:
        d.save(str(DOC)); print("Appended section 73.3.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
