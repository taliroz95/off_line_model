"""append_section42_5.py

Adds subsection 42.5: the explicit THREE-WAY comparison the PI asked for -
previous scripts  vs  current scripts (no eye features)  vs  current scripts + eye features.
Reads _gen42_results.json (now incl. NEW_both_no_eog) so the doc matches the computation.
"""
import sys, json
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import docx
from docx.shared import Inches, Pt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
RES = json.loads((HERE / "_gen42_results.json").read_text(encoding="utf-8"))

REG = [("within", "within (block-CV)"), ("loso", "cross-subject LOSO"),
       ("loto", "cross-task LOTO"), ("xsession", "cross-session")]


def bl(key, regime):
    r = RES[key]
    return r["within_block_cv_linear"] if regime == "within" else r[f"{regime}_block"]["lin"]


def threeway(fs):
    """(prev, curr_no_eye, curr_plus_eye) block-linear per regime for a feature set."""
    return [(bl(f"OLD_{fs}", r), bl(f"NEW_{fs}_no_eog", r), bl(f"NEW_{fs}", r)) for r, _ in REG]


def make_plot():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, fs, title in [(axes[0], "both", "Full model (EEG + physio)"),
                          (axes[1], "physio", "Physiology only")]:
        vals = threeway(fs)
        prev = [v[0] for v in vals]; curr = [v[1] for v in vals]; cure = [v[2] for v in vals]
        x = np.arange(len(REG)); w = 0.27
        ax.bar(x - w, prev, w, label="previous scripts", color="#9ecae1")
        ax.bar(x, curr, w, label="current (no eye)", color="#6baed6")
        ax.bar(x + w, cure, w, label="current + eye", color="#08519c")
        ax.axhline(0.5, ls="--", lw=1, color="grey")
        ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in REG], fontsize=8, rotation=12)
        ax.set_title(title); ax.set_ylim(0.40, 0.66)
    axes[0].set_ylabel("block-level linear balanced acc")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Previous vs current vs current+eye-features (block-level, leak-free)")
    fig.tight_layout()
    fig.savefig(HERE / "_gen42_threeway.png", dpi=150)
    plt.close(fig)


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("42.5") for p in d.paragraphs):
        raise SystemExit("Section 42.5 already present.")
    make_plot()

    def normal(t):
        d.add_paragraph(t, style="Normal")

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

    d.add_heading("42.5  Three-way comparison: previous scripts vs current scripts vs current + eye features",
                  level=2)
    normal("This is the head-to-head the question asks for, on the same leak-free decoding (block-level "
           "linear SVM, balanced accuracy, chance 0.50). 'Previous scripts' = the earlier pipeline "
           "(features_eeg_rest + features_physio_rest_ecgclean: scipy Welch, MNE-filtered physiology, no "
           "eye features). 'Current scripts (no eye)' = the new neurokit2/MNE pipeline but with the 5 "
           "ocular EOG features removed, so this column isolates the effect of the rebuild alone. "
           "'Current + eye features' = the full new pipeline including the kept eye components. The EEG-only "
           "feature set is omitted here because the eye features are physiological (it has no 'eye' variant); "
           "its previous-vs-current numbers are in the 42.2 table.")

    rows = []
    for fs, fslabel in [("both", "EEG + physio"), ("physio", "physio only")]:
        tw = threeway(fs)
        for (r, rlabel), (prev, curr, cure) in zip(REG, tw):
            rows.append([fslabel, rlabel, f"{prev:.3f}", f"{curr:.3f}", f"{cure:.3f}",
                         f"{cure - prev:+.3f}"])
    table(["Feature set", "Regime", "Previous scripts", "Current (no eye)",
           "Current + eye", "Δ (overall)"], rows)
    if (HERE / "_gen42_threeway.png").exists():
        d.add_picture(str(HERE / "_gen42_threeway.png"), width=Inches(6.6))
        cap("Figure 42.3: previous scripts vs current scripts (no eye) vs current + eye features, "
            "block-level linear balanced accuracy.")

    # decomposition numbers for the full model
    b = {r: threeway("both")[i] for i, (r, _) in enumerate(REG)}
    normal(
        f"Reading the full-model row decomposes the gain. The rebuild ALONE (previous -> current-no-eye) "
        f"is roughly neutral to slightly negative: within {b['within'][0]:.3f}->{b['within'][1]:.3f}, "
        f"cross-subject {b['loso'][0]:.3f}->{b['loso'][1]:.3f}, cross-task {b['loto'][0]:.3f}->"
        f"{b['loto'][1]:.3f}, cross-session {b['xsession'][0]:.3f}->{b['xsession'][1]:.3f}. The clear gain "
        f"comes from ADDING the eye features (current-no-eye -> current+eye), and it is largest "
        f"cross-subject: {b['loso'][1]:.3f}->{b['loso'][2]:.3f} ({b['loso'][2]-b['loso'][1]:+.3f}). So the "
        f"headline cross-subject improvement of the full model (previous {b['loso'][0]:.3f} -> "
        f"current+eye {b['loso'][2]:.3f}, {b['loso'][2]-b['loso'][0]:+.3f}) is driven specifically by "
        f"keeping the eye components, not by the neurokit2/MNE swap itself - which is a cleaner, more "
        f"honest attribution than 'the new pipeline is better' would suggest. Cross-task and cross-session "
        f"are unmoved either way (the structural transfer walls of sections 32-41).")

    try:
        d.save(str(DOC))
        print("Appended section 42.5 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
