"""generalization_byfeatureset_23062026_report.py

Runs generalization_byfeatureset_23062026.py (4 regimes x {eeg, physio, both}) on
the real baseline-corrected features and writes section 33 to analysis_summary.docx
with comparison tables + plots.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import docx
from docx.shared import Inches, Pt

import generalization_byfeatureset_23062026 as B
from generalization_byfeatureset_23062026 import FEATURE_SETS, TASK_ORDER

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
PNG_OVER = HERE / "_gen_byfs_overview.png"
PNG_WITHIN = HERE / "_gen_byfs_within.png"
FS_LABEL = {"eeg": "EEG only", "physio": "Physio only", "both": "Both"}
FS_COLOR = {"eeg": "#1F3B73", "physio": "#C0392B", "both": "#27AE60"}
REGIMES = [("within", "Within-subject"), ("loso", "Cross-subject\n(LOSO)"),
           ("loto", "Cross-task\n(LOTO)"), ("xses", "Cross-session")]


def block_lin(res, regime):
    if regime == "within":
        return res["within_total"][0]
    return res[(regime, "block")][0]


def trial_lin(res, regime):
    if regime == "within":
        return res["within_total"][0]
    return res[(regime, "trial")][0]


def plot_overview(R):
    x = np.arange(len(REGIMES)); w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for i, fs in enumerate(FEATURE_SETS):
        vals = [block_lin(R[fs], reg) for reg, _ in REGIMES]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=FS_LABEL[fs], color=FS_COLOR[fs],
                      edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0.5, color="gray", ls="--", lw=1.0, label="chance 0.50")
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in REGIMES], fontsize=9)
    ax.set_ylim(0.40, 0.70); ax.set_ylabel("balanced accuracy (block, linear SVM)")
    ax.set_title("Generalization by feature set - block-level linear (real data)", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.savefig(str(PNG_OVER), dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_within(R):
    x = np.arange(len(TASK_ORDER) + 1); w = 0.26
    labels = TASK_ORDER + ["TOTAL"]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, fs in enumerate(FEATURE_SETS):
        vals = [R[fs]["within"].get(t, (np.nan, 0))[0] for t in TASK_ORDER] + [R[fs]["within_total"][0]]
        ax.bar(x + (i - 1) * w, vals, w, label=FS_LABEL[fs], color=FS_COLOR[fs], edgecolor="black", linewidth=0.5)
    ax.axhline(0.5, color="gray", ls="--", lw=1.0, label="chance 0.50")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.40, 0.70); ax.set_ylabel("balanced accuracy (block-CV, linear)")
    ax.set_title("Within-subject block-CV by feature set, per task", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.savefig(str(PNG_WITHIN), dpi=150, bbox_inches="tight"); plt.close(fig)


def _table(d, headers, rows):
    t = d.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(headers):
        t.rows[0].cells[i].text = h
    for r in rows:
        c = t.add_row().cells
        for i, v in enumerate(r):
            c[i].text = str(v)
    return t


def _cap(d, s):
    p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)


def f3(x):
    return "nan" if not np.isfinite(x) else f"{x:.3f}"


def append_doc(R):
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("33.") for p in d.paragraphs):
        raise SystemExit("Section 33 already present.")

    d.add_heading("33. Generalization by feature set: EEG only vs Physio only vs Both", level=1)
    d.add_paragraph(
        "Code file: generalization_byfeatureset_23062026.py - a COPY of generalization_23062026.py (originals "
        "untouched). It runs the SAME four leak-free regimes (within-subject block-CV, cross-subject LOSO, "
        "cross-task LOTO, cross-session) but separately for three feature sets: EEG only (features_eeg_rest), "
        "physio only (features_physio_rest_ecgclean), and both concatenated. The decoding pipeline is unchanged "
        "(train-fit StandardScaler -> linear/RBF SVM, balanced accuracy, whole units held out, no per-subject "
        "z-norm); the only addition is an outer loop that switches the feature set and re-loads the recordings. "
        "Fold/recording counts are identical across feature sets (within-subject: 96 recordings, 24 per task; "
        "LOSO/LOTO: 48 folds; cross-session: 96 folds) - only the feature columns differ (EEG 191, physio 13, "
        "both ~204). Values below are linear-SVM balanced accuracy (chance 0.50).",
        style="Normal",
    )

    d.add_paragraph("Within-subject block-CV (linear), per task and total:", style="Normal")
    _table(d, ["Task"] + [FS_LABEL[fs] for fs in FEATURE_SETS],
           [[t] + [f3(R[fs]["within"].get(t, (np.nan, 0))[0]) for fs in FEATURE_SETS] for t in TASK_ORDER]
           + [["TOTAL"] + [f3(R[fs]["within_total"][0]) for fs in FEATURE_SETS]])

    d.add_paragraph("Cross-subject / cross-task / cross-session - LINEAR balanced accuracy "
                    "(trial and block level):", style="Normal")
    rows = []
    for reg, name in [("loso", "Cross-subject (LOSO)"), ("loto", "Cross-task (LOTO)"), ("xses", "Cross-session")]:
        for level in ("trial", "block"):
            rows.append([f"{name} - {level}"] + [f3(R[fs][(reg, level)][0]) for fs in FEATURE_SETS])
    _table(d, ["Regime - level"] + [FS_LABEL[fs] for fs in FEATURE_SETS], rows)

    d.add_paragraph("Same regimes - RBF balanced accuracy (block level):", style="Normal")
    _table(d, ["Regime (block, RBF)"] + [FS_LABEL[fs] for fs in FEATURE_SETS],
           [[name] + [f3(R[fs][(reg, "block")][1]) for fs in FEATURE_SETS]
            for reg, name in [("loso", "Cross-subject (LOSO)"), ("loto", "Cross-task (LOTO)"),
                              ("xses", "Cross-session")]])

    d.add_picture(str(PNG_OVER), width=Inches(6.3))
    _cap(d, "Figure 33-1: block-level linear balanced accuracy for each generalization regime, by feature set "
            "(blue = EEG, red = physio, green = both; dashed = chance).")
    d.add_picture(str(PNG_WITHIN), width=Inches(6.3))
    _cap(d, "Figure 33-2: within-subject block-CV by feature set, per task.")

    # interpretation
    eeg_b = block_lin(R["eeg"], "xses"); phys_b = block_lin(R["physio"], "xses"); both_b = block_lin(R["both"], "xses")
    d.add_paragraph(
        "Interpretation. The EEG features carry essentially all of the decodable load signal: EEG-only matches "
        "or slightly EXCEEDS the combined set in every regime (e.g. cross-session block "
        f"{f3(eeg_b)} EEG vs {f3(both_b)} both; within-subject {f3(R['eeg']['within_total'][0])} vs "
        f"{f3(R['both']['within_total'][0])}). Physio-only sits at or near chance everywhere "
        f"({f3(phys_b)} cross-session, ~0.49-0.53 elsewhere), and adding it to EEG does NOT help - it leaves "
        "performance unchanged or slightly DILUTES it (the one mild exception is cross-task LOTO, where 'both' "
        f"is marginally above EEG). This is consistent with the physiological audit and section 15/31: an 8 s "
        "window is too short for the slow ECG/respiration/EDA features to express load, so they mostly add "
        "noise. Practical takeaway: report EEG as the workhorse feature set; physio is not pulling its weight "
        "at this window length, and 'both' is justified only if a specific physio feature is independently "
        "motivated. The within-subject pattern is the familiar one - n-back is the strongest single task, "
        "rotation/switch hover at chance - and it holds for EEG and both, but collapses for physio alone.",
        style="Normal",
    )
    d.save(str(DOC))
    print("Appended section 33 + 2 plots to", DOC.name)


def main():
    R = {fs: B.run_for_featureset(fs) for fs in FEATURE_SETS}
    print("collected:", {fs: f"{R[fs]['within_total'][0]:.3f}" for fs in FEATURE_SETS})
    plot_overview(R)
    plot_within(R)
    append_doc(R)


if __name__ == "__main__":
    main()
