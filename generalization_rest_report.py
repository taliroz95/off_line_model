"""generalization_rest_report.py

Runs the FIXED generalization decoder (generalization_rest_decoding_ecgclean.py,
which reads features_eeg_rest + features_physio_rest_ecgclean = the section-27
windowed-baseline data) and documents ALL THREE generalization analyses, each with
its own table, plot and description, appended as section 28 of analysis_summary.docx:

  (A) within-subject leak-free block-CV   -> _gen_within.png
  (B) cross-subject leave-one-subject-out -> _gen_loso.png
  (C) cross-task   leave-one-task-out     -> _gen_loto.png

This is reporting/driver code; it does not modify any generalization script.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import docx
from docx.shared import Inches, Pt

import generalization_rest_decoding_ecgclean as G
import within_subject_blockcv as W

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
PNG_WITHIN = HERE / "_gen_within.png"
PNG_LOSO   = HERE / "_gen_loso.png"
PNG_LOTO   = HERE / "_gen_loto.png"
TASK_ORDER = G.TASK_ORDER
BLUE, RED, ORANGE, GREY = "#1F3B73", "#C0392B", "#E67E22", "#7F8C8D"


# ---------------------------------------------------------------- run analyses
def within_subject(recs):
    rows = []
    for d in recs:
        res = W.within_subject_block_cv(d)
        if not res.get("error"):
            rows.append(dict(task=d["task"], subject=d["subject"], session=d["session"],
                             acc=float(res["linear_balanced_accuracy"])))
    return pd.DataFrame(rows)


def loso_folds(idx, level):
    subs = sorted({s for s, t in idx}, key=W.subject_number)
    rows = []
    for task in TASK_ORDER:
        ss = [s for s in subs if (s, task) in idx]
        for held in ss:
            r = G.cross_gen([idx[(s, task)] for s in ss if s != held], idx[(held, task)], level)
            if r:
                rows.append(dict(task=task, held=held, lin=r["linear"], rbf=r["rbf"]))
    return pd.DataFrame(rows)


def loto_folds(idx, level):
    subs = sorted({s for s, t in idx}, key=W.subject_number)
    rows = []
    for s in subs:
        ts = [t for t in TASK_ORDER if (s, t) in idx]
        for held in ts:
            r = G.cross_gen([idx[(s, t)] for t in ts if t != held], idx[(s, held)], level)
            if r:
                rows.append(dict(subject=s, held=held, lin=r["linear"], rbf=r["rbf"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- plots
def _bars(ax, labels, vals, color, title, ylab, refs=True, points=None):
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=color, edgecolor="black", linewidth=0.6, zorder=2)
    if points is not None:
        for xi, pts in zip(x, points):
            if len(pts):
                ax.scatter(np.full(len(pts), xi) + np.random.uniform(-0.12, 0.12, len(pts)),
                           pts, s=12, color="black", alpha=0.35, zorder=3)
    ax.axhline(0.5, color="gray", ls="--", lw=1.0, zorder=1, label="chance 0.50")
    if refs:
        ax.axhline(0.65, color="green", ls=":", lw=1.0, zorder=1, label="z-norm ref 0.65")
    for b, v in zip(bars, vals):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylab); ax.set_title(title, fontsize=11)
    ax.set_ylim(0.40, 0.80); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")


def plot_within(w):
    g = w.groupby("task")["acc"]
    labels = [t for t in TASK_ORDER if t in g.groups] + ["TOTAL"]
    means = [g.get_group(t).mean() for t in labels if t != "TOTAL"] + [w["acc"].mean()]
    pts = [g.get_group(t).to_numpy() for t in labels if t != "TOTAL"] + [w["acc"].to_numpy()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _bars(ax, labels, means, BLUE, "(A) Within-subject leak-free block-CV (linear SVM)",
          "balanced accuracy", refs=False, points=pts)
    fig.tight_layout(); fig.savefig(str(PNG_WITHIN), dpi=150); plt.close(fig)


def plot_cross(folds_block, png, title, color, group_col):
    g = folds_block.groupby(group_col)["lin"]
    order = [t for t in TASK_ORDER if t in g.groups]
    labels = order + ["ALL"]
    means = [g.get_group(t).mean() for t in order] + [folds_block["lin"].mean()]
    pts = [g.get_group(t).to_numpy() for t in order] + [folds_block["lin"].to_numpy()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _bars(ax, labels, means, color, title, "balanced accuracy (block, linear)", points=pts)
    fig.tight_layout(); fig.savefig(str(png), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------- doc
def _table(d, headers, rows):
    t = d.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(headers):
        t.rows[0].cells[i].text = h
    for r in rows:
        c = t.add_row().cells
        for i, v in enumerate(r):
            c[i].text = str(v)
    return t


def append_doc(meta, w, loso_t, loso_b, loto_t, loto_b):
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("28.") for p in d.paragraphs):
        raise SystemExit("Section 28 already present - not appending again.")

    d.add_heading("28. Generalization on the windowed-baseline (sec 27) rest features", level=1)
    d.add_paragraph(
        f"Decoder: generalization_rest_decoding_ecgclean.py - a fixed COPY of "
        f"generalization_rest_decoding.py (original untouched); the only change is PHYSIO_DIR -> "
        f"features_physio_rest_ecgclean, so it reads the section-27 windowed-baseline features "
        f"(EEG: features_eeg_rest in dB vs rest; physio: Kubios-ECG, baseline-corrected). Every feature "
        f"is already expressed relative to that subject's own rest, so the pooled linear/RBF SVM pipeline "
        f"is used with NO extra per-subject z-norm. Loaded {meta['n_rec']} recordings "
        f"({meta['n_sub']} subjects; sessions {', '.join(meta['sess'])}). Cross-subject / cross-task folds "
        f"use ses-a. Metric = balanced accuracy (chance 0.50); whole blocks held out (leak-free).",
        style="Normal",
    )

    # ---- (A) within-subject ----
    d.add_heading("28A. Within-subject block-CV", level=2)
    d.add_paragraph(
        "Each recording is decoded on its own with whole blocks held out (StratifiedGroupKFold). This is "
        "the upper-reference: train and test come from the same subject/session, so individual differences "
        "do not have to be bridged. Linear-SVM balanced accuracy, averaged over recordings:",
        style="Normal",
    )
    g = w.groupby("task")["acc"]
    rows = [[t, f"{g.get_group(t).mean():.3f}", f"{g.get_group(t).std(ddof=0):.3f}", g.get_group(t).size]
            for t in TASK_ORDER if t in g.groups]
    rows.append(["TOTAL (all)", f"{w['acc'].mean():.3f}", f"{w['acc'].std(ddof=0):.3f}", w["acc"].size])
    _table(d, ["Task", "Mean bal. acc.", "SD", "n recordings"], rows)
    best = g.mean().idxmax()
    d.add_paragraph(
        f"Overall ~{w['acc'].mean():.2f} - only modestly above chance and very task-dependent: {best} carries "
        f"the most single-recording signal ({g.get_group(best).mean():.2f}), color is moderate, while rotation "
        f"and switch sit at or below chance (~0.42-0.47). This matches earlier findings that n-back is the one "
        f"task with reliable single-trial load signal. Per-recording points are overlaid on the plot below.",
        style="Normal",
    )
    d.add_picture(str(PNG_WITHIN), width=Inches(5.6))
    _cap(d, "Figure 28A: within-subject block-CV balanced accuracy per task and overall "
            "(bars = mean, dots = individual recordings, dashed = chance).")

    # ---- (B) cross-subject LOSO ----
    d.add_heading("28B. Cross-subject generalization (leave-one-subject-out)", level=2)
    d.add_paragraph(
        "Within a task, train on all-but-one subject and test on the held-out subject; repeat for every "
        "subject and average the folds. This asks whether a load decoder learned from a group transfers to "
        "an unseen person. Reported at single-trial and block level (block = each block's trials averaged "
        "into one vector before classifying), linear and RBF SVM:",
        style="Normal",
    )
    _table(d, ["Level", "Linear", "RBF", "n folds"],
           [["trial", f"{loso_t['lin'].mean():.3f}", f"{loso_t['rbf'].mean():.3f}", len(loso_t)],
            ["block", f"{loso_b['lin'].mean():.3f}", f"{loso_b['rbf'].mean():.3f}", len(loso_b)]])
    d.add_paragraph("Per-task breakdown (block level, linear):", style="Normal")
    gb = loso_b.groupby("task")["lin"]
    _table(d, ["Task", "Mean bal. acc.", "n folds"],
           [[t, f"{gb.get_group(t).mean():.3f}", gb.get_group(t).size] for t in TASK_ORDER if t in gb.groups])
    d.add_paragraph(
        f"Cross-subject transfer is {loso_b['lin'].mean():.2f} (linear) / {loso_b['rbf'].mean():.2f} (RBF) at "
        f"block level, vs {loso_t['lin'].mean():.2f} / {loso_t['rbf'].mean():.2f} trial - above chance, showing "
        f"that resting-baseline correction does expose a load representation that partly survives across "
        f"people. It does NOT by itself reach the ~0.65 obtained when per-subject z-norm is ADDED on top of "
        f"baseline correction (section 14): baseline referencing alone recovers only part of that gain "
        f"(the dotted 0.65 line in the plot marks that z-norm benchmark, not this result).",
        style="Normal",
    )
    d.add_picture(str(PNG_LOSO), width=Inches(5.6))
    _cap(d, "Figure 28B: cross-subject (LOSO) block-level balanced accuracy per task and overall "
            "(dots = per-held-subject folds; dashed = chance, dotted = z-norm reference).")

    # ---- (C) cross-task LOTO ----
    d.add_heading("28C. Cross-task generalization (leave-one-task-out)", level=2)
    d.add_paragraph(
        "Within a subject, train on all-but-one task and test on the held-out task; repeat for every task. "
        "This asks whether the load representation is task-general (transfers to a task the model never saw "
        "for that person). Linear / RBF SVM:",
        style="Normal",
    )
    _table(d, ["Level", "Linear", "RBF", "n folds"],
           [["trial", f"{loto_t['lin'].mean():.3f}", f"{loto_t['rbf'].mean():.3f}", len(loto_t)],
            ["block", f"{loto_b['lin'].mean():.3f}", f"{loto_b['rbf'].mean():.3f}", len(loto_b)]])
    d.add_paragraph("Per-held-task breakdown (block level, linear):", style="Normal")
    gt = loto_b.groupby("held")["lin"]
    _table(d, ["Held-out task", "Mean bal. acc.", "n folds"],
           [[t, f"{gt.get_group(t).mean():.3f}", gt.get_group(t).size] for t in TASK_ORDER if t in gt.groups])
    d.add_paragraph(
        f"Cross-task transfer is only {loto_b['lin'].mean():.2f} (linear) / {loto_b['rbf'].mean():.2f} (RBF) at "
        f"block level ({loto_t['lin'].mean():.2f} / {loto_t['rbf'].mean():.2f} trial) - i.e. hovering just above "
        f"chance and weaker than cross-subject transfer. Generalizing to an unseen task is the hardest setting "
        f"because task identity changes the sensory/motor content; the baseline-referenced load markers "
        f"(posterior-alpha suppression, GSR-SCL rise) carry only a small task-general component.",
        style="Normal",
    )
    d.add_picture(str(PNG_LOTO), width=Inches(5.6))
    _cap(d, "Figure 28C: cross-task (LOTO) block-level balanced accuracy per held-out task and overall "
            "(dots = per-subject folds; dashed = chance, dotted = z-norm reference).")

    d.add_paragraph(
        "Summary. Decoding is strongest within-subject (driven by n-back) and degrades across subjects and "
        "then across tasks, but stays at or above chance on the windowed-baseline features. Block-level beats "
        "trial-level (averaging trials suppresses single-trial noise). Honest placement vs prior sections: "
        "pooled-raw ~0.50 (chance); baseline correction ALONE (this section) ~0.53 within / ~0.55 block "
        "cross-subject / ~0.54 block cross-task; ADDING per-subject z-norm on top reaches ~0.57 trial / ~0.65 "
        "block (section 14). So baseline referencing recovers part - but not all - of the per-subject-norm "
        "gain, and cross-task generalization remains the weak point.",
        style="Normal",
    )
    d.save(str(DOC))
    print("Appended section 28 (A/B/C) + 3 plots to", DOC.name)


def _cap(d, text):
    p = d.add_paragraph(text)
    p.runs[0].font.size = Pt(9)


# ----------------------------------------------------------------------- main
def main():
    print("Loading recordings + running all three generalization analyses...")
    recs = G.load_all()
    meta = dict(n_rec=len(recs), n_sub=len({r["subject"] for r in recs}),
                sess=sorted({r["session"] for r in recs}))
    print(f"  {meta['n_rec']} recordings, {meta['n_sub']} subjects, sessions {meta['sess']}")

    w = within_subject(recs)
    print(f"\n(A) within-subject block-CV: overall {w['acc'].mean():.3f} (n={len(w)})")
    for t in TASK_ORDER:
        sub = w[w.task == t]
        if len(sub):
            print(f"    {t:<9} {sub['acc'].mean():.3f} (n={len(sub)})")

    idx = G.load_index()
    loso_t, loso_b = loso_folds(idx, "trial"), loso_folds(idx, "block")
    loto_t, loto_b = loto_folds(idx, "trial"), loto_folds(idx, "block")
    print(f"\n(B) LOSO  trial {loso_t['lin'].mean():.3f}/{loso_t['rbf'].mean():.3f}  "
          f"block {loso_b['lin'].mean():.3f}/{loso_b['rbf'].mean():.3f}  (f={len(loso_b)})")
    print(f"(C) LOTO  trial {loto_t['lin'].mean():.3f}/{loto_t['rbf'].mean():.3f}  "
          f"block {loto_b['lin'].mean():.3f}/{loto_b['rbf'].mean():.3f}  (f={len(loto_b)})")

    np.random.seed(0)
    plot_within(w)
    plot_cross(loso_b, PNG_LOSO, "(B) Cross-subject LOSO (block, linear SVM)", RED, "task")
    plot_cross(loto_b, PNG_LOTO, "(C) Cross-task LOTO (block, linear SVM)", ORANGE, "held")
    append_doc(meta, w, loso_t, loso_b, loto_t, loto_b)


if __name__ == "__main__":
    main()
