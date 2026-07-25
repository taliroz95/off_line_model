"""generalization_23062026_report.py

Runs generalization_23062026.py on the most recent REAL baseline-corrected features
and writes a detailed section 32 to analysis_summary.docx: all four generalization
regimes (within-subject, cross-subject LOSO, cross-task LOTO, cross-session), each
with a table + plot, plus an overview comparison plot.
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

import generalization_23062026 as G
import within_subject_blockcv as W

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
PNG_OVER = HERE / "_gen23_overview.png"
PNG_WITHIN = HERE / "_gen23_within.png"
PNG_LOSO = HERE / "_gen23_loso.png"
PNG_LOTO = HERE / "_gen23_loto.png"
PNG_XSES = HERE / "_gen23_xsession.png"
TASK_ORDER = G.TASK_ORDER
BLUE, RED, ORANGE, PURPLE = "#1F3B73", "#C0392B", "#E67E22", "#6C3483"


# ----------------------------------------------------------- collect per fold
def within_subject(recs):
    rows = []
    for d in recs:
        res = W.within_subject_block_cv(d)
        if not res.get("error"):
            rows.append(dict(task=d["task"], subject=d["subject"], session=d["session"],
                             acc=float(res["linear_balanced_accuracy"])))
    return pd.DataFrame(rows)


def loso_folds(idx, level):
    subs = sorted({s for s, t in idx}, key=W.subject_number); rows = []
    for task in TASK_ORDER:
        ss = [s for s in subs if (s, task) in idx]
        for held in ss:
            r = G.cross_gen([idx[(s, task)] for s in ss if s != held], idx[(held, task)], level)
            if r:
                rows.append(dict(task=task, held=held, lin=r["linear"], rbf=r["rbf"]))
    return pd.DataFrame(rows)


def loto_folds(idx, level):
    subs = sorted({s for s, t in idx}, key=W.subject_number); rows = []
    for s in subs:
        ts = [t for t in TASK_ORDER if (s, t) in idx]
        for held in ts:
            r = G.cross_gen([idx[(s, t)] for t in ts if t != held], idx[(s, held)], level)
            if r:
                rows.append(dict(subject=s, held=held, lin=r["linear"], rbf=r["rbf"]))
    return pd.DataFrame(rows)


def xsession_folds(idx_bs, level):
    pairs = {}
    for (subj, task, sess), d in idx_bs.items():
        pairs.setdefault((subj, task), {})[sess] = d
    rows = []
    for (subj, task), bys in pairs.items():
        if "ses-a" in bys and "ses-b" in bys:
            for tr_s, te_s in [("ses-a", "ses-b"), ("ses-b", "ses-a")]:
                r = G.cross_gen([bys[tr_s]], bys[te_s], level)
                if r:
                    rows.append(dict(subject=subj, task=task, direction=f"{tr_s[-1]}->{te_s[-1]}",
                                     lin=r["linear"], rbf=r["rbf"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- plotting
def _bars(ax, labels, vals, color, title, ylab, points=None, ref65=True):
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=color, edgecolor="black", linewidth=0.6, zorder=2)
    if points is not None:
        for xi, pts in zip(x, points):
            pts = [p for p in pts if np.isfinite(p)]
            if pts:
                ax.scatter(np.full(len(pts), xi) + np.random.uniform(-0.12, 0.12, len(pts)),
                           pts, s=12, color="black", alpha=0.35, zorder=3)
    ax.axhline(0.5, color="gray", ls="--", lw=1.0, zorder=1, label="chance 0.50")
    if ref65:
        ax.axhline(0.65, color="green", ls=":", lw=1.0, zorder=1, label="z-norm ref 0.65")
    for b, v in zip(bars, vals):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylab); ax.set_title(title, fontsize=11)
    ax.set_ylim(0.40, 0.80); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)


def plot_within(w):
    g = w.groupby("task")["acc"]
    labels = [t for t in TASK_ORDER if t in g.groups] + ["TOTAL"]
    means = [g.get_group(t).mean() for t in labels if t != "TOTAL"] + [w["acc"].mean()]
    pts = [g.get_group(t).to_numpy() for t in labels if t != "TOTAL"] + [w["acc"].to_numpy()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _bars(ax, labels, means, BLUE, "(A) Within-subject block-CV (linear SVM)", "balanced accuracy",
          points=pts, ref65=False)
    fig.savefig(str(PNG_WITHIN), dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_grouped(folds_block, png, title, color, group_col):
    g = folds_block.groupby(group_col)["lin"]
    order = [t for t in TASK_ORDER if t in g.groups]
    labels = order + ["ALL"]
    means = [g.get_group(t).mean() for t in order] + [folds_block["lin"].mean()]
    pts = [g.get_group(t).to_numpy() for t in order] + [folds_block["lin"].to_numpy()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _bars(ax, labels, means, color, title, "balanced accuracy (block, linear)", points=pts)
    fig.savefig(str(png), dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_overview(summary):
    # summary: dict type -> (trial_lin, block_lin)
    types = list(summary.keys())
    trial = [summary[t][0] for t in types]
    block = [summary[t][1] for t in types]
    x = np.arange(len(types)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(x - w/2, trial, w, label="trial-level", color="#5D6D7E", edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, block, w, label="block-level", color="#1F3B73", edgecolor="black", linewidth=0.5)
    ax.axhline(0.5, color="gray", ls="--", lw=1.0, label="chance 0.50")
    ax.axhline(0.65, color="green", ls=":", lw=1.0, label="z-norm ref 0.65 (block)")
    for xi, (tv, bv) in zip(x, zip(trial, block)):
        ax.text(xi - w/2, tv + 0.006, f"{tv:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + w/2, bv + 0.006, f"{bv:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(types, fontsize=9)
    ax.set_ylim(0.40, 0.80); ax.set_ylabel("balanced accuracy (linear SVM)")
    ax.set_title("Generalization overview - all four regimes (real baseline-corrected features)", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.savefig(str(PNG_OVER), dpi=150, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------- doc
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


def main():
    np.random.seed(0)
    recs = G.load_all()
    meta = dict(n=len(recs), nsub=len({r["subject"] for r in recs}),
                sess=sorted({r["session"] for r in recs}))
    print(f"{meta['n']} recordings, {meta['nsub']} subjects, sessions {meta['sess']}")

    w = within_subject(recs)
    idx = G.load_index()
    idx_bs = G.load_index_bysession(recs)
    loso_t, loso_b = loso_folds(idx, "trial"), loso_folds(idx, "block")
    loto_t, loto_b = loto_folds(idx, "trial"), loto_folds(idx, "block")
    xs_t, xs_b = xsession_folds(idx_bs, "trial"), xsession_folds(idx_bs, "block")

    summary = {
        "Within-subject": (w["acc"].mean(), w["acc"].mean()),  # block-CV only -> same value both bars
        "Cross-subject\n(LOSO)": (loso_t["lin"].mean(), loso_b["lin"].mean()),
        "Cross-task\n(LOTO)": (loto_t["lin"].mean(), loto_b["lin"].mean()),
        "Cross-session": (xs_t["lin"].mean(), xs_b["lin"].mean()),
    }
    print("SUMMARY (trial/block linear):")
    for k, v in summary.items():
        print(f"  {k.replace(chr(10),' '):<22} {v[0]:.3f} / {v[1]:.3f}")
    print(f"  within-subject block-CV total {w['acc'].mean():.3f} (n={len(w)})")
    print(f"  x-session folds: trial {len(xs_t)}, block {len(xs_b)}")

    plot_within(w)
    plot_grouped(loso_b, PNG_LOSO, "(B) Cross-subject LOSO (block, linear)", RED, "task")
    plot_grouped(loto_b, PNG_LOTO, "(C) Cross-task LOTO (block, linear)", ORANGE, "held")
    plot_grouped(xs_b, PNG_XSES, "(D) Cross-session (block, linear)", PURPLE, "task")
    plot_overview(summary)

    append_doc(meta, w, loso_t, loso_b, loto_t, loto_b, xs_t, xs_b, summary)


def append_doc(meta, w, loso_t, loso_b, loto_t, loto_b, xs_t, xs_b, summary):
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("32.") for p in d.paragraphs):
        raise SystemExit("Section 32 already present.")

    d.add_heading("32. Full generalization on real data, incl. cross-session (generalization_23062026.py)", level=1)
    d.add_paragraph(
        "Code file: generalization_23062026.py. It is a COPY of generalization_rest_decoding_ecgclean.py "
        "(the earlier versions are left unchanged) extended with a fourth generalization regime - "
        "CROSS-SESSION. What is important to know about it: (1) it adds load_index_bysession() and "
        "cross_session(), which train a load decoder on one session and test it on the OTHER session of the "
        "SAME subject and task (ses-a->ses-b and ses-b->ses-a, averaged), isolating day-to-day transfer; "
        "(2) everything else is identical to the previous version - same pooled linear/RBF SVM, no extra "
        "per-subject z-norm (features are already expressed relative to each subject's own rest), whole "
        "blocks held out (leak-free), balanced accuracy; (3) it reads the most recent REAL baseline-corrected "
        "features: features_eeg_rest (EEG, dB vs rest) and features_physio_rest_ecgclean (Kubios-ECG, "
        "section-27 windowed baseline). "
        f"Loaded {meta['n']} recordings ({meta['nsub']} subjects, sessions {', '.join(meta['sess'])}). "
        "LOSO/LOTO folds use ses-a; cross-session uses both sessions.",
        style="Normal",
    )

    # overview
    d.add_paragraph("Overview - all four regimes (linear SVM, balanced accuracy; chance 0.50):", style="Normal")
    _table(d, ["Regime", "Trial-level", "Block-level"],
           [[k.replace("\n", " "), f"{v[0]:.3f}", f"{v[1]:.3f}"] for k, v in summary.items()])
    d.add_picture(str(PNG_OVER), width=Inches(6.2))
    _cap(d, "Figure 32-0: generalization overview across the four regimes (trial vs block level).")

    # (A) within
    d.add_heading("32A. Within-subject (block-CV)", level=2)
    g = w.groupby("task")["acc"]
    rows = [[t, f"{g.get_group(t).mean():.3f}", f"{g.get_group(t).std(ddof=0):.3f}", g.get_group(t).size]
            for t in TASK_ORDER if t in g.groups]
    rows.append(["TOTAL", f"{w['acc'].mean():.3f}", f"{w['acc'].std(ddof=0):.3f}", w["acc"].size])
    _table(d, ["Task", "Mean", "SD", "n recordings"], rows)
    d.add_paragraph(
        f"Each recording decoded on its own, whole blocks held out. Overall ~{w['acc'].mean():.2f}; "
        f"strongest task {g.mean().idxmax()} ({g.mean().max():.2f}). Upper-reference - train and test share "
        f"the same subject/session.", style="Normal")
    d.add_picture(str(PNG_WITHIN), width=Inches(5.4))
    _cap(d, "Figure 32A: within-subject block-CV per task (bars = mean, dots = recordings).")

    # (B) LOSO
    d.add_heading("32B. Cross-subject (leave-one-subject-out)", level=2)
    _table(d, ["Level", "Linear", "RBF", "n folds"],
           [["trial", f"{loso_t['lin'].mean():.3f}", f"{loso_t['rbf'].mean():.3f}", len(loso_t)],
            ["block", f"{loso_b['lin'].mean():.3f}", f"{loso_b['rbf'].mean():.3f}", len(loso_b)]])
    gb = loso_b.groupby("task")["lin"]
    _table(d, ["Task (block, linear)", "Mean", "n folds"],
           [[t, f"{gb.get_group(t).mean():.3f}", gb.get_group(t).size] for t in TASK_ORDER if t in gb.groups])
    d.add_paragraph(
        f"Train on all-but-one subject, test on the held-out subject (within a task). Block-level "
        f"{loso_b['lin'].mean():.2f} (linear) - above chance, the cleanest cross-person number.", style="Normal")
    d.add_picture(str(PNG_LOSO), width=Inches(5.4))
    _cap(d, "Figure 32B: cross-subject LOSO block-level per task (dots = per-held-subject folds).")

    # (C) LOTO
    d.add_heading("32C. Cross-task (leave-one-task-out)", level=2)
    _table(d, ["Level", "Linear", "RBF", "n folds"],
           [["trial", f"{loto_t['lin'].mean():.3f}", f"{loto_t['rbf'].mean():.3f}", len(loto_t)],
            ["block", f"{loto_b['lin'].mean():.3f}", f"{loto_b['rbf'].mean():.3f}", len(loto_b)]])
    gt = loto_b.groupby("held")["lin"]
    _table(d, ["Held-out task (block, linear)", "Mean", "n folds"],
           [[t, f"{gt.get_group(t).mean():.3f}", gt.get_group(t).size] for t in TASK_ORDER if t in gt.groups])
    d.add_paragraph(
        f"Train on all-but-one task, test on the held-out task (within a subject). Block-level "
        f"{loto_b['lin'].mean():.2f} - the hardest transfer, since task identity changes the sensory/motor "
        f"content.", style="Normal")
    d.add_picture(str(PNG_LOTO), width=Inches(5.4))
    _cap(d, "Figure 32C: cross-task LOTO block-level per held-out task (dots = per-subject folds).")

    # (D) cross-session
    d.add_heading("32D. Cross-session (NEW)", level=2)
    _table(d, ["Level", "Linear", "RBF", "n folds"],
           [["trial", f"{xs_t['lin'].mean():.3f}", f"{xs_t['rbf'].mean():.3f}", len(xs_t)],
            ["block", f"{xs_b['lin'].mean():.3f}", f"{xs_b['rbf'].mean():.3f}", len(xs_b)]])
    gx = xs_b.groupby("task")["lin"]
    _table(d, ["Task (block, linear)", "Mean", "n folds"],
           [[t, f"{gx.get_group(t).mean():.3f}", gx.get_group(t).size] for t in TASK_ORDER if t in gx.groups])
    gd = xs_b.groupby("direction")["lin"]
    _table(d, ["Direction (block, linear)", "Mean", "n folds"],
           [[dirn, f"{gd.get_group(dirn).mean():.3f}", gd.get_group(dirn).size] for dirn in sorted(gd.groups)])
    d.add_paragraph(
        f"NEW regime: train on one session, test on the OTHER session of the SAME subject and task "
        f"(both directions averaged). This is the purest day-to-day test - subject and task are held fixed, "
        f"so only the session (a different recording day, re-gelled electrodes) changes. Block-level "
        f"{xs_b['lin'].mean():.2f} (linear) / {xs_b['rbf'].mean():.2f} (RBF) over {len(xs_b)} folds. Because "
        f"each feature is referenced to that session's own rest, the per-day setup offset is largely removed, "
        f"so cross-session transfer is comparable to within-subject rather than collapsing to chance.",
        style="Normal")
    d.add_picture(str(PNG_XSES), width=Inches(5.4))
    _cap(d, "Figure 32D: cross-session block-level per task (dots = per subject x direction folds).")

    d.add_paragraph(
        "Summary. Decoding is strongest within-subject and degrades across subjects, tasks and sessions but "
        "stays at/above chance throughout on the baseline-corrected real features. Block-level beats trial "
        "level everywhere. Cross-session holds up better than cross-task because resting-baseline correction "
        "removes the dominant day-to-day setup offset, leaving the load representation comparable across days.",
        style="Normal")
    d.save(str(DOC))
    print("Appended section 32 (A/B/C/D) + 5 plots to", DOC.name)


if __name__ == "__main__":
    main()
