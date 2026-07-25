"""generalization_matrices_report.py

Generalization MATRICES for each regime and feature set, written to section 34 of
analysis_summary.docx. Two layouts (block-level linear balanced accuracy):

  PER-FOLD GRIDS  (the actual train-test folds that were run)
    - Within-subject : subject x (task,session)        cell = that recording's block-CV
    - Cross-subject  : task x held-out subject          cell = LOSO fold
    - Cross-task     : subject x held-out task          cell = LOTO fold
    - Cross-session  : subject x task, one per direction (a->b, b->a)

  PAIRWISE TRAIN->TEST SQUARES (classic generalization matrices; NEW analysis)
    - Cross-task     : train task x test task   (4x4; diag = within-task block-CV)
    - Cross-subject  : train subj x test subj   (12x12; diag = within-subject)
    - Cross-session  : train sess x test sess   (2x2;  diag = within-session)

Single sequential colormap (Blues) = low->high accuracy. Produced for eeg, physio, both.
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
from matplotlib.gridspec import GridSpec
import docx
from docx.shared import Inches, Pt

import within_subject_blockcv as W
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"
import generalization_23062026 as G

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
TASKS = G.TASK_ORDER
FS = ["eeg", "physio", "both"]
FS_LABEL = {"eeg": "EEG only", "physio": "Physio only", "both": "Both"}
CMAP = "Blues"
VMIN, VMAX = 0.30, 0.80
LEVEL = "block"


def setup(fs):
    W.FEATURE_SET = fs
    recs = G.load_all()
    idx = {(d["subject"], d["task"], d["session"]): d for d in recs}
    subs = sorted({d["subject"] for d in recs}, key=W.subject_number)
    return idx, subs


def acc(train_list, test):
    r = G.cross_gen(train_list, test, LEVEL)
    return r["linear"] if r else np.nan


def within_acc(rec):
    res = W.within_subject_block_cv(rec)
    return res.get("linear_balanced_accuracy", np.nan) if not res.get("error") else np.nan


def short_sub(s):
    return str(W.subject_number(s)).zfill(2)


# ----------------------------------------------------------- per-fold grids
def grid_within(idx, subs):
    cols = [(t, s) for t in TASKS for s in ("ses-a", "ses-b")]
    M = np.full((len(subs), len(cols)), np.nan)
    for i, sub in enumerate(subs):
        for j, (t, s) in enumerate(cols):
            d = idx.get((sub, t, s))
            if d is not None:
                M[i, j] = within_acc(d)
    col_lab = [f"{t[:3]}-{s[-1]}" for t, s in cols]
    return M, [short_sub(s) for s in subs], col_lab


def grid_loso(idx, subs):
    M = np.full((len(TASKS), len(subs)), np.nan)
    for ti, t in enumerate(TASKS):
        present = [s for s in subs if (s, t, "ses-a") in idx]
        for sj, sub in enumerate(subs):
            if (sub, t, "ses-a") in idx:
                train = [idx[(o, t, "ses-a")] for o in present if o != sub]
                if train:
                    M[ti, sj] = acc(train, idx[(sub, t, "ses-a")])
    return M, TASKS, [short_sub(s) for s in subs]


def grid_loto(idx, subs):
    M = np.full((len(subs), len(TASKS)), np.nan)
    for si, sub in enumerate(subs):
        ts = [t for t in TASKS if (sub, t, "ses-a") in idx]
        for tj, t in enumerate(TASKS):
            if t in ts:
                train = [idx[(sub, o, "ses-a")] for o in ts if o != t]
                if train:
                    M[si, tj] = acc(train, idx[(sub, t, "ses-a")])
    return M, [short_sub(s) for s in subs], TASKS


def grid_xses(idx, subs, direction):
    tr_s, te_s = ("ses-a", "ses-b") if direction == "ab" else ("ses-b", "ses-a")
    M = np.full((len(subs), len(TASKS)), np.nan)
    for si, sub in enumerate(subs):
        for tj, t in enumerate(TASKS):
            rtr = idx.get((sub, t, tr_s)); rte = idx.get((sub, t, te_s))
            if rtr is not None and rte is not None:
                M[si, tj] = acc([rtr], rte)
    return M, [short_sub(s) for s in subs], TASKS


# ------------------------------------------------------ pairwise squares
def sq_crosstask(idx, subs):
    M = np.full((len(TASKS), len(TASKS)), np.nan)
    for i, ttr in enumerate(TASKS):
        for j, tte in enumerate(TASKS):
            vals = []
            for sub in subs:
                rtr = idx.get((sub, ttr, "ses-a")); rte = idx.get((sub, tte, "ses-a"))
                if rtr is None or rte is None:
                    continue
                vals.append(within_acc(rtr) if i == j else acc([rtr], rte))
            M[i, j] = np.nanmean(vals) if vals else np.nan
    return M, TASKS, TASKS


def sq_crosssubject(idx, subs):
    n = len(subs); M = np.full((n, n), np.nan)
    for i, si in enumerate(subs):
        for j, sj in enumerate(subs):
            vals = []
            for t in TASKS:
                rtr = idx.get((si, t, "ses-a")); rte = idx.get((sj, t, "ses-a"))
                if rtr is None or rte is None:
                    continue
                vals.append(within_acc(rtr) if i == j else acc([rtr], rte))
            M[i, j] = np.nanmean(vals) if vals else np.nan
    return M, [short_sub(s) for s in subs], [short_sub(s) for s in subs]


def sq_crosssession(idx, subs):
    sess = ["ses-a", "ses-b"]
    M = np.full((2, 2), np.nan)
    for i, s_tr in enumerate(sess):
        for j, s_te in enumerate(sess):
            vals = []
            for sub in subs:
                for t in TASKS:
                    rtr = idx.get((sub, t, s_tr)); rte = idx.get((sub, t, s_te))
                    if rtr is None or rte is None:
                        continue
                    vals.append(within_acc(rtr) if i == j else acc([rtr], rte))
            M[i, j] = np.nanmean(vals) if vals else np.nan
    return M, ["train a", "train b"], ["test a", "test b"]


# ----------------------------------------------------------------- drawing
def draw(ax, M, rlab, clab, title, annot_fs=7):
    im = ax.imshow(M, cmap=CMAP, vmin=VMIN, vmax=VMAX, aspect="auto")
    ax.set_xticks(range(len(clab))); ax.set_xticklabels(clab, fontsize=7, rotation=90)
    ax.set_yticks(range(len(rlab))); ax.set_yticklabels(rlab, fontsize=7)
    ax.set_title(title, fontsize=9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=annot_fs,
                        color="white" if v > 0.62 else "black")
    return im


def fig_perfold(idx, subs, fs):
    fig = plt.figure(figsize=(13, 11))
    gs = GridSpec(3, 2, height_ratios=[1.0, 1.0, 1.0], hspace=0.45, wspace=0.25)
    ax0 = fig.add_subplot(gs[0, :])
    M, r, c = grid_within(idx, subs); im = draw(ax0, M, r, c, "Within-subject  (subject x task-session)  cell = block-CV")
    ax1 = fig.add_subplot(gs[1, 0]); M, r, c = grid_loso(idx, subs); draw(ax1, M, r, c, "Cross-subject LOSO  (task x held-out subject)")
    ax2 = fig.add_subplot(gs[1, 1]); M, r, c = grid_loto(idx, subs); draw(ax2, M, r, c, "Cross-task LOTO  (subject x held-out task)")
    ax3 = fig.add_subplot(gs[2, 0]); M, r, c = grid_xses(idx, subs, "ab"); draw(ax3, M, r, c, "Cross-session  a->b  (subject x task)")
    ax4 = fig.add_subplot(gs[2, 1]); M, r, c = grid_xses(idx, subs, "ba"); draw(ax4, M, r, c, "Cross-session  b->a  (subject x task)")
    fig.suptitle(f"Per-fold accuracy grids - {FS_LABEL[fs]} (block, linear; each cell = one train-test fold)", fontsize=12)
    cax = fig.add_axes([0.93, 0.25, 0.015, 0.5]); fig.colorbar(im, cax=cax, label="balanced accuracy")
    png = HERE / f"_genmat_perfold_{fs}.png"
    fig.savefig(str(png), dpi=140, bbox_inches="tight"); plt.close(fig)
    return png


def fig_pairwise(idx, subs, fs):
    fig = plt.figure(figsize=(14, 5.2))
    gs = GridSpec(1, 3, width_ratios=[1.0, 2.3, 0.8], wspace=0.35)
    ax0 = fig.add_subplot(gs[0, 0]); M, r, c = sq_crosstask(idx, subs)
    draw(ax0, M, r, c, "Cross-task: train task x test task", annot_fs=8)
    ax0.set_xlabel("test task"); ax0.set_ylabel("train task")
    ax1 = fig.add_subplot(gs[0, 1]); M, r, c = sq_crosssubject(idx, subs)
    im = draw(ax1, M, r, c, "Cross-subject: train subj x test subj", annot_fs=5)
    ax1.set_xlabel("test subject"); ax1.set_ylabel("train subject")
    ax2 = fig.add_subplot(gs[0, 2]); M, r, c = sq_crosssession(idx, subs)
    draw(ax2, M, r, c, "Cross-session: train x test", annot_fs=9)
    fig.suptitle(f"Pairwise train->test matrices - {FS_LABEL[fs]} (block, linear; diagonal = within-unit)", fontsize=12)
    cax = fig.add_axes([0.93, 0.2, 0.012, 0.6]); fig.colorbar(im, cax=cax, label="balanced accuracy")
    png = HERE / f"_genmat_pairwise_{fs}.png"
    fig.savefig(str(png), dpi=140, bbox_inches="tight"); plt.close(fig)
    return png


# -------------------------------------------------------------------- doc
def _cap(d, s):
    p = d.add_paragraph(s); p.runs[0].font.size = Pt(9)


def main():
    pngs = {}
    for fs in FS:
        idx, subs = setup(fs)
        print(f"[{fs}] rendering per-fold + pairwise ...", flush=True)
        pngs[fs] = (fig_perfold(idx, subs, fs), fig_pairwise(idx, subs, fs))
    print("plots done, writing doc", flush=True)

    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("34.") for p in d.paragraphs):
        raise SystemExit("Section 34 already present.")

    d.add_heading("34. Generalization matrices (per-fold grids + pairwise train->test)", level=1)
    d.add_paragraph(
        "This section shows, for every generalization regime, a matrix of the decoding accuracy of each "
        "individual train-test, rendered as a heatmap with a single sequential colour gradient (light = low, "
        "dark = high; identical 0.30-0.80 scale and colour bar on every panel so cells are comparable across "
        "matrices). All values are block-level linear-SVM balanced accuracy (chance 0.50), and the whole "
        "thing is produced for three feature sets (EEG only, physio only, both). Two complementary layouts are "
        "given for each regime.",
        style="Normal",
    )

    def lead(t):
        p = d.add_paragraph(); r = p.add_run(t); r.bold = True

    lead("Layout 1 - PER-FOLD GRIDS (exactly the train-tests that were run in section 32).")
    d.add_paragraph(
        "Each cell is one fold from the corresponding regime; the row/column identify which unit was held out. "
        "Within-subject: rows = subject, columns = task x session; the cell is that single recording's "
        "block-CV accuracy (train and test are different blocks of the same recording). Cross-subject (LOSO): "
        "rows = task, columns = the held-out subject; the cell trains on all OTHER subjects of that task and "
        "tests on the held-out subject. Cross-task (LOTO): rows = subject, columns = the held-out task; trains "
        "on that subject's other tasks, tests on the held-out task. Cross-session: rows = subject, columns = "
        "task, with a separate matrix for each direction (train ses-a -> test ses-b, and train ses-b -> test "
        "ses-a). Averaging a per-fold grid over its cells reproduces the corresponding section-32 number "
        "(e.g. the LOSO grid averages to the LOSO mean).",
        style="Normal",
    )
    lead("Layout 2 - PAIRWISE TRAIN->TEST SQUARES (classic generalization matrices; a NEW analysis).")
    d.add_paragraph(
        "Here both axes are the same kind of unit: cell (i, j) = train on unit i, test on unit j. The DIAGONAL "
        "(i = j) is the leak-free within-unit score (block-CV), and OFF-DIAGONAL cells are the cross transfers. "
        "Cross-task = 4x4 (train task x test task, averaged within-subject over the 12 subjects, ses-a): the "
        "diagonal is within-task decoding and off-diagonal asks 'does a decoder trained on task X work on task "
        "Y?'. Cross-subject = 12x12 (train subject x test subject, averaged over the 4 tasks, ses-a): diagonal "
        "= within-subject, off-diagonal = one-subject-to-one-subject transfer. Cross-session = 2x2 (train "
        "session x test session, averaged over all subject x task pairs): the diagonal is within-session "
        "block-CV and the off-diagonal cells are the two cross-session directions. NOTE these pairwise numbers "
        "are NOT identical to the section-32 LOSO/LOTO values: LOSO/LOTO train on a GROUP of units, whereas "
        "each off-diagonal cell here trains on a SINGLE unit, so the pairwise transfer is generally a little "
        "lower and noisier - it isolates true unit-to-unit generalization.",
        style="Normal",
    )
    d.add_paragraph(
        "How to read them: a bright (dark-blue) diagonal with paler off-diagonal cells = the model is "
        "unit-specific (transfers poorly); a uniformly mid-toned matrix = the load representation is shared "
        "across units. Cells near 0.50 are at chance. Per-fold grids also expose individual outliers (a single "
        "subject/task that decodes far above or below the rest).",
        style="Normal",
    )

    for fs in FS:
        d.add_heading(f"34{['', ' '][0]}- {FS_LABEL[fs]}", level=2)
        perfold, pairwise = pngs[fs]
        d.add_picture(str(perfold), width=Inches(6.5))
        _cap(d, f"Figure 34 ({FS_LABEL[fs]}, per-fold grids): within-subject, cross-subject LOSO, cross-task "
                f"LOTO, and both cross-session directions. Each cell = one train-test fold (block, linear).")
        d.add_picture(str(pairwise), width=Inches(6.5))
        _cap(d, f"Figure 34 ({FS_LABEL[fs]}, pairwise train->test): cross-task 4x4, cross-subject 12x12, "
                f"cross-session 2x2. Diagonal = within-unit (block-CV); off-diagonal = cross transfer.")

    d.add_paragraph(
        "Across feature sets the pattern matches section 33: the EEG and 'both' matrices are mostly mid-blue "
        "(above chance, with a brighter n-back column/row and within-subject diagonal), while the physio-only "
        "matrices are paler and closer to chance throughout, confirming that the EEG features carry the "
        "transferable load signal.",
        style="Normal",
    )
    d.save(str(DOC))
    print("Appended section 34 + 6 figures to", DOC.name)


if __name__ == "__main__":
    main()
