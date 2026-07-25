# -*- coding: utf-8 -*-
"""pairwise_submatrices_10072026.py  -  carve the 96x96 pairwise transfer matrix (w8, full feature set)
into interpretable sub-matrices WITHOUT averaging (every cell is one recording->recording accuracy):
  1. cross-session   : per task, 24x24 (ses-a|ses-b), only the a->b and b->a quadrants shown.
  2. cross-subject   : ses-a (12x12), ses-b (12x12), both (24x24), diff-subject cells only.
  3. cross-task      : training-task and test-task views, each for ses-a / ses-b / both (all subjects).
  4. within-recording: one bar per recording, grouped by task (chance 0.50).
Rows = TRAIN recording, cols = TEST recording; Blues 0.40-0.70; ticks = subject+session.
-> _pairwise_submatrices_10072026/*.png . NON-DESTRUCTIVE."""
import json
import re
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RES = HERE / "_winsweep_results_10072026"
# Colour convention: default = blue high (above chance). Set PW_REDHIGH=1 for the fMRI convention
# (RED = high / above chance, BLUE = low / below chance) -> written to a SEPARATE _redhigh folder.
REDHIGH = bool(os.environ.get("PW_REDHIGH"))
OUT = HERE / ("_pairwise_submatrices_10072026_redhigh" if REDHIGH else "_pairwise_submatrices_10072026")
OUT.mkdir(exist_ok=True)
SIZE, SUB = "w8", "full"
TASKS = ["colors", "nback", "rotation", "switch"]
TNAME = {"colors": "colour", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
TCOL = {"colors": "#4C72B0", "nback": "#DD8452", "rotation": "#55A868", "switch": "#C44E52"}
# Scale chosen to COVER THE FULL DATA RANGE so no value is clipped (pairwise cells span ~0.16-0.86).
# Diverging map CENTRED on chance (0.50): blue = above chance, white = 0.50, red = below chance.
VMIN, VCENTER, VMAX = 0.15, 0.50, 0.90
NORM = mcolors.TwoSlopeNorm(vmin=VMIN, vcenter=VCENTER, vmax=VMAX)
# default RdBu: low->red, high->blue (blue = above chance). REDHIGH uses RdBu_r: high->red (fMRI convention).
CMAP = (plt.cm.RdBu_r if REDHIGH else plt.cm.RdBu).copy(); CMAP.set_bad("white")

_res = json.load(open(RES / f"{SIZE}_{SUB}.json"))
CELL = _res["pairwise"]["matrix"]
WITHIN = _res.get("within", {}).get("per_recording", {})
LABELS = sorted({k.split(">")[0] for k in CELL} | {k.split(">")[1] for k in CELL})


def parse(l):
    m = re.match(r"([a-z]+)_(\d+)([ab])", l)
    return m.group(1), int(m.group(2)), m.group(3)


def recs_of(task=None, sess=None):
    out = [l for l in LABELS if (task is None or parse(l)[0] == task) and (sess is None or parse(l)[2] == sess)]
    return sorted(out, key=lambda l: (TASKS.index(parse(l)[0]), parse(l)[2], parse(l)[1]))


def tick(l, withtask=False):
    t, s, e = parse(l)
    return (f"{TNAME[t][:3]}." if withtask else "") + f"{s:02d}{e}"


def build(rows, cols, show):
    M = np.full((len(rows), len(cols)), np.nan)
    for i, a in enumerate(rows):
        for j, b in enumerate(cols):
            if a != b and show(a, b):
                v = CELL.get(f"{a}>{b}")
                if v is not None:
                    M[i, j] = float(v)
    return np.ma.masked_invalid(M)


def seps(labs, key):
    """separator positions + (center,label) group markers by a grouping key(label)."""
    vals = [key(l) for l in labs]
    edges = [i for i in range(1, len(labs)) if vals[i] != vals[i - 1]]
    bnds = [0] + edges + [len(labs)]
    groups = [((a + b) / 2 - 0.5, vals[a]) for a, b in zip(bnds[:-1], bnds[1:])]
    return edges, groups


def draw(ax, M, rows, cols, rowkey=None, colkey=None, rlab=True, clab=True, fs=4.2):
    im = ax.imshow(M, cmap=CMAP, norm=NORM, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(rows)))
    ax.set_xticklabels([tick(c) for c in cols], rotation=90, fontsize=fs) if clab else ax.set_xticklabels([])
    ax.set_yticklabels([tick(r) for r in rows], fontsize=fs) if rlab else ax.set_yticklabels([])
    if rowkey:
        e, g = seps(rows, rowkey)
        for s in e:
            ax.axhline(s - 0.5, color="k", lw=0.9)
        for c, lab in g:
            ax.text(-0.11, c, lab, transform=ax.get_yaxis_transform(), ha="center", va="center",
                    rotation=90, fontsize=8, fontweight="bold")
    if colkey:
        e, g = seps(cols, colkey)
        for s in e:
            ax.axvline(s - 0.5, color="k", lw=0.9)
        for c, lab in g:
            ax.text(c, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8, fontweight="bold")
    return im


def finish(fig, title):
    fig.suptitle(title, fontsize=13, fontweight="bold")
    cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax,
                 label="balanced accuracy  (white = 0.50 chance; full range, no clipping)")
    fig.tight_layout(rect=(0, 0, 0.9, 0.95))


# ---------- 1. CROSS-SESSION (per task, 24x24, only cross-session quadrants) ----------
def plot_cross_session():
    fig, axes = plt.subplots(2, 2, figsize=(15, 14)); axes = axes.ravel()
    for ax, task in zip(axes, TASKS):
        rows = sorted(recs_of(task), key=lambda l: (parse(l)[2], parse(l)[1]))   # session-blocked
        M = build(rows, rows, show=lambda a, b: parse(a)[2] != parse(b)[2])       # different session only
        draw(ax, M, rows, rows, rowkey=lambda l: "ses-" + parse(l)[2],
             colkey=lambda l: "ses-" + parse(l)[2])
        ax.set_title(f"{TNAME[task]}  (row=TRAIN, col=TEST)", fontsize=11, fontweight="bold", pad=24)
    finish(fig, "Cross-session pairwise transfer (only train/test from DIFFERENT sessions; 24x24 per task, "
                "w8 full)\nblank = same-session pairs; ticks = subject+session")
    fig.savefig(OUT / "1_crosssession_bytask.png", dpi=115); plt.close(fig)


# ---------- 2. CROSS-SUBJECT (ses-a, ses-b, both) ----------
def plot_cross_subject(sess, fname):
    fig, axes = plt.subplots(2, 2, figsize=(15, 14)); axes = axes.ravel()
    for ax, task in zip(axes, TASKS):
        rows = recs_of(task, sess) if sess else sorted(recs_of(task), key=lambda l: (parse(l)[2], parse(l)[1]))
        M = build(rows, rows, show=lambda a, b: parse(a)[1] != parse(b)[1])        # different subject
        rk = (lambda l: "ses-" + parse(l)[2]) if sess is None else None
        draw(ax, M, rows, rows, rowkey=rk, colkey=rk)
        ax.set_title(f"{TNAME[task]}  (row=TRAIN, col=TEST)", fontsize=11, fontweight="bold", pad=24)
    tag = f"session {sess}" if sess else "both sessions"
    finish(fig, f"Cross-subject pairwise transfer, {tag} (only DIFFERENT-subject pairs; per task, w8 full)\n"
                "blank = same-subject cells; ticks = subject+session")
    fig.savefig(OUT / fname, dpi=115); plt.close(fig)


# ---------- 3. CROSS-TASK (training-task / test-task, per session, all subjects) ----------
def plot_cross_task(mode, sess, fname):
    fig, axes = plt.subplots(2, 2, figsize=(17, 15)); axes = axes.ravel()
    for ax, task in zip(axes, TASKS):
        this = recs_of(task, sess)
        other = [l for l in (recs_of(sess=sess)) if parse(l)[0] != task]
        if mode == "train":
            rows, cols = this, other                                              # train=task, test=others
            rk, ck = None, (lambda l: TNAME[parse(l)[0]])
            ttl = f"TRAIN = {TNAME[task]}  ->  test = other tasks"
        else:
            rows, cols = other, this                                              # train=others, test=task
            rk, ck = (lambda l: TNAME[parse(l)[0]]), None
            ttl = f"test = {TNAME[task]}  <-  TRAIN = other tasks"
        M = build(rows, cols, show=lambda a, b: True)                             # all subjects
        draw(ax, M, rows, cols, rowkey=rk, colkey=ck, fs=3.4)
        ax.set_title(ttl, fontsize=10.5, fontweight="bold", pad=24)
    tag = f"session {sess}" if sess else "both sessions"
    what = "training task" if mode == "train" else "test task"
    finish(fig, f"Cross-task pairwise transfer - by {what}, {tag} (all subject pairs; w8 full)\n"
                "row=TRAIN, col=TEST; ticks = subject+session; task blocks separated")
    fig.savefig(OUT / fname, dpi=115); plt.close(fig)


# ---------- 4. WITHIN-RECORDING (bars) ----------
def plot_within():
    recs = sorted(WITHIN, key=lambda l: (TASKS.index(parse(l)[0]), parse(l)[1], parse(l)[2]))
    vals = [WITHIN[l] for l in recs]
    cols = [TCOL[parse(l)[0]] for l in recs]
    fig, ax = plt.subplots(figsize=(20, 6))
    ax.bar(range(len(recs)), vals, color=cols)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(recs))); ax.set_xticklabels([tick(l) for l in recs], rotation=90, fontsize=5)
    ax.set_ylim(0.35, max(0.75, max(vals) + 0.03)); ax.set_ylabel("within-recording balanced acc")
    ax.set_xlim(-1, len(recs))
    e, g = seps(recs, lambda l: parse(l)[0])
    for s in e:
        ax.axvline(s - 0.5, color="0.5", lw=0.8)
    for c, lab in g:
        ax.text(c, 0.73, TNAME[lab], ha="center", va="top", fontsize=12, fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=TCOL[t], label=TNAME[t]) for t in TASKS], loc="upper right", fontsize=9)
    ax.set_title("Within-recording block-CV balanced accuracy per recording (w8 full; chance 0.50)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "4_within_recording_bars.png", dpi=120); plt.close(fig)


def main():
    plot_cross_session()
    plot_cross_subject("a", "2_crosssubject_sesA_bytask.png")
    plot_cross_subject("b", "2_crosssubject_sesB_bytask.png")
    plot_cross_subject(None, "2_crosssubject_both_bytask.png")
    for sess, tag in [("a", "sesA"), ("b", "sesB"), (None, "both")]:
        plot_cross_task("train", sess, f"3_crosstask_TRAINtask_{tag}.png")
        plot_cross_task("test", sess, f"3_crosstask_TESTtask_{tag}.png")
    plot_within()
    print("saved", len(list(OUT.glob("*.png"))), "figures to", OUT.name)
    for p in sorted(OUT.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
