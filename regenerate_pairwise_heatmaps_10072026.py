# -*- coding: utf-8 -*-
"""Regenerate the 96x96 pairwise transfer heatmaps with MEANINGFUL axis labels: recordings are grouped
by task (colour/nback/rotation/switch) and, within a task, ordered by subject then session; every
recording is tick-labelled as <subject><session> (e.g. 01a), thick separators delimit the four task
blocks, and each block is named on both margins. Rows = TRAIN recording, columns = TEST recording. Saves
over the existing PNGs and REPLACES the embedded copies inside analysis_summary.docx (matched by their
old bytes). NON-DESTRUCTIVE to data."""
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
IMG = HERE / "_winsweep_report_10072026"; IMG.mkdir(exist_ok=True)
DOC = HERE / "analysis_summary.docx"
TASK_ORDER = {"colors": 0, "nback": 1, "rotation": 2, "switch": 3}
TASK_NAME = {"colors": "colour", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
# No-clip scale (pairwise cells span ~0.16-0.86) + chance-centred diverging map. Default blue=high
# (above chance); PW_REDHIGH=1 -> fMRI convention red=high, saved with a _redhigh filename suffix.
REDHIGH = bool(os.environ.get("PW_REDHIGH"))
NORM = mcolors.TwoSlopeNorm(vmin=0.15, vcenter=0.50, vmax=0.90)
CMAP = (plt.cm.RdBu_r if REDHIGH else plt.cm.RdBu).copy(); CMAP.set_bad("white")
SUFFIX = "_redhigh" if REDHIGH else ""


def parse(lab):
    m = re.match(r"([a-z]+)_(\d+)([ab])", lab)
    task, sub, sess = m.group(1), m.group(2), m.group(3)
    return task, sub, sess


def ordered_labels(cell):
    labs = sorted({k.split(">")[0] for k in cell} | {k.split(">")[1] for k in cell})
    return sorted(labs, key=lambda l: (TASK_ORDER.get(parse(l)[0], 9), int(parse(l)[1]), parse(l)[2]))


def make(size, sub, title_extra=""):
    res = json.load(open(RES / f"{size}_{sub}.json")).get("pairwise", {})
    cell = res.get("matrix", {})
    if not cell:
        return None
    labs = ordered_labels(cell)
    idx = {l: i for i, l in enumerate(labs)}
    M = np.full((len(labs), len(labs)), np.nan)
    for k, v in cell.items():
        a, b = k.split(">")
        if v is not None and a in idx and b in idx:
            M[idx[a], idx[b]] = v
    ticklab = [f"{parse(l)[1]}{parse(l)[2]}" for l in labs]              # e.g. 01a
    tasks = [parse(l)[0] for l in labs]
    bounds = [i for i in range(1, len(labs)) if tasks[i] != tasks[i - 1]]  # task-block edges

    fig, ax = plt.subplots(figsize=(13.5, 12))
    im = ax.imshow(M, cmap=CMAP, norm=NORM)
    ax.set_xticks(range(len(labs))); ax.set_yticks(range(len(labs)))
    ax.set_xticklabels(ticklab, rotation=90, fontsize=4.6)
    ax.set_yticklabels(ticklab, fontsize=4.6)
    for b in bounds:                                                    # task separators
        ax.axhline(b - 0.5, color="k", lw=1.1); ax.axvline(b - 0.5, color="k", lw=1.1)
    # task block labels OUTSIDE the tick labels (axes-fraction offset via the axis transforms)
    edges = [0] + bounds + [len(labs)]
    for a, b in zip(edges[:-1], edges[1:]):
        c = (a + b) / 2 - 0.5; name = TASK_NAME.get(tasks[a], tasks[a])
        ax.text(c, -1.6, name, ha="center", va="bottom", fontsize=12, fontweight="bold")  # top (just above matrix)
        ax.text(-0.085, c, name, transform=ax.get_yaxis_transform(), ha="center", va="center",
                fontsize=12, fontweight="bold", rotation=90)             # left, OUTSIDE the row ticks
    ax.set_xlabel("TEST recording  (ticks = subject+session; grouped by task)", fontsize=11, labelpad=8)
    ax.set_ylabel("TRAIN recording  (ticks = subject+session; grouped by task)", fontsize=11, labelpad=26)
    ax.set_title(f"Pairwise train->test balanced accuracy  ({size}, {sub}){title_extra}\n"
                 f"row = TRAIN recording, column = TEST recording  (diagonal blank; chance 0.50)",
                 fontsize=12, fontweight="bold", pad=30)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                 label="balanced accuracy  (white = 0.50 chance; full range, no clipping)")
    p = IMG / f"pairwise_{size}_{sub}{SUFFIX}.png"
    fig.savefig(p, dpi=130, bbox_inches="tight", pad_inches=0.25); plt.close(fig)
    return p


def replace_in_doc(old_new_bytes):
    """Replace embedded image blobs matched by their OLD bytes."""
    from docx import Document
    d = Document(str(DOC))
    replaced = 0
    for part in d.part.package.iter_parts():
        blob = getattr(part, "_blob", None)
        if blob is None:
            continue
        for old, new in old_new_bytes:
            if blob == old:
                part._blob = new; replaced += 1
    try:
        d.save(str(DOC)); print(f"replaced {replaced} embedded image copies in {DOC.name}")
    except PermissionError:
        print("CANNOT SAVE DOC (open in Word); PNGs updated, embedded copies unchanged.")


def main():
    targets = [("w8", "full"), ("w8", "eeg")]
    old = {}
    if not REDHIGH:                                    # capture current embedded (blue-high) bytes to replace
        for s, sub in targets:
            p = IMG / f"pairwise_{s}_{sub}.png"
            if p.exists():
                old[(s, sub)] = p.read_bytes()
    pairs = []
    for s, sub in targets:
        newp = make(s, sub)
        if newp and (s, sub) in old:
            pairs.append((old[(s, sub)], newp.read_bytes()))
        print("regenerated", newp.name if newp else f"{s}_{sub} (no data)")
    if pairs and not REDHIGH:                          # only the blue-high (default) version goes into the doc
        replace_in_doc(pairs)
    print("done (red-high fMRI PNGs)" if REDHIGH else "done (blue-high; re-embedded in doc)")


if __name__ == "__main__":
    main()
