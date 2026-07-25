"""pairwise_bigmatrix_calibz4_10072026.py  -  the labelled 96x96 pairwise transfer matrix for the 15 s
CALIBRATION experiment, ONE per feature set (eeg, physio, eog, eeg_physio, full), in BOTH colour
conventions (blue-high decoding default + red-high fMRI). No-clip diverging TwoSlopeNorm centred on
chance (white=0.50, full range 0.15-0.90). Recordings grouped by task; ticks = subject+session; row=TRAIN,
col=TEST. Reads _winsweep_calibz4_results_10072026. -> _winsweep_calibz4_report_10072026/ . NON-DESTRUCTIVE."""
import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RES = HERE / "_winsweep_calibz4_results_10072026"
OUT = HERE / "_winsweep_calibz4_report_10072026"; OUT.mkdir(exist_ok=True)
SIZE = "w15"
FEATS = ["eeg", "physio", "eog", "eeg_physio", "full"]
# Calibration cells (tested on only blocks 5-8, ~10-25 windows) span the FULL 0-1 range, so the scale
# must be [0,1] to guarantee NO colour clipping (white = 0.50 chance). Values are exact in the xlsx/json.
NORM = mcolors.TwoSlopeNorm(vmin=0.0, vcenter=0.50, vmax=1.0)
TORDER = {"colors": 0, "nback": 1, "rotation": 2, "switch": 3}
TNAME = {"colors": "colour", "nback": "n-back", "rotation": "rotation", "switch": "switch"}


def parse(l):
    m = re.match(r"([a-z]+)_(\d+)([ab])", l)
    return m.group(1), int(m.group(2)), m.group(3)


def heatmap(sub, redhigh):
    p = RES / f"{SIZE}_{sub}.json"
    if not p.exists():
        return None
    res = json.load(open(p)).get("pairwise", {})
    cell = res.get("matrix", {})
    if not cell:
        return None
    cmap = (plt.cm.RdBu_r if redhigh else plt.cm.RdBu).copy(); cmap.set_bad("white")
    labs = sorted({k.split(">")[0] for k in cell} | {k.split(">")[1] for k in cell},
                  key=lambda l: (TORDER.get(parse(l)[0], 9), parse(l)[1], parse(l)[2]))
    idx = {l: i for i, l in enumerate(labs)}
    M = np.full((len(labs), len(labs)), np.nan)
    for k, v in cell.items():
        a, b = k.split(">")
        if v is not None and a in idx and b in idx:
            M[idx[a], idx[b]] = v
    ticklab = [f"{parse(l)[1]}{parse(l)[2]}" for l in labs]
    tasks = [parse(l)[0] for l in labs]
    bounds = [i for i in range(1, len(labs)) if tasks[i] != tasks[i - 1]]
    fig, ax = plt.subplots(figsize=(13.5, 12))
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=NORM)
    ax.set_xticks(range(len(labs))); ax.set_yticks(range(len(labs)))
    ax.set_xticklabels(ticklab, rotation=90, fontsize=4.6); ax.set_yticklabels(ticklab, fontsize=4.6)
    for b in bounds:
        ax.axhline(b - 0.5, color="k", lw=1.1); ax.axvline(b - 0.5, color="k", lw=1.1)
    edges = [0] + bounds + [len(labs)]
    for a, b in zip(edges[:-1], edges[1:]):
        c = (a + b) / 2 - 0.5; name = TNAME.get(tasks[a], tasks[a])
        ax.text(c, -1.6, name, ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.text(-0.085, c, name, transform=ax.get_yaxis_transform(), ha="center", va="center",
                fontsize=12, fontweight="bold", rotation=90)
    conv = "fMRI RED=above chance" if redhigh else "decoding BLUE=above chance"
    ax.set_xlabel("TEST recording  (ticks = subject+session; grouped by task)", fontsize=11, labelpad=8)
    ax.set_ylabel("TRAIN recording  (ticks = subject+session; grouped by task)", fontsize=11, labelpad=26)
    ax.set_title(f"Pairwise train->test balanced accuracy - Z-NORM CALIBRATION, labels NOT used (15 s, {sub})\n"
                 f"target's first 4 blocks seed z-norm ONLY; test on blocks 5-8   |   row=TRAIN, col=TEST; "
                 f"diagonal blank; {conv}", fontsize=11, fontweight="bold", pad=30)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                 label="balanced accuracy  (white = 0.50 chance; full range, no clipping)")
    suffix = "" if redhigh else "_bluehigh"           # red-high (fMRI) is the DEFAULT / lab convention
    out = OUT / f"pairwise_calibz4_{SIZE}_{sub}{suffix}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", pad_inches=0.25); plt.close(fig)
    return out


def main():
    # RED-HIGH (fMRI, lab convention) is the DEFAULT/primary (un-suffixed). Set PW_BLUEHIGH=1 to ALSO
    # emit the decoding blue-high alternate (suffixed _bluehigh).
    import os
    conventions = [True, False] if os.environ.get("PW_BLUEHIGH") else [True]
    n = 0
    for sub in FEATS:
        for redhigh in conventions:
            out = heatmap(sub, redhigh)
            if out:
                n += 1; print("  ", out.name)
    print(f"saved {n} big pairwise matrices to {OUT.name}")


if __name__ == "__main__":
    main()
