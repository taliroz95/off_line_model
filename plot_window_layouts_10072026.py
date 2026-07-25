"""plot_window_layouts_10072026.py  (diagnostic; imports the sweep extractor read-only, changes nothing)

For EVERY recording, draw the classification-window layout used by the window sweep:
  * x-axis = time (s)
  * background = each BLOCK shaded by its condition (Easy = blue, Hard = red), block boundaries dashed
  * one lane per window size (w2..w60, wblock); every window drawn as its own rectangle exactly where
    tile() placed it (contiguous, non-overlapping; leftover < W at a block end is dropped; a block shorter
    than W or wblock = one whole-block window).
Uses window_sweep_extract_10072026.block_spans / tile on the real recording. Headers only (no data
preload) since only timing/annotations are needed. One PNG per recording, grouped in per-task subfolders
of _window_layouts_10072026/.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mne
mne.set_log_level("ERROR")

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import window_sweep_extract_10072026 as WS
import extract_eeg_10072026 as E

OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_window_layouts_10072026")
OUT.mkdir(exist_ok=True)

SIZES = [("w2", 2.0), ("w4", 4.0), ("w8", 8.0), ("w15", 15.0),
         ("w30", 30.0), ("w60", 60.0), ("wblock", None)]
EASY_C, HARD_C = "#5B8FF9", "#F2637B"     # block shading (Easy / Hard)
WIN_C = ["#20303F", "#8FB0C7"]            # alternating window fill so adjacent windows are distinct
DUR_TASKS = ("color", "nback", "rotation", "switch")


def plot_task(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    raw = mne.io.read_raw_fif(str(fif), preload=False, verbose="ERROR")   # timing/annotations only
    spans = WS.block_spans(raw, subject, session, task, stem)     # [(block, y, start_s, end_s)]
    t_end = max(e for *_x, e in spans)
    t0 = min(s for _b, _y, s, _e in spans)

    fig, ax = plt.subplots(figsize=(16, 8.2))
    n = len(SIZES)

    # --- background: block shading + boundaries + E/H labels ---
    for bk, y, s, e in spans:
        ax.axvspan(s, e, color=(EASY_C if y == 0 else HARD_C), alpha=0.16, lw=0, zorder=0)
        ax.axvline(s, color="0.55", lw=0.8, ls="--", zorder=1)
        ax.text((s + e) / 2, n - 0.35, f"blk {bk}\n{'Easy' if y == 0 else 'Hard'}",
                ha="center", va="bottom", fontsize=8, color="0.25")
    ax.axvline(spans[-1][3], color="0.55", lw=0.8, ls="--", zorder=1)

    # --- lanes: one per window size (w2 at top -> wblock at bottom) ---
    for li, (tag, W) in enumerate(SIZES):
        lane = n - 1 - li                       # so w2 ends up at the top
        wins = WS.tile(spans, W)
        yb, yt = lane + 0.12, lane + 0.72
        for k, (bk, y, a, b, o) in enumerate(wins):
            ax.add_patch(plt.Rectangle((a, yb), b - a, yt - yb,
                                       facecolor=WIN_C[k % 2], edgecolor="white",
                                       linewidth=0.4, zorder=3))
        # count + (for fixed sizes) how many are the short-block fallback (length != W)
        if W is not None:
            fb = sum(1 for (_bk, _y, a, b, _o) in wins if abs((b - a) - W) > 0.05)
            extra = f"  [{fb} whole-block fallback]" if fb else ""
        else:
            extra = ""
        ax.text(t0 - 0.012 * (t_end - t0), lane + 0.42, tag, ha="right", va="center",
                fontsize=11, fontweight="bold")
        ax.text(t_end + 0.006 * (t_end - t0), lane + 0.42, f"n={len(wins)}{extra}",
                ha="left", va="center", fontsize=8.5, color="0.3")

    ax.set_xlim(t0 - 0.10 * (t_end - t0), t_end + 0.13 * (t_end - t0))
    ax.set_ylim(-0.15, n + 0.15)
    ax.set_yticks([])
    ax.set_xlabel("Time (s)", fontsize=11)
    blk_durs = [e - s for _b, _y, s, e in spans]
    ax.set_title(
        f"{task.upper()} — classification-window layout per window size   "
        f"({fif.name})\n"
        f"{len(spans)} blocks, durations {min(blk_durs):.0f}-{max(blk_durs):.0f} s   |   "
        f"windows tile each block from its 1st stimulus; leftover < W dropped; "
        f"block < W or wblock = whole-block window",
        fontsize=11)
    leg = [Patch(facecolor=EASY_C, alpha=0.35, label="Easy block"),
           Patch(facecolor=HARD_C, alpha=0.35, label="Hard block"),
           Patch(facecolor=WIN_C[0], label="window"),
           Patch(facecolor=WIN_C[1], label="next window (alternating shade)")]
    ax.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, -0.16),
              ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.93, top=0.90, bottom=0.14)
    sub_ses = f"{subject}_{session}"
    task_dir = OUT / task
    task_dir.mkdir(parents=True, exist_ok=True)
    out = task_dir / f"window_layout_{task}_{sub_ses}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"Plotting window layouts for {len(fifs)} recordings -> {OUT}")
    ok = 0
    for i, f in enumerate(fifs, 1):
        try:
            out = plot_task(f)
            ok += 1
            print(f"[{i}/{len(fifs)}] {f.name} -> {out.parent.name}/{out.name}")
        except Exception as exc:
            print(f"[{i}/{len(fifs)}] {f.name} FAILED: {exc}")
    print(f"Done. {ok}/{len(fifs)} figures written under {OUT}")


if __name__ == "__main__":
    main()
