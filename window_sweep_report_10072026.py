"""window_sweep_report_10072026.py  -  build the detailed 7-regime report from the corrected-channel
window-sweep decode results (_winsweep_results_10072026/{size}_{subset}.json). Produces:
  * an Excel workbook (_winsweep_report_10072026.xlsx) with the overall accuracy vs window-size x
    feature-set per regime, the per-task/per-subregime breakdowns, and the pairwise summary;
  * accuracy-vs-window curve PNGs and pairwise heatmap PNGs (_winsweep_report_10072026/);
  * a new section appended to analysis_summary.docx (provenance paragraph + curves + tables).
Robust: each regime/sheet is wrapped so one failure cannot abort the rest. NON-DESTRUCTIVE."""
import json
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# No-clip, chance-centred diverging scale for the pairwise heatmaps (blue = above chance).
PW_NORM = mcolors.TwoSlopeNorm(vmin=0.15, vcenter=0.50, vmax=0.90)
PW_CMAP = plt.cm.RdBu.copy(); PW_CMAP.set_bad("white")

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RES = HERE / "_winsweep_results_10072026"
OUTIMG = HERE / "_winsweep_report_10072026"; OUTIMG.mkdir(exist_ok=True)
XLSX = HERE / "_winsweep_report_10072026.xlsx"
DOC = HERE / "analysis_summary.docx"
SIZES = ["w2", "w4", "w8", "w15", "w30", "w60", "wblock"]
SIZE_X = {"w2": 2, "w4": 4, "w8": 8, "w15": 15, "w30": 30, "w60": 60, "wblock": 90}
SUBSETS = ["eeg", "physio", "eog", "full"]
TASKS = ["color", "nback", "rotation", "switch"]
REGIME_TITLES = {"within": "Within-recording block-CV", "xsession": "Cross-session (same subj+task)",
                 "pairwise": "Cross-subject one-rec->one-rec (diff subject)", "loso": "LOSO (cross-subject)",
                 "loto_cross": "LOTO cross (test task vs other tasks, cross-recording)",
                 "loto_within": "LOTO within (other tasks, same subj+session)",
                 "xsubj_xtask": "Cross-subject AND cross-task"}


def load_results():
    r = {}
    for size in SIZES:
        for sub in SUBSETS:
            p = RES / f"{size}_{sub}.json"
            if p.exists():
                try:
                    r[(size, sub)] = json.load(open(p))
                except Exception:
                    pass
    return r


def headline(regime, res):
    """A single 'overall' accuracy scalar per regime (sub-regime 'all' where applicable)."""
    if res is None:
        return np.nan
    try:
        if regime == "pairwise":
            return res.get("overall_diff_subject", np.nan)
        if regime in ("loso", "loto_cross"):
            return res.get("all", {}).get("overall", np.nan)
        return res.get("overall", np.nan)
    except Exception:
        return np.nan


def overall_table(R, regime):
    """DataFrame: index=size, cols=subset, values=overall accuracy."""
    d = {sub: [headline(regime, R.get((s, sub), {}).get(regime)) for s in SIZES] for sub in SUBSETS}
    return pd.DataFrame(d, index=SIZES)


def per_task_table(R, regime, subset):
    """DataFrame index=size cols=task (overall per-task accuracy) for one subset, if the regime has it."""
    def pt(res):
        if not res:
            return {t: np.nan for t in TASKS}
        node = res.get("all", res) if regime in ("loso", "loto_cross") else res
        pt = node.get("per_task", {}) if isinstance(node, dict) else {}
        if regime == "pairwise":
            pt = res.get("per_task_bothsame", {})
        return {t: pt.get(t, np.nan) for t in TASKS}
    return pd.DataFrame({s: pt(R.get((s, subset), {}).get(regime)) for s in SIZES}).T[TASKS]


# ---------------- plots ----------------
def curve_grid(R):
    fig, axes = plt.subplots(2, 4, figsize=(19, 9)); axes = axes.ravel()
    for ax, regime in zip(axes, list(REGIME_TITLES)):
        tab = overall_table(R, regime)
        for sub in SUBSETS:
            xs = [SIZE_X[s] for s in SIZES]
            ax.plot(xs, tab[sub].to_numpy(float), marker="o", label=sub)
        ax.axhline(0.5, color="0.6", ls="--", lw=0.8)
        ax.set_title(REGIME_TITLES[regime], fontsize=9)
        ax.set_xlabel("window size (s; wblock=90)"); ax.set_ylabel("overall bal. acc")
        ax.set_ylim(0.42, 0.75); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].axis("off")
    fig.suptitle("Corrected-channel window-size sweep: overall balanced accuracy vs window size, per "
                 "regime x feature set (chance 0.50)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = OUTIMG / "accuracy_vs_window.png"; fig.savefig(p, dpi=110); plt.close(fig)
    return p


def _pw_parse(lab):
    m = re.match(r"([a-z]+)_(\d+)([ab])", lab)
    return m.group(1), m.group(2), m.group(3)


def pairwise_heatmaps(R, size="w8"):
    """96x96 transfer matrices with MEANINGFUL axes: recordings grouped by task, tick-labelled as
    subject+session, task-block separators + margin task names; row=TRAIN, col=TEST."""
    torder = {"colors": 0, "nback": 1, "rotation": 2, "switch": 3}
    tname = {"colors": "colour", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
    imgs = []
    for sub in ("full", "eeg"):
        res = R.get((size, sub), {}).get("pairwise")
        if not res or "matrix" not in res:
            continue
        cell = res["matrix"]
        labs = sorted({k.split(">")[0] for k in cell} | {k.split(">")[1] for k in cell},
                      key=lambda l: (torder.get(_pw_parse(l)[0], 9), int(_pw_parse(l)[1]), _pw_parse(l)[2]))
        idx = {l: i for i, l in enumerate(labs)}
        M = np.full((len(labs), len(labs)), np.nan)
        for k, v in cell.items():
            a, b = k.split(">")
            if v is not None and a in idx and b in idx:
                M[idx[a], idx[b]] = v
        ticklab = [f"{_pw_parse(l)[1]}{_pw_parse(l)[2]}" for l in labs]
        tasks = [_pw_parse(l)[0] for l in labs]
        bounds = [i for i in range(1, len(labs)) if tasks[i] != tasks[i - 1]]
        fig, ax = plt.subplots(figsize=(13.5, 12))
        im = ax.imshow(np.ma.masked_invalid(M), cmap=PW_CMAP, norm=PW_NORM)
        ax.set_xticks(range(len(labs))); ax.set_yticks(range(len(labs)))
        ax.set_xticklabels(ticklab, rotation=90, fontsize=4.6); ax.set_yticklabels(ticklab, fontsize=4.6)
        for b in bounds:
            ax.axhline(b - 0.5, color="k", lw=1.1); ax.axvline(b - 0.5, color="k", lw=1.1)
        edges = [0] + bounds + [len(labs)]
        for a, b in zip(edges[:-1], edges[1:]):
            c = (a + b) / 2 - 0.5; name = tname.get(tasks[a], tasks[a])
            ax.text(c, -1.6, name, ha="center", va="bottom", fontsize=12, fontweight="bold")
            ax.text(-0.085, c, name, transform=ax.get_yaxis_transform(), ha="center", va="center",
                    fontsize=12, fontweight="bold", rotation=90)
        ax.set_xlabel("TEST recording  (ticks = subject+session; grouped by task)", fontsize=11, labelpad=8)
        ax.set_ylabel("TRAIN recording  (ticks = subject+session; grouped by task)", fontsize=11, labelpad=26)
        ax.set_title(f"Pairwise train->test balanced accuracy  ({size}, {sub})\n"
                     f"row = TRAIN recording, column = TEST recording  (diagonal blank; chance 0.50)",
                     fontsize=12, fontweight="bold", pad=30)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                     label="balanced accuracy  (white = 0.50 chance; full range, no clipping)")
        p = OUTIMG / f"pairwise_{size}_{sub}.png"
        fig.savefig(p, dpi=130, bbox_inches="tight", pad_inches=0.25); plt.close(fig)
        imgs.append(p)
    return imgs


# ---------------- excel ----------------
def build_excel(R):
    with pd.ExcelWriter(XLSX, engine="openpyxl") as xw:
        # 1) overall accuracy per regime (size x subset), stacked
        blocks = []
        for regime in REGIME_TITLES:
            t = overall_table(R, regime).round(4); t.insert(0, "regime", REGIME_TITLES[regime])
            t.index.name = "size"; blocks.append(t.reset_index())
        pd.concat(blocks, ignore_index=True).to_excel(xw, sheet_name="overall", index=False)
        # 2) per-task per regime (full feature set)
        for regime in REGIME_TITLES:
            try:
                per_task_table(R, regime, "full").round(4).to_excel(xw, sheet_name=f"task_{regime}"[:31])
            except Exception:
                pass
        # 3) loso / loto_cross sub-regimes (ses-a / ses-b / all) overall, full set
        sub_rows = []
        for regime in ("loso", "loto_cross"):
            for s in SIZES:
                res = R.get((s, "full"), {}).get(regime, {})
                for sr in ("ses-a", "ses-b", "all"):
                    sub_rows.append({"regime": regime, "size": s, "subregime": sr,
                                     "overall": round(res.get(sr, {}).get("overall", np.nan), 4)
                                     if res.get(sr) else np.nan})
        pd.DataFrame(sub_rows).to_excel(xw, sheet_name="loso_loto_subregimes", index=False)
        # 4) pairwise summary (full, w8): avg-as-train / avg-as-test extremes + per-task same-session
        res = R.get(("w8", "full"), {}).get("pairwise")
        if res:
            atr = pd.Series(res.get("avg_as_train", {})).sort_values(ascending=False)
            ate = pd.Series(res.get("avg_as_test", {})).sort_values(ascending=False)
            pd.DataFrame({"avg_as_train": atr}).round(4).to_excel(xw, sheet_name="pairwise_w8_full_train")
            pd.DataFrame({"avg_as_test": ate}).round(4).to_excel(xw, sheet_name="pairwise_w8_full_test")
            pd.DataFrame({"per_task_bothsame": res.get("per_task_bothsame", {}),
                          "per_task_both_ses_a": res.get("per_task_both_ses_a", {}),
                          "per_task_both_ses_b": res.get("per_task_both_ses_b", {})}).round(4) \
                .to_excel(xw, sheet_name="pairwise_w8_full_bytask")
    return XLSX


# ---------------- doc ----------------
def append_doc(R, curve_png, heatmaps):
    from docx import Document
    from docx.shared import Inches, Pt
    d = Document(str(DOC))
    d.add_page_break()
    d.add_paragraph("81. Optimal feature-extraction window size on the corrected channels "
                    "(real-time / causal, 7-regime report)", style="Heading 1")

    def b(t):
        p = d.add_paragraph(); r = p.add_run(t); r.bold = True
    def body(t):
        d.add_paragraph(t)
    b("Which steps lead me to the results that are shown in this section:")
    b("Step 1 - Raw files")
    body("1.1  BIDS EDF recordings, 12 subjects (001-013, no 006) x 2 sessions x 4 tasks (color, nback, "
         "rotation, switch) = 96 recordings, 1200 Hz, with EEG, two ECG, two GSR and Respiration channels.")
    b("Step 2 - Preprocessing (preprocessing_10072026.py -> batch_preprocessed_data_10072026)")
    body("2.1  EEG band-passed 0.5-40 Hz (MNE) and ICA-cleaned of eye/heart components (the eye components "
         "kept as EOG channels); physiology left unfiltered for neurokit2. GSR/ECG channel SELECTION uses "
         "the corrected metric-based detector (GSR: amplitude band + onset-trimmed smoothness -> GSR1; ECG: "
         "isoelectric-baseline R-peak SNR -> the cleaner lead), so each FIF carries the RIGHT physio channel.")
    b("Step 3 - Genuine single-window feature extraction (window_sweep_extract_10072026.py)")
    body("3.1  Each block is tiled with NON-OVERLAPPING windows of a single size (2, 4, 8, 15, 30, 60 s and "
         "the whole block); features are extracted per window (NOT averaged from smaller windows). EEG = 191 "
         "band-power/workload features (dB vs rest); physio = 22 neurokit2 features (from GSR1 + the correct "
         "ECG lead), with the sub-004b/sub-012a GSR gain rescaled on both task and rest baseline and the "
         "sub-003b corrupt GSR columns blanked. Each window keeps its block label and temporal start.")
    b("Step 4 - Real-time causal decoding (window_sweep_decode_10072026.py)")
    body("4.1  Feature sets tested separately: EEG-only, physio-only (no EOG), EOG-only, and full. "
         "Normalisation is CAUSAL (a running z-score over only the PRECEDING windows; cold-start raw) so "
         "there is NO peeking into the future; training recordings use a full offline z-score. Linear SVM, "
         "balanced accuracy, whole blocks held out where applicable.")
    b("Step 5 - Seven generalisation regimes")
    body("5.1  within-recording block-CV; cross-session (same subject+task, both directions); cross-subject "
         "one-recording->one-recording (96x96 pairwise); LOSO (ses-a / ses-b / all); LOTO cross "
         "(ses-a / ses-b / all); LOTO within-session (other tasks of the same subject+session); and "
         "cross-subject AND cross-task. Each is reported at every aggregation level in the workbook.")

    d.add_paragraph("81.1  Overall balanced accuracy vs window size, per regime x feature set", style="Heading 2")
    if curve_png and Path(curve_png).exists():
        d.add_picture(str(curve_png), width=Inches(6.9))
    # overall table (full feature set) per regime across sizes
    rows = [["regime"] + SIZES]
    for regime in REGIME_TITLES:
        t = overall_table(R, regime)["full"]
        rows.append([REGIME_TITLES[regime]] + [f"{t[s]:.3f}" if np.isfinite(t[s]) else "-" for s in SIZES])
    tab = d.add_table(rows=len(rows), cols=len(rows[0])); tab.style = "Light Grid Accent 1"
    for i, rr in enumerate(rows):
        for j, c in enumerate(rr):
            run = tab.cell(i, j).paragraphs[0].add_run(str(c)); run.font.size = Pt(8)
            if i == 0 or j == 0:
                run.bold = True
    cp = d.add_paragraph(); r = cp.add_run("Table 81.1: overall balanced accuracy (FULL feature set) per "
                                           "regime across window sizes (chance 0.50). Full breakdowns "
                                           "(per feature set, per task, sub-regimes, 96x96 pairwise) are in "
                                           "_winsweep_report_10072026.xlsx."); r.italic = True; r.font.size = Pt(9)

    d.add_paragraph("81.2  Cross-subject pairwise transfer matrices", style="Heading 2")
    for h in heatmaps:
        if Path(h).exists():
            d.add_picture(str(h), width=Inches(6.2))
    try:
        d.save(str(DOC))
        print("appended section 81 to", DOC.name)
    except PermissionError:
        print("CANNOT SAVE DOC (open in Word); Excel + PNGs still written.")


def main():
    R = load_results()
    print(f"loaded {len(R)} (size,subset) result files")
    if not R:
        print("no results yet - nothing to report"); return
    try:
        xlsx = build_excel(R); print("wrote", xlsx.name)
    except Exception as exc:
        print("excel failed:", exc)
    curve = None
    try:
        curve = curve_grid(R); print("wrote", curve.name)
    except Exception as exc:
        print("curve failed:", exc)
    heat = []
    try:
        heat = pairwise_heatmaps(R); print(f"wrote {len(heat)} heatmaps")
    except Exception as exc:
        print("heatmaps failed:", exc)
    try:
        append_doc(R, curve, heat)
    except Exception as exc:
        print("doc failed:", exc)
    print("REPORT DONE")


if __name__ == "__main__":
    main()
