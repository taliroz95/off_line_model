"""feature_first4_test.py  (standalone; imports but modifies NO existing script)

Decodes load using only the FIRST 4 BLOCKS (the balanced E,H,H,E subset: Easy at
positions 1 & 4, High at 2 & 3 -> equal mean position 2.5, so a linear drift cancels)
and compares to ALL 8 blocks, across within-subject / LOSO / LOTO / cross-session,
block + trial level, leak-free. Writes section 41 to analysis_summary.docx.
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

from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score
import within_subject_blockcv as W
import generalization_23062026 as G
W.FEATURE_SET = "both"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
PNG = HERE / "_first4_compare.png"


def first_n(d, n=4):
    block = np.asarray(d["block"], int); mask = block <= n
    d2 = dict(d)
    d2["block"] = block[mask]; d2["y"] = np.asarray(d["y"], int)[mask]
    if d.get("eeg_df") is not None:
        d2["eeg_df"] = d["eeg_df"].iloc[mask].reset_index(drop=True)
    if d.get("phys_df") is not None:
        d2["phys_df"] = d["phys_df"].iloc[mask].reset_index(drop=True)
    return d2


def within_block2(d):
    """Leak-free 2-fold block split for few-block recordings (e.g. the 4-block subset:
    each fold holds out 1 Easy + 1 High block, trains on the other Easy+High block)."""
    feat = W.feature_frame(d); cols = list(feat.columns)
    X = feat.to_numpy(float); y = np.asarray(d["y"], int); block = np.asarray(d["block"], int)
    eb = np.unique(block[y == 0]); hb = np.unique(block[y == 1])
    if len(eb) < 2 or len(hb) < 2:
        return np.nan
    folds = [({eb[0], hb[0]}, {eb[1], hb[1]}), ({eb[1], hb[1]}, {eb[0], hb[0]})]
    accs = []
    for test_b, train_b in folds:
        te = np.isin(block, list(test_b)); tr = np.isin(block, list(train_b))
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        Xtrn, Xten = W._prepare(X[tr], X[te], cols, W.LOWVAR_THRESHOLD)
        if Xtrn is None:
            continue
        clf = SVC(kernel="linear", C=1.0, random_state=W.RANDOM_STATE).fit(Xtrn, y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(Xten)))
    return float(np.mean(accs)) if accs else np.nan


def within_one(d):
    res = W.within_subject_block_cv(d)
    if not res.get("error"):
        return res["linear_balanced_accuracy"]
    return within_block2(d)            # fallback for the few-block subset


def run(recs):
    idx_a = {(d["subject"], d["task"]): d for d in recs if d["session"] == "ses-a"}
    idx_bs = {(d["subject"], d["task"], d["session"]): d for d in recs}
    wv = [within_one(d) for d in recs]
    wv = [v for v in wv if np.isfinite(v)]
    out = {"within": float(np.nanmean(wv)) if wv else np.nan}
    for lv in ("trial", "block"):
        out[("loso", lv)] = G.loso(idx_a, lv)         # (lin, rbf, n)
        out[("loto", lv)] = G.loto(idx_a, lv)
        out[("xses", lv)] = G.cross_session(idx_bs, lv)
    return out


def main():
    recs = G.load_all()
    print("running all-8 ...", flush=True)
    R8 = run(recs)
    print("running first-4 ...", flush=True)
    R4 = run([first_n(d, 4) for d in recs])

    def bl(R, reg):
        return R["within"] if reg == "within" else R[(reg, "block")][0]

    regimes = [("within", "Within-subject"), ("loso", "Cross-subject\nLOSO"),
               ("loto", "Cross-task\nLOTO"), ("xses", "Cross-session")]
    print("\nregime           all-8   first-4   delta")
    for reg, nm in regimes:
        a, b = bl(R8, reg), bl(R4, reg)
        print(f"  {nm.replace(chr(10),' '):<16} {a:.3f}   {b:.3f}   {b-a:+.3f}")

    x = np.arange(len(regimes)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.8))
    a8 = [bl(R8, r) for r, _ in regimes]; a4 = [bl(R4, r) for r, _ in regimes]
    b1 = ax.bar(x - w/2, a8, w, label="all 8 blocks", color="#7F8C8D", edgecolor="black")
    b2 = ax.bar(x + w/2, a4, w, label="first 4 blocks (E,H,H,E)", color="#8E44AD", edgecolor="black")
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width()/2, bb.get_height() + 0.004, f"{bb.get_height():.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.axhline(0.5, color="gray", ls="--", lw=1.0, label="chance")
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in regimes], fontsize=9)
    ax.set_ylim(0.40, 0.70); ax.set_ylabel("balanced accuracy (block, linear)")
    ax.set_title("All 8 blocks vs first 4 blocks (balanced E,H,H,E subset)", fontsize=11)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(str(PNG), dpi=150, bbox_inches="tight"); plt.close(fig)

    append_doc(R8, R4, len(recs))


def append_doc(R8, R4, n_rec):
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("41.") for p in d.paragraphs):
        raise SystemExit("Section 41 already present.")

    def bold(t):
        p = d.add_paragraph(); r = p.add_run(t); r.bold = True

    def normal(t):
        d.add_paragraph(t, style="Normal")

    def stephead(n, title):
        p = d.add_paragraph(); r = p.add_run(f"Step {n} - {title}"); r.bold = True

    def sub(num, title, text):
        p = d.add_paragraph(); r = p.add_run(f"{num}  "); r.bold = True
        rt = p.add_run(f"{title}: "); rt.bold = True
        p.add_run(text); p.paragraph_format.left_indent = Pt(20)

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

    def f3(x):
        return "nan" if not np.isfinite(x) else f"{x:.3f}"

    def bl(R, reg):
        return R["within"] if reg == "within" else R[(reg, "block")][0]

    d.add_heading("41. Decoding on the first 4 blocks (balanced E,H,H,E) vs all 8 blocks", level=1)
    bold("Which steps lead me to the results that are shown in this section:")
    stephead(1, "Raw files")
    sub("1.1", "Source & dataset", "BIDS EEG EDFs (1200 Hz, 64 EEG incl A1/A2 + 2 ECG + 2 GSR + 1 Resp); 12 "
        "subjects (001-013, no 006) x 2 sessions x 4 tasks = 96 recordings; Easy/High fixed per block with "
        "block order E,H,H,E,E,H,H,E (the early-color task uses the first six of these).")
    stephead(2, "Preprocessing  (preprocessing_rest_ecgclean_20062026.py)")
    sub("2.1", "Signals", "standard_1020 montage, drop A1/A2; zero-phase FIR Hamming filters (EEG 0.5-40 Hz, ECG "
        "0.5-40 Hz, GSR low-pass 5 Hz, Resp low-pass 2 Hz); keep the better ECG/GSR channel of each pair by a "
        "quality score; pyprep bad-channel interpolation; average reference; FastICA artifact removal "
        "(99%-variance components); ECG R-peaks via MNE qrs_detector + NeuroKit2 Kubios; resting baseline saved.")
    stephead(3, "Windowing / segmentation")
    sub("3.1", "Epochs", "8 s window per real-trial 'stimulus' (training stimuli skipped); EEG downsampled "
        "1200 -> 300 Hz; Welch PSD with a Hamming window; baseline windowed at 8 s/4 s (3 s trimmed) and "
        "averaged (section 27).")
    stephead(4, "Feature extraction (191 EEG + 13 physio)")
    sub("4.1", "Features", "per-channel theta/alpha/beta band powers (x62), 5 EEG workload aggregates, 13 "
        "ECG/respiration/GSR features (as in sections 37-40).")
    stephead(5, "Baseline correction")
    sub("5.1", "Vs rest", "powers as 10*log10(trial/rest) dB, ratios/index and physio by subtraction; outputs "
        "features_eeg_rest + features_physio_rest_ecgclean.")
    stephead(6, "This section's processing - restrict to the first 4 blocks")
    sub("6.1", "The subset", "keep only blocks 1-4 of each recording. Their order is E,H,H,E - Easy at "
        "positions 1 & 4 (mean position 2.5) and High at positions 2 & 3 (mean position 2.5). Because the two "
        "conditions occur at the SAME average position, a linear within-session drift cancels out of the "
        "Easy-vs-High contrast, so this subset is NOT confounded by linear time the way the first 2 blocks are "
        "(there Easy=position 1, High=position 2, perfectly collinear with time).")
    sub("6.2", "What to watch", "the balance only removes the LINEAR drift; a curved/early-transient drift is "
        "not perfectly balanced, and block 1 (an Easy block) carries the strongest task-onset transient and now "
        "has half the weight of the Easy class - so a residual early-session bias is still possible. This is "
        "therefore EARLY-SESSION load decoding, a narrower claim than the full session.")
    sub("6.3", "Comparison", "the all-8-block and first-4-block decoding are run with identical code and "
        "compared directly.")
    stephead(7, "Decoding, splits & folds")
    sub("7.1", "Pipeline", "drop NaN/near-constant (train), z-score (train-fit), linear SVM C=1, balanced "
        "accuracy; whole units held out.")
    sub("7.2", "Regimes", "within-subject block-CV (with 4 blocks the inner CV has 2 folds); cross-subject LOSO "
        "(48 folds); cross-task LOTO (48 folds); cross-session (96 folds); block and trial level.")

    d.add_heading("41.1  Results", level=2)
    normal(f"{n_rec} recordings. Block-level linear-SVM balanced accuracy (chance 0.50); within-subject is the "
           "block-CV value.")
    table(["Regime (block)", "All 8 blocks", "First 4 blocks", "Change"],
          [[nm, f3(bl(R8, reg)), f3(bl(R4, reg)), f"{bl(R4, reg) - bl(R8, reg):+.3f}"]
           for reg, nm in [("within", "Within-subject"), ("loso", "Cross-subject (LOSO)"),
                           ("loto", "Cross-task (LOTO)"), ("xses", "Cross-session")]])
    normal("Trial-level (linear SVM balanced accuracy):")
    table(["Regime (trial)", "All 8 blocks", "First 4 blocks"],
          [[nm, f3(R8[(reg, "trial")][0]), f3(R4[(reg, "trial")][0])]
           for reg, nm in [("loso", "Cross-subject (LOSO)"), ("loto", "Cross-task (LOTO)"),
                           ("xses", "Cross-session")]])
    d.add_picture(str(PNG), width=Inches(6.0))
    cap("Figure 41: all 8 blocks vs the first 4 blocks (balanced E,H,H,E), block-level balanced accuracy.")

    # data-driven interpretation (no hard-coded direction)
    regs = ["within", "loso", "loto", "xses"]
    deltas = {r: bl(R4, r) - bl(R8, r) for r in regs}
    cross_d = np.mean([deltas[r] for r in ["loso", "loto", "xses"]])
    biggest = max(regs, key=lambda r: deltas[r])
    nm = {"within": "within-subject", "loso": "cross-subject", "loto": "cross-task", "xses": "cross-session"}
    parts = ", ".join(f"{nm[r]} {bl(R8,r):.3f}->{bl(R4,r):.3f} ({deltas[r]:+.3f})" for r in regs)
    if abs(cross_d) < 0.02:
        verdict = ("The first-4 numbers are close to the full-session numbers (mean cross-regime change "
                   f"{cross_d:+.3f}). This is the reassuring outcome: the balanced E,H,H,E subset did NOT "
                   "inflate accuracy, which argues against a strong residual time/position confound and says "
                   "the early session decodes load about as well (no better, no worse) than the whole session.")
    elif cross_d >= 0.02:
        verdict = (f"The first-4 numbers are noticeably HIGHER (mean cross-regime change {cross_d:+.3f}; largest "
                   f"in {nm[biggest]}). Treat this with caution: although the linear time confound is balanced "
                   "out, a higher early-session score can still reflect the residual block-1 onset transient / "
                   "non-linear drift rather than cleaner load decoding, and the two are hard to separate - so "
                   "this should be reported as an early-session effect, not as better load generalization.")
    else:
        verdict = (f"The first-4 numbers are LOWER (mean cross-regime change {cross_d:+.3f}), consistent with "
                   "simply having less data (2 Easy + 2 High blocks) and a shorter time window; there is no "
                   "sign that the early session decodes load better than the whole session.")
    d.add_heading("41.2  Interpretation", level=2)
    normal("Per regime (block level): " + parts + ".")
    normal(verdict + " Either way, using the first 4 blocks is methodologically defensible (unlike the first 2 "
           "blocks, where Easy and High are perfectly confounded with time), as long as it is framed as "
           "early-session decoding and the block-1 onset transient is kept in mind.")

    try:
        d.save(str(DOC))
        print("Appended section 41 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
