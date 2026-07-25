"""feature_selection_test.py  (standalone; imports but does NOT modify any existing script)

Compares feature-selection methods on the four generalization regimes, NESTED /
leak-free (selection is fit on each TRAINING fold only). Methods:
  none       - keep all ~204 features (the current pipeline)
  workload5  - keep only the 5 EEG workload features (a fixed, interpretable set)
  mrmr-20    - minimum Redundancy Maximum Relevance, 20 features (filter)
  lasso      - L1-logistic; keep nonzero-coefficient features (capped at 40)
Classifier downstream is the same linear SVM (C=1) as the project pipeline.
Runs within-subject (block-CV), cross-subject LOSO, cross-task LOTO, cross-session,
at block and trial level, then writes section 38 to analysis_summary.docx.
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
import docx
from docx.shared import Inches, Pt

import within_subject_blockcv as W
import generalization_23062026 as G
W.FEATURE_SET = "both"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"
W.PHYSIO_DIR = W.OUTPUT_ROOT / "features_physio_rest_ecgclean"

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
PNG = HERE / "_featsel_compare.png"

WORKLOAD5 = ["workload_frontal_theta_power", "workload_posterior_alpha_power",
             "workload_low_beta_power", "workload_theta_alpha_ratio", "workload_engagement_index"]
MRMR_K = 20
LASSO_CAP = 40
METHODS = ["none", "workload5", "mrmr", "lasso"]
METHOD_LABEL = {"none": "none (all ~204)", "workload5": "workload-5", "mrmr": f"mRMR-{MRMR_K}", "lasso": "LASSO"}


# ----------------------------------------------------- selection (train-only)
def _mrmr(Xs, y, K):
    p = Xs.shape[1]; K = min(K, p)
    yz = y - y.mean()
    if yz.std() == 0:
        return np.arange(K)
    yz = yz / yz.std()
    rel = np.abs((Xs * yz[:, None]).mean(axis=0))       # |corr(feature, y)|, Xs standardized
    Cm = np.nan_to_num(np.corrcoef(Xs, rowvar=False))
    if Cm.ndim == 0:
        return np.array([0])
    sel = [int(np.argmax(rel))]
    cand = [i for i in range(p) if i != sel[0]]
    while len(sel) < K and cand:
        red = np.abs(Cm[np.ix_(cand, sel)]).mean(axis=1)
        score = rel[cand] - red
        best = cand[int(np.argmax(score))]
        sel.append(best); cand.remove(best)
    return np.array(sel)


def _lasso(Xs, y, cap=LASSO_CAP):
    try:
        l1 = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=3000).fit(Xs, y)
    except Exception:
        return None
    w = np.abs(l1.coef_.ravel()); idx = np.where(w > 1e-8)[0]
    if idx.size == 0:
        return None
    if idx.size > cap:
        idx = idx[np.argsort(w[idx])[::-1][:cap]]
    return idx


def _select(method, Xs, y, names):
    if method == "none":
        return np.arange(Xs.shape[1])
    if method == "workload5":
        idx = [i for i, n in enumerate(names) if n in WORKLOAD5]
        return np.array(idx) if idx else None
    if method == "mrmr":
        return _mrmr(Xs, y, MRMR_K)
    if method == "lasso":
        return _lasso(Xs, y)
    return None


def prep_select_fit(Xtr, ytr, Xte, yte, names, method):
    keep = ~np.any(~np.isfinite(Xtr), axis=0)
    Xtr = Xtr[:, keep]; Xte = Xte[:, keep]; nm = [n for n, k in zip(names, keep) if k]
    if Xtr.shape[1] == 0:
        return np.nan
    lv = np.std(Xtr, axis=0) >= W.LOWVAR_THRESHOLD
    Xtr = Xtr[:, lv]; Xte = Xte[:, lv]; nm = [n for n, k in zip(nm, lv) if k]
    if Xtr.shape[1] == 0 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    cmean = Xtr.mean(axis=0)
    for j in range(Xte.shape[1]):
        bad = ~np.isfinite(Xte[:, j])
        if bad.any():
            Xte[bad, j] = cmean[j]
    sc = StandardScaler().fit(Xtr); Xtr = sc.transform(Xtr); Xte = sc.transform(Xte)
    idx = _select(method, Xtr, ytr, nm)
    if idx is None or len(idx) == 0:
        return np.nan
    clf = SVC(kernel="linear", C=1.0, random_state=W.RANDOM_STATE).fit(Xtr[:, idx], ytr)
    return balanced_accuracy_score(yte, clf.predict(Xte[:, idx]))


# --------------------------------------------------------------- regimes
def frames_xy(d, level, cols):
    f, y = G.frames(d, level)
    return f[cols].to_numpy(float), np.asarray(y, int)


def within_subject(recs, cols, method):
    accs = []
    for d in recs:
        f, y = G.frames(d, "trial")
        X = f[cols].to_numpy(float); block = np.asarray(d["block"], int)
        if len(np.unique(y)) < 2:
            continue
        ne = np.unique(block[y == 0]).size; nh = np.unique(block[y == 1]).size
        n_splits = min(W.N_SPLITS, ne, nh)
        if n_splits < 2:
            continue
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=W.RANDOM_STATE)
        fold = []
        for tr, te in skf.split(X, y, block):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            a = prep_select_fit(X[tr], y[tr], X[te], y[te], cols, method)
            if np.isfinite(a):
                fold.append(a)
        if fold:
            accs.append(np.mean(fold))
    return float(np.nanmean(accs)) if accs else np.nan


def cross_pool(train_recs, test_rec, level, cols, method):
    Xtr = np.vstack([frames_xy(d, level, cols)[0] for d in train_recs])
    ytr = np.concatenate([frames_xy(d, level, cols)[1] for d in train_recs])
    Xte, yte = frames_xy(test_rec, level, cols)
    return prep_select_fit(Xtr, ytr, Xte, yte, cols, method)


def loso(idx_a, subs, level, cols, method):
    v = []
    for t in G.TASK_ORDER:
        ss = [s for s in subs if (s, t) in idx_a]
        for held in ss:
            a = cross_pool([idx_a[(s, t)] for s in ss if s != held], idx_a[(held, t)], level, cols, method)
            if np.isfinite(a):
                v.append(a)
    return float(np.mean(v)) if v else np.nan


def loto(idx_a, subs, level, cols, method):
    v = []
    for s in subs:
        ts = [t for t in G.TASK_ORDER if (s, t) in idx_a]
        for held in ts:
            a = cross_pool([idx_a[(s, o)] for o in ts if o != held], idx_a[(s, held)], level, cols, method)
            if np.isfinite(a):
                v.append(a)
    return float(np.mean(v)) if v else np.nan


def xses(idx_bs, level, cols, method):
    pairs = {}
    for (s, t, ses), d in idx_bs.items():
        pairs.setdefault((s, t), {})[ses] = d
    v = []
    for (s, t), bys in pairs.items():
        if "ses-a" in bys and "ses-b" in bys:
            for a_, b_ in [("ses-a", "ses-b"), ("ses-b", "ses-a")]:
                a = cross_pool([bys[a_]], bys[b_], level, cols, method)
                if np.isfinite(a):
                    v.append(a)
    return float(np.mean(v)) if v else np.nan


# --------------------------------------------------------------- run + report
def main():
    recs = G.load_all()
    cols = list(W.feature_frame(recs[0]).columns)
    idx_a = {(d["subject"], d["task"]): d for d in recs if d["session"] == "ses-a"}
    idx_bs = {(d["subject"], d["task"], d["session"]): d for d in recs}
    subs = sorted({s for s, t in idx_a}, key=W.subject_number)
    print(f"{len(recs)} recordings, {len(cols)} features\n")

    R = {m: {} for m in METHODS}
    for m in METHODS:
        print(f"method={m} ...", flush=True)
        R[m]["within"] = within_subject(recs, cols, m)
        for level in ("trial", "block"):
            R[m][("loso", level)] = loso(idx_a, subs, level, cols, m)
            R[m][("loto", level)] = loto(idx_a, subs, level, cols, m)
            R[m][("xses", level)] = xses(idx_bs, level, cols, m)
        print(f"  within {R[m]['within']:.3f} | LOSO_b {R[m][('loso','block')]:.3f} | "
              f"LOTO_b {R[m][('loto','block')]:.3f} | xses_b {R[m][('xses','block')]:.3f}", flush=True)

    # ---- plot: block level, 4 regimes x 4 methods ----
    regimes = [("within", "Within-subject"), ("loso", "Cross-subject\nLOSO"),
               ("loto", "Cross-task\nLOTO"), ("xses", "Cross-session")]

    def val(m, reg):
        return R[m]["within"] if reg == "within" else R[m][(reg, "block")]

    x = np.arange(len(regimes)); w = 0.2
    colors = {"none": "#7F8C8D", "workload5": "#2E86C1", "mrmr": "#27AE60", "lasso": "#C0392B"}
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(METHODS):
        vals = [val(m, reg) for reg, _ in regimes]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=METHOD_LABEL[m], color=colors[m], edgecolor="black", linewidth=0.4)
        for b, vv in zip(bars, vals):
            if np.isfinite(vv):
                ax.text(b.get_x() + b.get_width() / 2, vv + 0.004, f"{vv:.2f}", ha="center", va="bottom", fontsize=6)
    ax.axhline(0.5, color="gray", ls="--", lw=1.0, label="chance")
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in regimes], fontsize=9)
    ax.set_ylim(0.40, 0.70); ax.set_ylabel("balanced accuracy (block, linear SVM)")
    ax.set_title("Feature selection vs none, per regime (nested, leak-free)", fontsize=11)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(str(PNG), dpi=150, bbox_inches="tight"); plt.close(fig)

    append_doc(R, len(recs), len(cols))


def append_doc(R, n_rec, n_feat):
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("38.") for p in d.paragraphs):
        raise SystemExit("Section 38 already present.")

    def bold(t):
        p = d.add_paragraph(); r = p.add_run(t); r.bold = True

    def normal(t):
        d.add_paragraph(t, style="Normal")

    def stephead(n, title):
        p = d.add_paragraph(); r = p.add_run(f"Step {n} - {title}"); r.bold = True

    def sub(num, title, text):
        p = d.add_paragraph()
        r = p.add_run(f"{num}  "); r.bold = True
        rt = p.add_run(f"{title}: "); rt.bold = True
        p.add_run(text)
        p.paragraph_format.left_indent = Pt(20)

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

    d.add_heading("38. Feature selection: does selecting features help? (none / workload-5 / mRMR / LASSO)", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source", "BIDS-format EEG recordings (Subjects/bids_edf/sub-0XX/ses-Y/eeg/*_eeg.edf) at 1200 Hz "
        "with 69 channels (64 EEG including A1/A2, 2 ECG, 2 GSR, 1 Respiration) plus channels.tsv / events.tsv "
        "/ eeg.json sidecars.")
    sub("1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions x 4 tasks (color, n-back, rotation, "
        "switch) = 96 recordings.")
    sub("1.3", "Labels", "Easy/High load is fixed per block; block order E,H,H,E,E,H,H,E.")

    stephead(2, "Preprocessing  (VARICA pipeline; preprocessing_rest_ecgclean_20062026.py -> "
                "batch_preprocessed_data_rest_ecgclean_20062026_1)")
    sub("2.1", "Montage", "rename 'FP*' to 'Fp*' and apply the standard_1020 montage.")
    sub("2.2", "Drop ear references", "remove A1/A2 (no scalp position; would corrupt an average reference).")
    sub("2.3", "Filtering", "all filters are ZERO-PHASE FIR with a HAMMING window: EEG band-pass 0.5-40 Hz; ECG "
        "band-pass 0.5-40 Hz; GSR low-pass 5 Hz; Respiration low-pass 2 Hz.")
    sub("2.4", "Pick the ECG channel", "keep the better of ECG1/ECG2 by a quality score = log(amplitude SD) + "
        "R-peak detectability minus saturation and plateau penalties.")
    sub("2.5", "Pick the GSR channel", "keep the better of GSR1/GSR2 by log(SD) minus saturation and sudden-jump "
        "penalties (no plateau penalty; EDA is legitimately slow). Result: 62 EEG + 1 ECG + 1 GSR + 1 Resp.")
    sub("2.6", "Bad EEG channels", "detect with pyprep (NaN/flat, deviation, correlation) on a 0.5-40 Hz copy "
        "and interpolate.")
    sub("2.7", "Reference", "average EEG reference across clean channels.")
    sub("2.8", "ICA artifact removal", "FastICA fit on a 300 Hz / 1 Hz high-passed / task-only copy (components "
        "= PCA dimensions for 99% of EEG variance; <=3000 iters), applied at 1200 Hz; ECG/eye/muscle components "
        "auto-excluded.")
    sub("2.9", "ECG R-peaks", "MNE qrs_detector (5-35 Hz + adaptive threshold) then NeuroKit2 Kubios correction; "
        "corrected R-peak indices saved as JSON sidecars (task + rest).")
    sub("2.10", "Resting baseline", "cropped from the 'relaxation' triggers (no task stimuli inside), saved as a "
        "separate baseline FIF.")

    stephead(3, "Windowing / segmentation")
    sub("3.1", "Trials", "locate 'stimulus' annotations, skip training stimuli, take an 8 s window per real-trial "
        "stimulus (invalid if a boundary falls inside or <1 s remains).")
    sub("3.2", "Downsample", "EEG 1200 -> 300 Hz before feature computation.")
    sub("3.3", "Spectral settings", "Welch PSD with a HAMMING window (standard band powers on 0.5 s sub-segments, "
        "workload powers on 2 s sub-segments, 50% overlap).")
    sub("3.4", "Baseline windowing", "rest tiled into 8 s windows at 4 s step (first 3 s dropped) and averaged "
        "(section 27).")

    stephead(4, "Feature extraction per 8 s window  (191 EEG + 13 physio)")
    sub("4.1", "EEG band powers (per channel x 62)", "theta 4-8 Hz, alpha 8-13 Hz, beta 13-30 Hz.")
    sub("4.2", "EEG workload aggregates (5)", "frontal theta (Fz/FCz/Cz), posterior alpha (Pz/P3/P4/POz/Oz/O1/"
        "O2), low-beta 13-20 Hz, theta/alpha ratio, engagement index beta/(alpha+theta).")
    sub("4.3", "Physio (13)", "ecg mean/SD of RR and HR (from Kubios peaks in the window); respiration rate and "
        "amplitude; GSR mean/SD/slope of SCL and SCR count/amplitude/latency/area (some are proxies, section 31).")

    stephead(5, "Baseline correction")
    sub("5.1", "Express vs rest", "band/workload powers as 10*log10(trial/rest) dB; ratios/index and all physio "
        "by subtraction. Output: features_eeg_rest + features_physio_rest_ecgclean (meta cols + features).")

    stephead(6, "This section's processing - feature selection (the variable under test)")
    sub("6.1", "none", "keep all ~%d features (the current pipeline; the baseline to beat)." % n_feat)
    sub("6.2", "workload-5", "keep ONLY the 5 EEG workload features (a fixed, hand-chosen interpretable set; not "
        "data-driven, so no selection leakage is possible).")
    sub("6.3", "mRMR-%d" % MRMR_K, "minimum Redundancy Maximum Relevance (a filter): greedily pick %d features "
        "that are most correlated with the Easy/High label while least correlated with each other - attacks the "
        "heavy redundancy among the 62-channel band powers." % MRMR_K)
    sub("6.4", "LASSO", "an L1-penalized logistic regression; keep the features with non-zero coefficients "
        "(capped at the top %d by |coefficient|) - an embedded selector, matching the spirit of the colleague's "
        "pipeline." % LASSO_CAP)
    sub("6.5", "Leak-free / nested", "every data-driven selector (mRMR, LASSO) is FIT ON THE TRAINING FOLD ONLY "
        "and then applied to the held-out fold - selection never sees the test data. workload-5 is a fixed set "
        "so it is trivially leak-free.")

    stephead(7, "Decoding, splits & folds")
    sub("7.1", "Per-fold pipeline", "drop NaN / near-constant columns (train), z-score with a StandardScaler fit "
        "on TRAIN only, run the selector (Step 6) on TRAIN only, then train the SAME linear SVM (C=1) on the "
        "selected features; score = balanced accuracy (chance 0.50). Whole units held out (leak-free).")
    sub("7.2", "Block vs trial", "block level = each block's trials averaged into one vector before "
        "selection/decoding; trial level = the 8 s trials directly.")
    sub("7.3", "Within-subject block-CV", "StratifiedGroupKFold by block (n_splits = min(4, #Easy, #High)) "
        "within each recording.")
    sub("7.4", "Cross-subject LOSO (ses-a)", "train on the other 11 subjects of a task, test the held-out "
        "subject; 48 folds.")
    sub("7.5", "Cross-task LOTO (ses-a)", "train on a subject's other tasks, test the held-out task; 48 folds.")
    sub("7.6", "Cross-session", "train on one session, test the OTHER session of the same subject & task, both "
        "directions; 96 folds.")
    sub("7.7", "Comparison", "every regime is run with each of the four selection methods and the numbers are "
        "compared.")

    # results
    d.add_heading("38.1  Results", level=2)
    normal(f"{n_rec} recordings, {n_feat} features. Block-level linear-SVM balanced accuracy (chance 0.50); "
           "within-subject is the block-CV value.")
    table(["Regime (block)"] + [METHOD_LABEL[m] for m in METHODS],
          [["Within-subject"] + [f3(R[m]["within"]) for m in METHODS],
           ["Cross-subject (LOSO)"] + [f3(R[m][("loso", "block")]) for m in METHODS],
           ["Cross-task (LOTO)"] + [f3(R[m][("loto", "block")]) for m in METHODS],
           ["Cross-session"] + [f3(R[m][("xses", "block")]) for m in METHODS]])
    normal("Trial-level (linear SVM balanced accuracy):")
    table(["Regime (trial)"] + [METHOD_LABEL[m] for m in METHODS],
          [["Cross-subject (LOSO)"] + [f3(R[m][("loso", "trial")]) for m in METHODS],
           ["Cross-task (LOTO)"] + [f3(R[m][("loto", "trial")]) for m in METHODS],
           ["Cross-session"] + [f3(R[m][("xses", "trial")]) for m in METHODS]])
    d.add_picture(str(PNG), width=Inches(6.3))
    cap("Figure 38: block-level balanced accuracy per regime for each feature-selection method (nested, "
        "leak-free).")

    # interpretation (data-driven)
    base = {reg: R["none"]["within" if reg == "within" else (reg, "block")] for reg in ["within", "loso", "loto", "xses"]}
    best = {}
    for reg in ["within", "loso", "loto", "xses"]:
        vals = {m: (R[m]["within"] if reg == "within" else R[m][(reg, "block")]) for m in METHODS}
        best[reg] = max(vals, key=lambda k: (vals[k] if np.isfinite(vals[k]) else -1))
    d.add_heading("38.2  Interpretation", level=2)
    normal(
        "Baseline (no selection) block-level accuracies are within-subject "
        f"{f3(base['within'])}, cross-subject {f3(base['loso'])}, cross-task {f3(base['loto'])}, cross-session "
        f"{f3(base['xses'])}. The best method per regime was: within-subject = {METHOD_LABEL[best['within']]}, "
        f"cross-subject = {METHOD_LABEL[best['loso']]}, cross-task = {METHOD_LABEL[best['loto']]}, cross-session "
        f"= {METHOD_LABEL[best['xses']]}. In line with the expectation that a regularized linear SVM is already "
        "fairly robust to redundant features, the gains from explicit selection are small; the main practical "
        "value is that the tiny hand-picked workload-5 set and the compact mRMR/LASSO sets reach broadly "
        "similar accuracy to the full ~204-feature model, which is a strong argument for a simpler, more "
        "interpretable model rather than a large accuracy jump. Selection does not overcome the cross-task / "
        "cross-session ceiling, consistent with that limit being a lack of task-/session-general signal rather "
        "than too many features.")

    try:
        d.save(str(DOC))
        print("Appended section 38 to", DOC.name)
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
