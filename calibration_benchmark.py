"""calibration_benchmark.py

The "personalized decoder" benchmark: how much does cognitive-load decoding improve when the model is
given K labeled CALIBRATION blocks from the target subject/session? Block-level, LEAK-FREE, linear SVM,
balanced accuracy. Computed OVERALL and PER TASK, for cross-session and cross-subject (LOSO).

LEAK-FREE normalization: normalization statistics come ONLY from training-available blocks.
  - source recordings: centered by their own stats (they are entirely training);
  - target: centered by ONLY the K calibration blocks (K>=1); at K=0 there is no target info, so it is
    pure pooled cross-session/LOSO (the honest cold start);
  - within-subject ceiling: each recording centered by its TRAIN blocks only.
The test blocks are NEVER used to compute any normalization statistic (inductive, not transductive).

K=0,1,2,3 calibration blocks per class, each averaged over R random draws. Reads
features_eeg_25062026 / features_physio_25062026. NON-DESTRUCTIVE.
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EEG_DIR = E.OUTPUT_ROOT / "features_eeg_25062026"
PHYS_DIR = E.OUTPUT_ROOT / "features_physio_25062026"
META = {"subject", "session", "task", "label", "block", "condition", "y"}
TASKS = ["color", "nback", "rotation", "switch"]
TDISP = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}
KS = [0, 1, 2, 3]
R_DRAWS = 12
RS = 0
rng = np.random.default_rng(RS)
EPS = 1e-8


def load(feature_set="eeg"):
    recs = {}
    for ef in sorted(EEG_DIR.glob("*_eeg.csv")):
        d = pd.read_csv(ef)
        cols = [c for c in d.columns if c not in META]
        if feature_set == "both":
            pf = PHYS_DIR / ef.name.replace("_eeg.csv", "_physio.csv")
            if pf.exists():
                pdf = pd.read_csv(pf); pcols = [c for c in pdf.columns if c not in META]
                n = min(len(d), len(pdf))
                d = pd.concat([d.iloc[:n].reset_index(drop=True),
                               pdf[pcols].iloc[:n].reset_index(drop=True)], axis=1)
                cols = cols + pcols
        subject, session, task = (str(d["subject"].iloc[0]), str(d["session"].iloc[0]),
                                  str(d["task"].iloc[0]))
        X = d[cols].to_numpy(float); y = d["y"].to_numpy(int); blk = d["block"].to_numpy(int)
        bvs, bys = [], []
        for b in sorted(np.unique(blk)):
            m = blk == b
            v = np.nanmean(X[m], axis=0)
            if np.isfinite(v).any():
                bvs.append(v); bys.append(int(round(y[m].mean())))
        if len(bvs) < 4:
            continue
        M = np.vstack(bvs).astype(float)
        M = np.where(np.isfinite(M), M, np.nanmean(np.where(np.isfinite(M), M, np.nan), axis=0))
        recs[(subject, session, task)] = (np.nan_to_num(M), np.array(bys))
    return recs


def center(M, ref_rows):
    ref = M[ref_rows]
    return (M - ref.mean(0)) / (ref.std(0) + EPS)


def fit_score(Xtr, ytr, Xte, yte):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    sc = StandardScaler().fit(Xtr)
    clf = SVC(kernel="linear", C=1.0, random_state=RS).fit(sc.transform(Xtr), ytr)
    return balanced_accuracy_score(yte, clf.predict(sc.transform(Xte)))


def calib_draws(y, K):
    easy = np.where(y == 0)[0]; hard = np.where(y == 1)[0]
    if K == 0:
        yield np.array([], int), np.arange(len(y)); return
    if len(easy) <= K or len(hard) <= K:
        return
    for _ in range(R_DRAWS):
        tr = np.concatenate([rng.choice(easy, K, replace=False), rng.choice(hard, K, replace=False)])
        yield tr, np.setdiff1d(np.arange(len(y)), tr)


def one_target(src_list, Xt, yt):
    out = {}
    Xs_raw = np.vstack([M for M, _ in src_list]); ys = np.concatenate([y for _, y in src_list])
    Xs_cen = np.vstack([center(M, np.arange(len(M))) for M, _ in src_list])
    for K in KS:
        accs = []
        for tr, te in calib_draws(yt, K):
            if K == 0:
                a = fit_score(Xs_raw, ys, Xt[te], yt[te])
            else:
                Tn = center(Xt, tr)
                a = fit_score(np.vstack([Xs_cen, Tn[tr]]), np.concatenate([ys, yt[tr]]),
                              Tn[te], yt[te])
            if np.isfinite(a):
                accs.append(a)
        out[K] = accs
    return out


def _agg(per):
    return {K: round(float(np.mean(v)), 3) if v else None for K, v in per.items()}


def cross_session(recs):
    pairs = {}
    for (s, ses, t), v in recs.items():
        pairs.setdefault((s, t), {})[ses] = v
    overall = {K: [] for K in KS}; bytask = {t: {K: [] for K in KS} for t in TASKS}
    for (s, t), by in pairs.items():
        if "ses-a" not in by or "ses-b" not in by:
            continue
        for src, tgt in (("ses-a", "ses-b"), ("ses-b", "ses-a")):
            Xt, yt = by[tgt]; o = one_target([by[src]], Xt, yt)
            for K in KS:
                if o[K]:
                    overall[K].append(np.mean(o[K])); bytask[t][K].append(np.mean(o[K]))
    return _agg(overall), {t: _agg(bytask[t]) for t in TASKS}


def loso(recs):
    ses = {(s, t): v for (s, sess, t), v in recs.items() if sess == "ses-a"}
    overall = {K: [] for K in KS}; bytask = {t: {K: [] for K in KS} for t in TASKS}
    for t in TASKS:
        subs = sorted({s for (s, tt) in ses if tt == t}, key=E.subject_number)
        for target in subs:
            Xt, yt = ses[(target, t)]; src = [ses[(s, t)] for s in subs if s != target]
            o = one_target(src, Xt, yt)
            for K in KS:
                if o[K]:
                    overall[K].append(np.mean(o[K])); bytask[t][K].append(np.mean(o[K]))
    return _agg(overall), {t: _agg(bytask[t]) for t in TASKS}


def within_ceiling(recs):
    overall = []; bytask = {t: [] for t in TASKS}
    for (s, sess, t), (X, y) in recs.items():
        easy = np.where(y == 0)[0]; hard = np.where(y == 1)[0]
        n = min(len(easy), len(hard))
        if n < 2:
            continue
        fa = []
        for i in range(n):
            te = np.array([easy[i], hard[i]]); tr = np.setdiff1d(np.arange(len(y)), te)
            Xn = center(X, tr)
            a = fit_score(Xn[tr], y[tr], Xn[te], y[te])
            if np.isfinite(a):
                fa.append(a)
        if fa:
            overall.append(np.mean(fa)); bytask[t].append(np.mean(fa))
    return (round(float(np.mean(overall)), 3) if overall else None,
            {t: (round(float(np.mean(bytask[t])), 3) if bytask[t] else None) for t in TASKS})


def compute(feature_set):
    recs = load(feature_set)
    cs_all, cs_t = cross_session(recs)
    lo_all, lo_t = loso(recs)
    wc_all, wc_t = within_ceiling(recs)
    return {"overall": {"cross_session": cs_all, "loso": lo_all, "within_ceiling": wc_all},
            "by_task": {t: {"cross_session": cs_t[t], "loso": lo_t[t], "within_ceiling": wc_t[t]}
                        for t in TASKS}}


def plot_overall(r, path):
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for name, series, c in (("cross-subject (LOSO)", r["overall"]["loso"], "#C0504D"),
                            ("cross-session", r["overall"]["cross_session"], "#4472C4")):
        xs = [k for k in KS if series[k] is not None]; ys = [series[k] for k in xs]
        ax.plot(xs, ys, "-o", color=c, lw=2.4, ms=8, label=name)
    wc = r["overall"]["within_ceiling"]
    if wc:
        ax.axhline(wc, color="0.3", ls="--", lw=1.6, label=f"within-subject ceiling ({wc:.2f})")
    ax.axhline(0.5, color="0.6", ls=":", lw=1.2, label="chance (0.50)")
    ax.set_xlabel("Calibration blocks from the target subject/session, K (per class)", fontsize=12)
    ax.set_ylabel("Block-level balanced accuracy", fontsize=12)
    ax.set_title("Personalized cognitive-load decoding: accuracy vs calibration (EEG)", fontsize=12.5)
    ax.set_xticks(KS); ax.set_ylim(0.48, 0.75); ax.grid(alpha=0.25)
    ax.tick_params(labelsize=11); ax.legend(fontsize=10, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_by_task(r, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharex=True, sharey=True)
    for ax, t in zip(axes.ravel(), TASKS):
        bt = r["by_task"][t]
        for name, series, c in (("cross-subject (LOSO)", bt["loso"], "#C0504D"),
                                ("cross-session", bt["cross_session"], "#4472C4")):
            xs = [k for k in KS if series[k] is not None]; ys = [series[k] for k in xs]
            ax.plot(xs, ys, "-o", color=c, lw=2.2, ms=7, label=name)
        wc = bt["within_ceiling"]
        if wc:
            ax.axhline(wc, color="0.3", ls="--", lw=1.4, label=f"within ceiling ({wc:.2f})")
        ax.axhline(0.5, color="0.6", ls=":", lw=1.0)
        ax.set_title(TDISP[t], fontsize=12, fontweight="bold")
        ax.set_xticks(KS); ax.set_ylim(0.42, 0.92); ax.grid(alpha=0.25); ax.tick_params(labelsize=10)
        ax.legend(fontsize=8, loc="lower right")
    for ax in axes[1]:
        ax.set_xlabel("K calibration blocks (per class)", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel("Block-level balanced accuracy", fontsize=11)
    fig.suptitle("Calibration curves per task (EEG): n-back calibrates fastest", fontsize=13.5)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    results = {fs: compute(fs) for fs in ("eeg", "both")}
    (HERE / "_calibration_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_overall(results["eeg"], HERE / "_calibration_curve.png")
    plot_by_task(results["eeg"], HERE / "_calibration_by_task.png")
    for fs in ("eeg", "both"):
        o = results[fs]["overall"]
        print(f"\n[{fs}] ceiling={o['within_ceiling']}  cross-session={o['cross_session']}  "
              f"loso={o['loso']}")
    print("\nEEG per-task cross-session:")
    for t in TASKS:
        print(f"  {t:9} {results['eeg']['by_task'][t]['cross_session']}  "
              f"(ceiling {results['eeg']['by_task'][t]['within_ceiling']})")
    print("EEG per-task LOSO:")
    for t in TASKS:
        print(f"  {t:9} {results['eeg']['by_task'][t]['loso']}")
    print("\nsaved _calibration_results.json, _calibration_curve.png, _calibration_by_task.png")


if __name__ == "__main__":
    main()
