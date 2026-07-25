"""stage2_tjm.py  (IDEA 2)

Transfer Joint Matching (TJM) unsupervised domain adaptation vs the incumbents (none / per-recording
z-norm), for the same 2x3 grid {block, 8s} x {eeg, physio, both}, plus Zhou et al. 2022's cross-task
regime (source = task A of ALL subjects; target = task B of EACH subject). Cold-start: no target
labels. LinearSVC(C=1), balanced accuracy. NON-DESTRUCTIVE. -> _stage2_results.json

Regimes:
  loso          - train other 11 subjects (same task, ses-a), test held-out subject (ses-a).
  cross_session - train one session, test the other (same subject & task), both directions.
  zhou          - for each ordered task pair A!=B and each target recording of task B, train on ALL
                  task-A recordings (all subjects, both sessions), adapt to that target, test on it.
"""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import stage_harness as H
import tjm

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
METHODS = ["none", "znorm", "tjm"]
MAXSRC = 400   # cap on source instances entering the TJM kernel (trial level); block never hits it
TJM_T = 4      # TJM re-weighting iterations


def fit_score(Xtr, ytr, Xte, yte):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    sc = StandardScaler().fit(np.nan_to_num(Xtr))
    clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0)
    clf.fit(sc.transform(np.nan_to_num(Xtr)), ytr)
    return balanced_accuracy_score(yte, clf.predict(sc.transform(np.nan_to_num(Xte))))


def one(src_list, Xt, yt):
    Xs = np.vstack([M for M, _ in src_list])
    ys = np.concatenate([y for _, y in src_list])
    out = {"none": fit_score(Xs, ys, Xt, yt),
           "znorm": fit_score(np.vstack([H.znorm(M) for M, _ in src_list]), ys, H.znorm(Xt), yt)}
    try:
        sc = StandardScaler().fit(Xs)
        Zs0, Zt0 = sc.transform(Xs), sc.transform(Xt)
        Zs, Zt, si = tjm.tjm_embed(Zs0, Zt0, dim=10, lmbda=1.0, T=TJM_T, max_src=MAXSRC)
        out["tjm"] = fit_score(Zs, ys[si], Zt, yt)
    except Exception as exc:
        print("  tjm fail:", exc)
        out["tjm"] = np.nan
    return out


def agg_loso(recs):
    ses = {(s, t): v for (s, sess, t), v in recs.items() if sess == "ses-a"}
    acc = {m: [] for m in METHODS}
    for t in H.TASKS:
        subs = sorted({s for (s, tt) in ses if tt == t}, key=H.E.subject_number)
        for tgt in subs:
            Xt, yt = ses[(tgt, t)]
            o = one([ses[(s, t)] for s in subs if s != tgt], Xt, yt)
            for m in METHODS:
                if np.isfinite(o[m]):
                    acc[m].append(o[m])
    return {m: round(float(np.mean(v)), 3) if v else None for m, v in acc.items()}


def agg_cross_session(recs):
    pairs = {}
    for (s, sess, t), v in recs.items():
        pairs.setdefault((s, t), {})[sess] = v
    acc = {m: [] for m in METHODS}
    for (s, t), by in pairs.items():
        if "ses-a" in by and "ses-b" in by:
            for src, tg in (("ses-a", "ses-b"), ("ses-b", "ses-a")):
                o = one([by[src]], by[tg][0], by[tg][1])
                for m in METHODS:
                    if np.isfinite(o[m]):
                        acc[m].append(o[m])
    return {m: round(float(np.mean(v)), 3) if v else None for m, v in acc.items()}


def agg_zhou(recs):
    bytask = {t: [] for t in H.TASKS}
    for (s, sess, t), v in recs.items():
        bytask[t].append(v)
    acc = {m: [] for m in METHODS}
    for A in H.TASKS:
        srcA = [(M, y) for (M, y) in bytask[A]]
        for B in H.TASKS:
            if A == B:
                continue
            for Xt, yt in bytask[B]:
                o = one(srcA, Xt, yt)
                for m in METHODS:
                    if np.isfinite(o[m]):
                        acc[m].append(o[m])
    return {m: round(float(np.mean(v)), 3) if v else None for m, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windowing", nargs="+", default=["block", "trial"])
    ap.add_argument("--out", default="_stage2_results.json")
    args = ap.parse_args()

    res = {}
    for windowing in args.windowing:
        res[windowing] = {}
        for modality in ("eeg", "physio", "both"):
            recs, _ = H.load(windowing, modality)
            res[windowing][modality] = {
                "loso": agg_loso(recs),
                "cross_session": agg_cross_session(recs),
                "zhou": agg_zhou(recs),
            }
            r = res[windowing][modality]
            print(f"[{windowing:5} {modality:6}] "
                  f"LOSO {r['loso']}  XSESS {r['cross_session']}  ZHOU {r['zhou']}")
            (HERE / args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
