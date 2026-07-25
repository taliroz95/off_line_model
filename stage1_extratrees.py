"""stage1_extratrees.py  (IDEA 1)

Forest of 100 EXTREMELY randomized trees with (balanced) weighted voting (Appel et al. 2018), scored
head-to-head against the study's incumbent linear SVM, on the same 2x3 grid {block, 8s} x
{eeg, physio, both} across four regimes (within-subject block-CV, LOSO, LOTO, cross-session).
Normalization is held FIXED (per-recording z-norm) so the only thing that changes is the classifier.
Balanced accuracy. NON-DESTRUCTIVE. -> _stage1_results.json
"""
import sys
import json
from pathlib import Path
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import stage_harness as H

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
MODELS = ["svm", "extratrees"]


def make(model):
    if model == "svm":
        return LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0)
    return ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=0, n_jobs=-1)


def fit_score(Xtr, ytr, Xte, yte, model):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    sc = StandardScaler().fit(np.nan_to_num(Xtr))
    clf = make(model).fit(sc.transform(np.nan_to_num(Xtr)), ytr)
    return balanced_accuracy_score(yte, clf.predict(sc.transform(np.nan_to_num(Xte))))


def within(recs, model):
    accs = []
    for (X, y, blk) in recs.values():
        ne, nh = int((y == 0).sum()), int((y == 1).sum())
        k = min(4, ne, nh)
        if k < 2:
            continue
        cv = StratifiedGroupKFold(n_splits=k)
        fa = []
        for tr, te in cv.split(X, y, groups=blk):
            Xn = H.znorm(X)  # per-recording z-norm (same both models); leak-free wrt label
            a = fit_score(Xn[tr], y[tr], Xn[te], y[te], model)
            if np.isfinite(a):
                fa.append(a)
        if fa:
            accs.append(np.mean(fa))
    return round(float(np.mean(accs)), 3) if accs else None


def _pooled(src_list, Xt, yt, model):
    Xs = np.vstack([H.znorm(M) for M, _ in src_list])
    ys = np.concatenate([y for _, y in src_list])
    return fit_score(Xs, ys, H.znorm(Xt), yt, model)


def loso(recs, model):
    ses = {(s, t): v for (s, sess, t), v in recs.items() if sess == "ses-a"}
    accs = []
    for t in H.TASKS:
        subs = sorted({s for (s, tt) in ses if tt == t}, key=H.E.subject_number)
        for tgt in subs:
            Xt, yt = ses[(tgt, t)][0], ses[(tgt, t)][1]
            a = _pooled([(ses[(s, t)][0], ses[(s, t)][1]) for s in subs if s != tgt], Xt, yt, model)
            if np.isfinite(a):
                accs.append(a)
    return round(float(np.mean(accs)), 3) if accs else None


def loto(recs, model):
    ses = {(s, t): v for (s, sess, t), v in recs.items() if sess == "ses-a"}
    accs = []
    for t in H.TASKS:
        tgts = [(s, tt) for (s, tt) in ses if tt == t]
        src = [(ses[(s, tt)][0], ses[(s, tt)][1]) for (s, tt) in ses if tt != t]
        for (s, tt) in tgts:
            a = _pooled(src, ses[(s, tt)][0], ses[(s, tt)][1], model)
            if np.isfinite(a):
                accs.append(a)
    return round(float(np.mean(accs)), 3) if accs else None


def cross_session(recs, model):
    pairs = {}
    for (s, sess, t), v in recs.items():
        pairs.setdefault((s, t), {})[sess] = v
    accs = []
    for (s, t), by in pairs.items():
        if "ses-a" in by and "ses-b" in by:
            for a_, b_ in (("ses-a", "ses-b"), ("ses-b", "ses-a")):
                acc = _pooled([(by[a_][0], by[a_][1])], by[b_][0], by[b_][1], model)
                if np.isfinite(acc):
                    accs.append(acc)
    return round(float(np.mean(accs)), 3) if accs else None


def main():
    res = {}
    for windowing in ("block", "trial"):
        res[windowing] = {}
        for modality in ("eeg", "physio", "both"):
            recs, _ = H.load(windowing, modality, return_blocks=True)
            res[windowing][modality] = {}
            for model in MODELS:
                res[windowing][modality][model] = {
                    "within": within(recs, model),
                    "loso": loso(recs, model),
                    "loto": loto(recs, model),
                    "cross_session": cross_session(recs, model),
                }
            r = res[windowing][modality]
            print(f"[{windowing:5} {modality:6}] SVM {r['svm']}  |  ExtraTrees {r['extratrees']}")
            (HERE / f"_stage1{H.suffix()}_results.json").write_text(json.dumps(res, indent=2),
                                                                    encoding="utf-8")
    print(f"\nsaved _stage1{H.suffix()}_results.json")


if __name__ == "__main__":
    main()
