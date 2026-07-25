"""da_ladder.py

Unsupervised domain-adaptation ladder for the COLD-START (no target labels) cross-subject (LOSO) and
cross-session regimes, block-level EEG. Compares:
  none  - pooled source, StandardScaler on source, applied to target (the cold-start baseline);
  znorm - per-recording z-norm (source own stats; target own stats) = moment matching;
  CORAL - align source covariance to target (2nd-order moment matching);
  OT    - Sinkhorn optimal-transport: transport the source samples onto the target distribution
          (Courty et al. 2017), then train on the transported source.
All are UNSUPERVISED (they use the target's UNLABELED features to align; no target labels) => not
label leakage; transductive. CORAL/OT run in a PCA space (fit on source) for stability, because the
block-level target has only ~8 blocks. Linear SVM, balanced accuracy. NON-DESTRUCTIVE.
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import fractional_matrix_power as fmp
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import calibration_benchmark as CB
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
TASKS = CB.TASKS
EPS = 1e-8


def zn(M):
    return (M - M.mean(0)) / (M.std(0) + EPS)


def score(Xtr, ytr, Xte, yte, scale=True):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    if scale:
        sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0).fit(np.nan_to_num(Xtr), ytr)
    return balanced_accuracy_score(yte, clf.predict(np.nan_to_num(Xte)))


def coral(Xs, Xt, eps=1.0):
    d = Xs.shape[1]
    Cs = np.cov(Xs.T) + eps * np.eye(d); Ct = np.cov(Xt.T) + eps * np.eye(d)
    return np.real(Xs @ (np.real(fmp(Cs, -0.5)) @ np.real(fmp(Ct, 0.5))))


def ot_transport(Xs, Xt, reg=1.0, nit=300):
    M = cdist(Xs, Xt, "sqeuclidean"); M = M / (M.max() + 1e-12)
    a = np.ones(len(Xs)) / len(Xs); b = np.ones(len(Xt)) / len(Xt)
    K = np.exp(-M / reg); u = np.ones(len(Xs))
    for _ in range(nit):
        v = b / (K.T @ u + 1e-16); u = a / (K @ v + 1e-16)
    G = u[:, None] * K * v[None, :]
    return (G / (G.sum(1, keepdims=True) + 1e-16)) @ Xt


def da_one(src_list, Xt, yt):
    Xs = np.vstack([M for M, _ in src_list]); ys = np.concatenate([y for _, y in src_list])
    out = {"none": score(Xs, ys, Xt, yt),
           "znorm": score(np.vstack([zn(M) for M, _ in src_list]), ys, zn(Xt), yt)}
    sc = StandardScaler().fit(Xs); Zs, Zt = sc.transform(Xs), sc.transform(Xt)
    k = int(min(8, Zs.shape[0] - 1, Zs.shape[1]))
    if k >= 2:
        pca = PCA(n_components=k).fit(Zs); Ps, Pt = pca.transform(Zs), pca.transform(Zt)
        out["coral"] = score(coral(Ps, Pt), ys, Pt, yt, scale=False)
        out["ot"] = score(ot_transport(Ps, Pt), ys, Pt, yt, scale=False)
    else:
        out["coral"] = out["ot"] = np.nan
    return out


def agg(recs, regime):
    methods = ["none", "znorm", "coral", "ot"]
    acc = {m: [] for m in methods}
    if regime == "loso":
        ses = {(s, t): v for (s, sess, t), v in recs.items() if sess == "ses-a"}
        for t in TASKS:
            subs = sorted({s for (s, tt) in ses if tt == t}, key=E.subject_number)
            for tgt in subs:
                Xt, yt = ses[(tgt, t)]
                o = da_one([ses[(s, t)] for s in subs if s != tgt], Xt, yt)
                for m in methods:
                    if np.isfinite(o[m]): acc[m].append(o[m])
    else:  # cross_session
        pairs = {}
        for (s, sess, t), v in recs.items():
            pairs.setdefault((s, t), {})[sess] = v
        for (s, t), by in pairs.items():
            if "ses-a" in by and "ses-b" in by:
                for src, tg in (("ses-a", "ses-b"), ("ses-b", "ses-a")):
                    o = da_one([by[src]], by[tg][0], by[tg][1])
                    for m in methods:
                        if np.isfinite(o[m]): acc[m].append(o[m])
    return {m: round(float(np.mean(v)), 3) if v else None for m, v in acc.items()}


def main():
    recs = CB.load("eeg")
    res = {"loso": agg(recs, "loso"), "cross_session": agg(recs, "cross_session")}
    (HERE / "_da_ladder_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Cold-start (no target labels), block-level EEG, balanced accuracy:")
    print(f"{'regime':<15}{'none':>8}{'znorm':>8}{'CORAL':>8}{'OT':>8}")
    for reg in ("loso", "cross_session"):
        r = res[reg]
        print(f"{reg:<15}{r['none']:>8}{r['znorm']:>8}{r['coral']:>8}{r['ot']:>8}")
    print("\nsaved _da_ladder_results.json")


if __name__ == "__main__":
    main()
