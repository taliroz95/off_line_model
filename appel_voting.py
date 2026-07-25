"""appel_voting.py  (IDEA 1, faithful — Appel et al. 2018 cross-subject scheme)

Per-subject Extra-Trees classifiers combined by a BASELINE-SIMILARITY weighted vote (their Eq. 1):
  s(x_new, x_old) = 1 / sum_i [ w_i * | f_new,i - f_old,i | ]
where f = the ABSOLUTE resting-baseline feature vector (from _baseline_*_vectors.csv) and w = the
source classifier's Extra-Trees feature importances. The n most-similar source subjects are kept and
their predict_proba votes are averaged with weights = normalized similarity. Cross-subject (LOSO),
per task, block AND 8-s trial, EEG / physio / both. Baseline vectors are z-scored across recordings
per feature so the importance-weighted L1 is scale-fair. Classification features use per-recording
z-norm (mean 0 / sd 1), as in Appel. Compared against the plain pooled Extra-Trees baseline.
Balanced accuracy. NON-DESTRUCTIVE. -> _appel_results.json
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import stage_harness as H

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
NS = [1, 3, 5, "all"]
EPS = 1e-12


def _nk(subject, session, task):
    s = str(subject).lower().replace("sub-", "").lstrip("0") or "0"
    ses = str(session).lower().replace("ses-", "")
    return (s, ses, str(task).lower())


def load_baseline(cols):
    """Return {normkey: vector-aligned-to-cols}, z-scored per feature across recordings."""
    eeg = pd.read_csv(HERE / "_baseline_eeg_vectors.csv")
    phy = pd.read_csv(HERE / "_baseline_physio_vectors.csv")
    key = ["subject", "session", "task"]
    df = eeg.merge(phy, on=key, how="outer", suffixes=("", "_p"))
    have = [c for c in cols if c in df.columns]
    M = df[have].to_numpy(float)
    M = np.where(np.isfinite(M), M, np.nan)
    mu = np.nanmean(M, 0); sd = np.nanstd(M, 0) + 1e-8
    Z = (M - mu) / sd
    Z = np.where(np.isfinite(Z), Z, 0.0)
    full = np.zeros((len(df), len(cols)))
    idx = [cols.index(c) for c in have]
    full[:, idx] = Z
    out = {}
    for r in range(len(df)):
        out[_nk(df.subject.iloc[r], df.session.iloc[r], df.task.iloc[r])] = full[r]
    return out


def make_clf():
    return ExtraTreesClassifier(n_estimators=100, class_weight="balanced",
                                random_state=0, n_jobs=-1)


def appel_loso(recs, base, cols):
    ses = {(s, t): v for (s, sess, t), v in recs.items() if sess == "ses-a"}
    res = {("appel", n): [] for n in NS}
    res[("pooled", 0)] = []
    matched = 0
    for t in H.TASKS:
        subs = sorted({s for (s, tt) in ses if tt == t}, key=H.E.subject_number)
        clf, imp, fvec = {}, {}, {}
        for s in subs:
            X, y = ses[(s, t)]
            if len(np.unique(y)) < 2:
                continue
            Xz = H.znorm(X)
            c = make_clf().fit(Xz, y)
            clf[s], imp[s] = c, c.feature_importances_
            fvec[s] = base.get(_nk(s, "ses-a", t))
        for tgt in subs:
            if tgt not in clf:
                continue
            ft = base.get(_nk(tgt, "ses-a", t))
            Xt, yt = ses[(tgt, t)]
            if len(np.unique(yt)) < 2:
                continue
            Xtz = H.znorm(Xt)
            # pooled Extra-Trees reference (all other subjects, one forest)
            src = [(H.znorm(ses[(s, t)][0]), ses[(s, t)][1]) for s in subs if s != tgt and s in clf]
            Xp = np.vstack([x for x, _ in src]); yp = np.concatenate([y for _, y in src])
            pr = make_clf().fit(Xp, yp).predict(Xtz)
            res[("pooled", 0)].append(balanced_accuracy_score(yt, pr))
            # Appel similarity-weighted vote
            if ft is None:
                continue
            sims = {s: 1.0 / (np.sum(imp[s] * np.abs(ft - fvec[s])) + EPS)
                    for s in clf if s != tgt and fvec[s] is not None}
            if not sims:
                continue
            matched += 1
            order = sorted(sims, key=sims.get, reverse=True)
            for n in NS:
                sel = order if n == "all" else order[:n]
                wsum = sum(sims[s] for s in sel) + EPS
                proba = sum((sims[s] / wsum) * clf[s].predict_proba(Xtz)[:, 1] for s in sel)
                res[("appel", n)].append(balanced_accuracy_score(yt, (proba >= 0.5).astype(int)))
    out = {f"{a}_{b}": (round(float(np.mean(v)), 3) if v else None) for (a, b), v in res.items()}
    out["_matched_targets"] = matched
    return out


def main():
    res = {}
    for windowing in ("block", "trial"):
        res[windowing] = {}
        for modality in ("eeg", "physio", "both"):
            recs, cols = H.load(windowing, modality)
            base = load_baseline(cols)
            res[windowing][modality] = appel_loso(recs, base, cols)
            r = res[windowing][modality]
            print(f"[{windowing:5} {modality:6}] pooled {r['pooled_0']}  "
                  f"appel n1 {r['appel_1']}  n3 {r['appel_3']}  n5 {r['appel_5']}  "
                  f"nall {r['appel_all']}  (matched {r['_matched_targets']})")
            (HERE / "_appel_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nsaved _appel_results.json")


if __name__ == "__main__":
    main()
