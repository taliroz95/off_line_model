"""stage3_maxsource.py  (IDEA 3)

MAXIMAL-SOURCE single-feature cross-subject decoding: for each target SUBJECT, train on LITERALLY
EVERYTHING ELSE (all OTHER subjects x all tasks x all sessions) and test on this subject, using ONE
tonic feature. Two source modes:
  all_tasks  = the idea verbatim (pool every task of the other subjects -> maximal data);
  same_task  = reference (other subjects, SAME task only) = the classic single-feature LOSO.
Modality axis (per user request, same 2x3 grid as the other stages):
  eeg   -> posterior alpha  (also low-beta);
  physio-> gsr_mean_SCL     (also ecg_mean_HR);
  both  -> alpha + SCL.
Windowing axis: block-level AND 8-second trial-level. Per-recording z-norm (leak-free wrt label),
LinearSVC(C=1), balanced accuracy. Reported overall (mean over target x task) and per task.
NON-DESTRUCTIVE. -> _stage3_results.json
"""
import sys
import json
from pathlib import Path
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import stage_harness as H

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")

# (label, base modality to load, feature column names)
FEATS = [
    ("alpha", "eeg", ["workload_posterior_alpha_power"]),
    ("beta", "eeg", ["workload_low_beta_power"]),
    ("scl", "physio", ["gsr_mean_SCL"]),
    ("hr", "physio", ["ecg_mean_HR"]),
    ("both", "both", ["workload_posterior_alpha_power", "gsr_mean_SCL"]),
]


def fit_score(Xtr, ytr, Xte, yte):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    sc = StandardScaler().fit(np.nan_to_num(Xtr))
    clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0)
    clf.fit(sc.transform(np.nan_to_num(Xtr)), ytr)
    return balanced_accuracy_score(yte, clf.predict(sc.transform(np.nan_to_num(Xte))))


def run(recs, idx, mode):
    subs = H.subjects(recs)
    by = {}
    for (s, ses, t), (X, y) in recs.items():
        by.setdefault(s, []).append((t, H.znorm(X[:, idx]), y))
    per_task = {t: [] for t in H.TASKS}
    for tgt in subs:
        for t in H.TASKS:
            te = [(Xz, y) for (tt, Xz, y) in by[tgt] if tt == t]
            if not te:
                continue
            Xte = np.vstack([x for x, _ in te]); yte = np.concatenate([y for _, y in te])
            src = [(Xz, y) for s in subs if s != tgt for (tt, Xz, y) in by[s]
                   if mode == "all_tasks" or tt == t]
            Xtr = np.vstack([x for x, _ in src]); ytr = np.concatenate([y for _, y in src])
            a = fit_score(Xtr, ytr, Xte, yte)
            if np.isfinite(a):
                per_task[t].append(a)
    bt = {t: (round(float(np.mean(v)), 3) if v else None) for t, v in per_task.items()}
    allv = [a for v in per_task.values() for a in v]
    return (round(float(np.mean(allv)), 3) if allv else None), bt


def main():
    res = {}
    cache = {}
    for windowing in ("block", "trial"):
        for label, base, names in FEATS:
            if (windowing, base) not in cache:
                cache[(windowing, base)] = H.load(windowing, base)
            recs, cols = cache[(windowing, base)]
            idx = H.col_index(cols, names)
            for mode in ("all_tasks", "same_task"):
                overall, bt = run(recs, idx, mode)
                res.setdefault(mode, {}).setdefault(label, {})[windowing] = \
                    {"overall": overall, "by_task": bt}
    suf = H.suffix()
    (HERE / f"_stage3{suf}_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    def grid(mode):
        print(f"\n=== STAGE 3  source={mode}  (balanced acc; per-recording z-norm) ===")
        print(f"{'feature':14}{'block':>9}{'8-sec':>9}   per-task(block) color/nback/rot/switch")
        for label, base, _ in FEATS:
            b = res[mode][label]["block"]; tr = res[mode][label]["trial"]
            bt = b["by_task"]
            pt = "/".join(str(bt[t]) for t in H.TASKS)
            print(f"{label:14}{str(b['overall']):>9}{str(tr['overall']):>9}   {pt}")
    grid("all_tasks"); grid("same_task")
    print(f"\nsaved _stage3{suf}_results.json")


if __name__ == "__main__":
    main()
