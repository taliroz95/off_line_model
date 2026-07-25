"""decode_trial_performance_label.py

User's proposal: label EACH TRIAL by its own performance, not the block design.
  high-load (1) = the subject made a MISTAKE, or was CORRECT but TOO SLOW
  low-load  (0) = CORRECT and FAST
"Too slow" = slower than the recording's median correct-trial RT (per recording).

Decoded from EEG+physio features two ways:
  * block-grouped CV (leak-safe, comparable to the design-label numbers)
  * random 5-fold CV (reference; can be optimistic via trial autocorrelation)

All 4 tasks. NOTE: n-back RT is sparse (responses only on ~15% of trials), so for
n-back "slow" applies only to those response trials; correct-rejections (no RT)
count as low-load. The n-back label is therefore mostly error-vs-correct driven.
Compared with the design Easy/Hard label (block-CV):
  colors 0.569 | nback 0.661 | rotation 0.430 | switch 0.457.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.svm import SVC

import within_subject_blockcv as W
from behavioral_learning_analysis import load_behavior, subjects_present

ALL_TASKS = ["colors", "nback", "rotation", "switch"]
DESIGN_LEAKFREE = {"colors": 0.569, "nback": 0.661, "rotation": 0.430, "switch": 0.457}
RS = 2


def trial_labels(beh):
    """1 = error OR (correct & slow);  0 = correct & not-slow (fast, or no RT e.g.
    a correct rejection). Every trial is labelled (no drops)."""
    rt = pd.to_numeric(beh["reaction_time"], errors="coerce").to_numpy()
    correct = beh["correct"].astype(bool).to_numpy()
    cm = np.isfinite(rt) & correct
    if cm.sum() < 10:
        return np.full(len(beh), -1, dtype=int)
    thr = np.median(rt[cm])                       # recording-level median correct RT
    high = (~correct) | (correct & np.isfinite(rt) & (rt > thr))
    return high.astype(int)                        # low = correct & not slow (incl. no RT)


def run(label, beh, grouped):
    d = W.load_recording_by_label(label)
    feat = W.feature_frame(d)
    X = feat.to_numpy(dtype=float); cols = list(feat.columns)
    block = np.asarray(d["block"], dtype=int)
    if len(beh) != X.shape[0]:
        return None
    y = trial_labels(beh)
    keep = y >= 0
    X, yk, g = X[keep], y[keep], block[keep]
    if len(np.unique(yk)) < 2 or yk.size < 30:
        return None

    if grouped:
        ne = np.unique(g[yk == 0]).size; nh = np.unique(g[yk == 1]).size
        ns = min(4, ne, nh)
        if ns < 2:
            return None
        splits = StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=RS).split(X, yk, g)
    else:
        splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS).split(X, yk)

    lin, rbf = [], []
    for tr, te in splits:
        if len(np.unique(yk[tr])) < 2 or len(np.unique(yk[te])) < 2:
            continue
        Xtr, Xte = W._prepare(X[tr], X[te], cols, W.LOWVAR_THRESHOLD)
        if Xtr is None:
            continue
        for kernel, store in [("linear", lin), ("rbf", rbf)]:
            kw = {"C": 1.0} if kernel == "linear" else {"C": 1.0, "gamma": "scale"}
            clf = SVC(kernel=kernel, random_state=RS, **kw)
            clf.fit(Xtr, yk[tr])
            store.append(balanced_accuracy_score(yk[te], clf.predict(Xte)))
    if not lin:
        return None
    return float(np.mean(lin)), float(np.mean(rbf)), int(yk.size), float(yk.mean())


def main():
    subs = subjects_present()
    print(f"{'='*74}\nDECODING A PER-TRIAL PERFORMANCE LABEL (error OR slow = high load)\n{'='*74}")
    print(f"  {'task':<9} {'recording':<12} {'GRP lin':>7} {'GRP rbf':>7} {'RND lin':>7} {'RND rbf':>7} {'%high':>6}")
    agg = {t: {"grp": [], "rnd": []} for t in ALL_TASKS}
    for task in ALL_TASKS:
        for s in subs:
            label = f"{task}_{int(s):02d}a"
            beh = load_behavior(s, task)
            if beh is None or beh.empty:
                continue
            rg = run(label, beh, grouped=True)
            rr = run(label, beh, grouped=False)
            if rg is None and rr is None:
                continue
            gl, gr = (rg[0], rg[1]) if rg else (np.nan, np.nan)
            rl, rr_ = (rr[0], rr[1]) if rr else (np.nan, np.nan)
            frac = rg[3] if rg else (rr[3] if rr else np.nan)
            print(f"  {task:<9} {label:<12} {gl:>7.3f} {gr:>7.3f} {rl:>7.3f} {rr_:>7.3f} {frac:>6.2f}")
            if rg:
                agg[task]["grp"].append((rg[0], rg[1]))
            if rr:
                agg[task]["rnd"].append((rr[0], rr[1]))

    print(f"\n{'='*74}\nSUMMARY (mean over recordings)\n{'='*74}")
    print(f"  {'task':<9} {'GRP lin':>7} {'GRP rbf':>7}  {'RND lin':>7} {'RND rbf':>7}   {'design (block-CV)':>17}")
    for task in ALL_TASKS:
        grp = np.array(agg[task]["grp"], float); rnd = np.array(agg[task]["rnd"], float)
        gl = np.nanmean(grp[:, 0]) if grp.size else np.nan
        gr = np.nanmean(grp[:, 1]) if grp.size else np.nan
        rl = np.nanmean(rnd[:, 0]) if rnd.size else np.nan
        rr = np.nanmean(rnd[:, 1]) if rnd.size else np.nan
        print(f"  {task:<9} {gl:>7.3f} {gr:>7.3f}  {rl:>7.3f} {rr:>7.3f}   {DESIGN_LEAKFREE[task]:>17.3f}")
    print("\n  GRP = leak-safe (block-grouped). RND = random 5-fold (optimistic).")
    print("  If GRP is near 0.5, features don't track per-trial performance either.")


if __name__ == "__main__":
    main()
