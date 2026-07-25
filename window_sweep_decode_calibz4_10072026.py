"""window_sweep_decode_calibz4_10072026.py  (NEW COPY of window_sweep_decode_10072026.py; originals untouched)

Z-NORM-ONLY CALIBRATION experiment @ 15 s windows. This is the UNSUPERVISED sibling of the calib4
experiment: the target's first 4 blocks are used ONLY to seed the causal z-normalization - their LABELS
are NOT used, so NOTHING from the target enters the training set.

  (1) GENERALIZATION regimes (xsession, pairwise, loso, loto_cross, loto_within, xsubj_xtask): the
      target/test recording's FIRST 4 BLOCKS are used ONLY to SEED the target's causal z-normalization
      (warm start). The classifier is trained on the SOURCE recordings ONLY (no target labels). Testing is
      on the target's REMAINING blocks (5-8). So each generalization score = "train on source(all); test on
      target's blocks 5-8, normalized causally starting from the target's first-4-block statistics".
      (Contrast with calib4, where the target's first 4 blocks WITH labels were also added to training.)

  (2) FIVE feature sets are scored: eeg | physio (no eog) | eog | eeg_physio (eeg + physio, no eog) |
      full (eeg + physio + eog).

WITHIN-recording is LEFT AS-IS (first-half train / second-half test, causal z-norm) per the user.

Reads _winsweep_10072026/{rec}_w15.csv (already extracted). Saves _winsweep_calibz4_results_10072026/
w15_{subset}.json (resumable). NON-DESTRUCTIVE.
"""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_physio_10072026 as P          # for FEATURE_COLUMNS only (not a main-script import)

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
WIN = HERE / "_winsweep_10072026"                       # corrected-channel window-sweep features (reused)
OUTD = HERE / "_winsweep_calibz4_results_10072026"; OUTD.mkdir(exist_ok=True)
META = ["subject", "session", "task", "block", "y", "t_start"]
EPS = 1e-8
WARM = 2
CALIB_BLOCKS = 4                                        # target's first 4 blocks used for calibration
TASKS = ["color", "nback", "rotation", "switch"]
_MASK = json.load(open(HERE / "_channel_corrupt_mask_v2.json")) if (HERE / "_channel_corrupt_mask_v2.json").exists() else {}
MASKMAP = {k: set(v["cols"]) for k, v in _MASK.items()}


def col_groups(cols):
    physio = [c for c in P.FEATURE_COLUMNS if c in cols]
    eog = [c for c in physio if c.startswith("eog_")]
    phys_noeog = [c for c in physio if not c.startswith("eog_")]
    eeg = [c for c in cols if c not in META and c not in physio]
    return {"eeg": eeg, "physio": phys_noeog, "eog": eog,
            "eeg_physio": eeg + phys_noeog, "full": eeg + physio}


def load(size, feats):
    recs = {}
    for f in sorted(WIN.glob(f"*_{size}.csv")):
        d = pd.read_csv(f)
        lab = f.name[: -(len(size) + 5)]
        if lab in MASKMAP:
            for c in MASKMAP[lab] & set(feats):
                d[c] = np.nan
        X = d[feats].to_numpy(float)
        cm = np.nanmean(np.where(np.isfinite(X), X, np.nan), 0); cm = np.where(np.isfinite(cm), cm, 0.0)
        X = np.where(np.isfinite(X), X, cm)
        recs[lab] = {"X": X, "y": d["y"].to_numpy(int), "order": d["t_start"].to_numpy(float),
                     "block": d["block"].to_numpy(int), "subject": str(d["subject"].iloc[0]),
                     "session": str(d["session"].iloc[0]), "task": str(d["task"].iloc[0])}
    return recs


def zfull(X):
    return (X - X.mean(0)) / (X.std(0) + EPS)


def zcausal(X, order, seed=None):
    idx = np.argsort(order, kind="stable")
    Xo = X[idx]; out = np.empty_like(Xo)
    n = X.shape[1]
    if seed is not None and len(seed):
        s = seed.sum(0).astype(float); ss = (seed * seed).sum(0).astype(float); c = len(seed)
    else:
        s = np.zeros(n); ss = np.zeros(n); c = 0
    for i in range(len(Xo)):
        x = Xo[i]
        if c >= WARM:
            mu = s / c; sd = np.sqrt(np.clip(ss / c - mu * mu, EPS, None)) + EPS
            out[i] = (x - mu) / sd
        else:
            out[i] = x
        s += x; ss += x * x; c += 1
    res = np.empty_like(out); res[idx] = out
    return res


# ---- ORIGINAL scoring (used by WITHIN, left as-is) --------------------------------------------------
def score(train_list, te, seed=None):
    ytr = np.concatenate([r["y"] for r in train_list])
    if len(np.unique(ytr)) < 2 or len(np.unique(te["y"])) < 2:
        return np.nan
    Xtr = np.vstack([zfull(r["X"]) for r in train_list])
    Xte = zcausal(te["X"], te["order"], seed=seed)
    sc = StandardScaler().fit(np.nan_to_num(Xtr))
    clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0)
    clf.fit(sc.transform(np.nan_to_num(Xtr)), ytr)
    return balanced_accuracy_score(te["y"], clf.predict(sc.transform(np.nan_to_num(Xte))))


# ---- CALIBRATION scoring (used by all GENERALIZATION regimes) --------------------------------------
def _split_calib(te):
    """Split a target rec into (calibration = first CALIB_BLOCKS blocks) and (test = remaining blocks)."""
    blks = sorted(np.unique(te["block"]))
    calib_blks = blks[:CALIB_BLOCKS]; test_blks = blks[CALIB_BLOCKS:]
    cm = np.isin(te["block"], calib_blks); tm = np.isin(te["block"], test_blks)
    calib = {"X": te["X"][cm], "y": te["y"][cm]}
    test = {"X": te["X"][tm], "y": te["y"][tm], "order": te["order"][tm]}
    return calib, test


def score_calib(train_list, te):
    """Z-NORM-ONLY calibration: train on the SOURCE recordings ONLY (offline z); the target's first 4
    blocks are used ONLY to SEED the target's causal z-normalization (their labels are NOT used). Test on
    the target's remaining blocks, causally z-normed starting from the (raw) calibration-block statistics."""
    calib, test = _split_calib(te)
    if test["X"].shape[0] == 0 or len(np.unique(test["y"])) < 2:
        return np.nan
    ytr = np.concatenate([r["y"] for r in train_list])          # SOURCE labels only (no target labels)
    if len(np.unique(ytr)) < 2:
        return np.nan
    Xtr = np.vstack([zfull(r["X"]) for r in train_list])         # SOURCE features only
    Xte = zcausal(test["X"], test["order"], seed=calib["X"] if calib["X"].shape[0] else None)  # calib seeds z-norm ONLY
    sc = StandardScaler().fit(np.nan_to_num(Xtr))
    clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0)
    clf.fit(sc.transform(np.nan_to_num(Xtr)), ytr)
    return balanced_accuracy_score(test["y"], clf.predict(sc.transform(np.nan_to_num(Xte))))


def mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.mean(v)), 4) if v else None


# --------------------------------------------------------------------------- regimes
def within_recording(recs):
    """LEFT AS-IS: first-half train / second-half test, causal z-norm seeded by the (z-scored) train."""
    per = {}
    for lab, r in recs.items():
        blks = sorted(np.unique(r["block"]))
        if len(blks) < 4:
            per[lab] = None; continue
        half = blks[: len(blks) // 2]
        trm = np.isin(r["block"], half)
        tr = {"X": r["X"][trm], "y": r["y"][trm], "order": r["order"][trm]}
        te = {"X": r["X"][~trm], "y": r["y"][~trm], "order": r["order"][~trm]}
        if len(np.unique(tr["y"])) < 2 or len(np.unique(te["y"])) < 2:
            per[lab] = None; continue
        per[lab] = score([tr], te, seed=zfull(tr["X"]) if len(tr["X"]) else None)
    bytask = {t: mean([v for k, v in per.items() if recs[k]["task"] == t]) for t in TASKS}
    return {"per_recording": per, "per_task": bytask, "overall": mean(list(per.values()))}


def cross_session(recs):
    pairs = {}
    for lab, r in recs.items():
        pairs.setdefault((r["subject"], r["task"]), {})[r["session"]] = lab
    per = {}
    for (s, t), by in pairs.items():
        if "ses-a" in by and "ses-b" in by:
            a, b = recs[by["ses-a"]], recs[by["ses-b"]]
            per[f"{s}_{t}"] = mean([score_calib([a], b), score_calib([b], a)])
    bysub = {}
    for k, v in per.items():
        bysub.setdefault(k.split("_")[0], []).append(v)
    return {"per_subject_task": per,
            "per_subject": {s: mean(vs) for s, vs in bysub.items()},
            "per_task": {t: mean([v for k, v in per.items() if k.endswith(t)]) for t in TASKS},
            "overall": mean(list(per.values()))}


def pairwise(recs):
    labs = list(recs)
    cell = {}
    for a in labs:
        for b in labs:
            if a == b:
                continue
            cell[f"{a}>{b}"] = score_calib([recs[a]], recs[b])
    def diff_subj(k):
        a, b = k.split(">"); return recs[a]["subject"] != recs[b]["subject"]
    astr = {a: mean([cell[f"{a}>{b}"] for b in labs if a != b and recs[a]["subject"] != recs[b]["subject"]])
            for a in labs}
    aste = {b: mean([cell[f"{a}>{b}"] for a in labs if a != b and recs[a]["subject"] != recs[b]["subject"]])
            for b in labs}
    def task_pool(cond):
        return {t: mean([v for k, v in cell.items() if diff_subj(k) and cond(k, t)]) for t in TASKS}
    per_task = task_pool(lambda k, t: recs[k.split(">")[0]]["task"] == t and recs[k.split(">")[1]]["task"] == t)
    both_a = task_pool(lambda k, t: recs[k.split(">")[0]]["task"] == t and recs[k.split(">")[1]]["task"] == t
                       and recs[k.split(">")[0]]["session"] == "ses-a" and recs[k.split(">")[1]]["session"] == "ses-a")
    both_b = task_pool(lambda k, t: recs[k.split(">")[0]]["task"] == t and recs[k.split(">")[1]]["task"] == t
                       and recs[k.split(">")[0]]["session"] == "ses-b" and recs[k.split(">")[1]]["session"] == "ses-b")
    return {"matrix": cell, "avg_as_train": astr, "avg_as_test": aste,
            "per_task_bothsame": per_task, "per_task_both_ses_a": both_a, "per_task_both_ses_b": both_b,
            "overall_diff_subject": mean([v for k, v in cell.items() if diff_subj(k)])}


def loso(recs):
    out = {}
    for regime in ("ses-a", "ses-b", "all"):
        per = {}
        for t in TASKS:
            for lab, r in recs.items():
                if r["task"] != t:
                    continue
                if regime in ("ses-a", "ses-b") and r["session"] != regime:
                    continue
                if regime == "ses-a":
                    train = [x for k, x in recs.items() if x["task"] == t and x["session"] == "ses-a"
                             and x["subject"] != r["subject"]]
                elif regime == "ses-b":
                    train = [x for k, x in recs.items() if x["task"] == t and x["session"] == "ses-b"
                             and x["subject"] != r["subject"]]
                else:
                    train = [x for k, x in recs.items() if x["task"] == t
                             and x["subject"] != r["subject"]]
                if train:
                    per[lab] = score_calib(train, r)
        out[regime] = {"per_recording": per,
                       "per_task": {t: mean([v for k, v in per.items() if recs[k]["task"] == t]) for t in TASKS},
                       "overall": mean(list(per.values()))}
    return out


def loto_cross(recs):
    out = {}
    for regime in ("ses-a", "ses-b", "all"):
        per = {}
        for lab, r in recs.items():
            if regime in ("ses-a", "ses-b") and r["session"] != regime:
                continue
            if regime == "all":
                train = [x for k, x in recs.items() if x["task"] != r["task"]]
            else:
                train = [x for k, x in recs.items() if x["task"] != r["task"] and x["session"] == regime]
            if train:
                per[lab] = score_calib(train, r)
        out[regime] = {"per_task": {t: mean([v for k, v in per.items() if recs[k]["task"] == t]) for t in TASKS},
                       "per_recording": per, "overall": mean(list(per.values()))}
    return out


def loto_within(recs):
    per = {}
    for lab, r in recs.items():
        train = [x for k, x in recs.items() if x["subject"] == r["subject"]
                 and x["session"] == r["session"] and x["task"] != r["task"]]
        if train:
            per[lab] = score_calib(train, r)
    def bys(sess):
        return {t: mean([v for k, v in per.items() if recs[k]["task"] == t and recs[k]["session"] == sess])
                for t in TASKS}
    subj = {}
    for k, v in per.items():
        subj.setdefault((recs[k]["subject"], recs[k]["session"]), []).append(v)
    return {"per_task_ses_a": bys("ses-a"), "per_task_ses_b": bys("ses-b"),
            "per_subject_session": {f"{s}_{ss}": mean(vs) for (s, ss), vs in subj.items()},
            "per_session": {ss: mean([v for k, v in per.items() if recs[k]["session"] == ss])
                            for ss in ("ses-a", "ses-b")},
            "overall": mean(list(per.values()))}


def xsubj_xtask(recs):
    per = {}
    for lab, r in recs.items():
        train = [x for k, x in recs.items() if x["subject"] != r["subject"] and x["task"] != r["task"]]
        if train:
            per[lab] = score_calib(train, r)
    return {"per_recording": per,
            "per_subject": {s: mean([v for k, v in per.items() if recs[k]["subject"] == s])
                            for s in sorted({r["subject"] for r in recs.values()})},
            "per_task": {t: mean([v for k, v in per.items() if recs[k]["task"] == t]) for t in TASKS},
            "per_session": {ss: mean([v for k, v in per.items() if recs[k]["session"] == ss])
                            for ss in ("ses-a", "ses-b")},
            "overall": mean(list(per.values()))}


REGIMES = {"within": within_recording, "xsession": cross_session, "pairwise": pairwise,
           "loso": loso, "loto_cross": loto_cross, "loto_within": loto_within,
           "xsubj_xtask": xsubj_xtask}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["w15"])
    ap.add_argument("--subsets", nargs="+", default=["eeg", "physio", "eog", "eeg_physio", "full"])
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES))
    args = ap.parse_args()
    for size in args.sizes:
        any_file = next(WIN.glob(f"*_{size}.csv"), None)
        if any_file is None:
            print(f"{size}: no extracted files, skipping"); continue
        groups = col_groups(list(pd.read_csv(any_file, nrows=1).columns))
        for subset in args.subsets:
            outf = OUTD / f"{size}_{subset}.json"
            done = json.load(open(outf)) if outf.exists() else {}
            recs = load(size, groups[subset])
            for reg in args.regimes:
                if reg in done:
                    continue
                done[reg] = REGIMES[reg](recs)
                json.dump(done, open(outf, "w"), indent=1)
                ov = done[reg].get("overall") if isinstance(done[reg], dict) else None
                print(f"{size} {subset:11} {reg:12} overall={ov}")
    print("done")


if __name__ == "__main__":
    main()
