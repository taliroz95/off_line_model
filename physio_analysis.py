"""physio_analysis.py

Same scrutiny as EEG, but for the PHYSIOLOGICAL features (ECG / GSR / RESP):
  (A) group-level load effect (hard - easy) per feature, across recordings;
  (B) single-trial decodability physio-only:
        - within-subject, leak-free block-grouped CV (per task + total)
        - cross-subject leave-one-subject-out (per task -> total)
        - cross-task leave-one-task-out (per subject -> total)

Tells us whether physiology is any more promising than EEG for the real goal
(per-trial decoding that generalizes).
"""
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import within_subject_blockcv as W
W.FEATURE_SET = "physio"          # make all W helpers use physio features only

TASK_ORDER = ["color", "nback", "rotation", "switch"]

# expected direction of (hard - easy) from the literature
PHYS_DIR = {
    "gsr_mean_SCL": "up", "gsr_std_SCL": "?", "gsr_slope_SCL": "?",
    "gsr_SCR_count": "up", "gsr_mean_SCR_amplitude": "up",
    "gsr_mean_SCR_latency": "?", "gsr_SCR_area": "up",
    "ecg_mean_HR": "up", "ecg_mean_RR": "down", "ecg_std_RR": "down", "ecg_std_HR": "?",
    "resp_rate_per_min": "up", "resp_respiration_amplitude": "?",
}


def load_all():
    out = []
    for p in sorted(W.PHYSIO_DIR.glob("*_physio.csv")):
        label = p.name[:-len("_physio.csv")]
        try:
            out.append(W.load_recording_by_label(label))
        except Exception:
            pass
    return out


def load_index_ses_a():
    index = {}
    for p in sorted(W.PHYSIO_DIR.glob("*a_physio.csv")):
        label = p.name[:-len("_physio.csv")]
        try:
            d = W.load_recording_by_label(label)
        except Exception:
            continue
        if d["session"] == "ses-a":
            index[(d["subject"], d["task"])] = d
    return index


def cross_gen(train_list, test_d):
    frames = [W.feature_frame(d) for d in train_list]
    tf = W.feature_frame(test_d)
    common = set(frames[0].columns)
    for f in frames[1:]:
        common &= set(f.columns)
    common &= set(tf.columns)
    common = [c for c in frames[0].columns if c in common]
    if not common:
        return None
    Xtr = np.vstack([f[common].to_numpy(float) for f in frames])
    ytr = np.concatenate([np.asarray(d["y"], int) for d in train_list])
    Xte = tf[common].to_numpy(float); yte = np.asarray(test_d["y"], int)
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None
    Xtrn, Xten = W._prepare(Xtr, Xte, common, W.LOWVAR_THRESHOLD)
    if Xtrn is None:
        return None
    out = {}
    for k, kw in [("linear", {"C": 1.0}), ("rbf", {"C": 1.0, "gamma": "scale"})]:
        clf = SVC(kernel=k, random_state=W.RANDOM_STATE, **kw); clf.fit(Xtrn, ytr)
        out[k] = balanced_accuracy_score(yte, clf.predict(Xten))
    return out


def main():
    recs = load_all()
    print(f"{'='*70}\n(A) GROUP-LEVEL PHYSIO LOAD EFFECT (hard - easy), {len(recs)} recordings\n{'='*70}")
    print(f"  {'feature':<24} {'meanD(z)':>9} {'%exp':>6} {'Wilcoxon p':>11}")
    for col, direction in PHYS_DIR.items():
        diffs = []
        for d in recs:
            if col not in d["phys_df"].columns:
                continue
            x = d["phys_df"][col].to_numpy(float); y = np.asarray(d["y"], int)
            m = np.isfinite(x)
            e = x[m & (y == 0)]; h = x[m & (y == 1)]
            if e.size < 5 or h.size < 5:
                continue
            sd = np.std(x[m])
            if not np.isfinite(sd) or sd == 0:
                continue
            diffs.append((h.mean() - e.mean()) / sd)
        diffs = np.array(diffs)
        if diffs.size < 5:
            print(f"  {col:<24}  (insufficient)"); continue
        n_pos = int((diffs > 0).sum())
        if direction == "up":
            pct = 100 * n_pos / diffs.size
        elif direction == "down":
            pct = 100 * (diffs.size - n_pos) / diffs.size
        else:
            pct = 100 * max(n_pos, diffs.size - n_pos) / diffs.size
        try:
            p = wilcoxon(diffs).pvalue
        except Exception:
            p = np.nan
        star = "  <--" if (pct >= 65 and p < 0.05) else ""
        print(f"  {col:<24} {diffs.mean():>9.3f} {pct:>5.0f}% {p:>11.4f}{star}")

    # ---------- (B) decodability ----------
    print(f"\n{'='*70}\n(B) PHYSIO-ONLY SINGLE-TRIAL DECODING (balanced accuracy)\n{'='*70}")

    # within-subject, leak-free block CV
    print("  within-subject block-CV (leak-free):")
    by_task = {t: [] for t in TASK_ORDER}
    for d in recs:
        res = W.within_subject_block_cv(d)
        if res.get("error"):
            continue
        by_task.setdefault(d["task"], []).append(res["linear_balanced_accuracy"])
    allv = []
    for t in TASK_ORDER:
        v = by_task.get(t, [])
        if v:
            allv += v
            print(f"    {t:<9} lin={np.mean(v):.3f}  (n={len(v)})")
    if allv:
        print(f"    {'TOTAL':<9} lin={np.mean(allv):.3f}")

    index = load_index_ses_a()
    subs = sorted({s for (s, t) in index}, key=W.subject_number)

    # cross-subject LOSO (per task -> total)
    los = []
    for task in TASK_ORDER:
        ss = [s for s in subs if (s, task) in index]
        for held in ss:
            res = cross_gen([index[(s, task)] for s in ss if s != held], index[(held, task)])
            if res:
                los.append(res["linear"])
    # cross-task LOTO (per subject -> total)
    lot = []
    for s in subs:
        ts = [t for t in TASK_ORDER if (s, t) in index]
        for held in ts:
            res = cross_gen([index[(s, t)] for t in ts if t != held], index[(s, held)])
            if res:
                lot.append(res["linear"])
    print(f"\n  cross-subject LOSO (physio): lin={np.mean(los):.3f}  (folds={len(los)})")
    print(f"  cross-task    LOTO (physio): lin={np.mean(lot):.3f}  (folds={len(lot)})")
    print("\n  (EEG+physio baselines: within-subj ~0.53, cross-subj ~0.50, cross-task ~0.52)")


if __name__ == "__main__":
    main()
