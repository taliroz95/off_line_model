"""decode_lowbeta_loso_pertask.py

Single-feature cross-subject (LOSO) decoding of Easy vs High, PER TASK separately, using JUST the
fronto-central low-beta workload feature (workload_low_beta_power). Posterior-alpha and frontal-theta
are included as reference single features. Reports balanced accuracy (trial + block level) and the
group direction (per-subject High-Easy mean of the baseline-corrected feature + #subjects in the
literature-expected direction). NON-DESTRUCTIVE; ses-a only; one recording per (subject, task).
"""
import sys
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import wilcoxon

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import within_subject_blockcv as W

W.FEATURE_SET = "eeg"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_25062026"

FEATURES = {
    "low_beta (fronto-central)": ("workload_low_beta_power", "down"),     # expected DOWN with load
    "posterior_alpha":           ("workload_posterior_alpha_power", "down"),
    "frontal_theta":             ("workload_frontal_theta_power", "up"),  # expected UP with load
}
TASKS = ["color", "nback", "rotation", "switch"]


def load_sesa_by_task():
    idx = {}
    for p in sorted(W.EEG_DIR.glob("*a_eeg.csv")):
        lab = p.name[: -len("_eeg.csv")]
        try:
            d = W.load_recording_by_label(lab)
        except Exception:
            continue
        if d["session"] == "ses-a":
            idx.setdefault(d["task"], []).append(d)
    return idx


def frame(d, feat, level):
    f = d["eeg_df"][[feat]].to_numpy(float)
    y = np.asarray(d["y"], int)
    if level == "trial":
        return f, y
    b = np.asarray(d["block"], int)
    tmp = pd.DataFrame({feat: f.ravel(), "__b": b})
    bm = tmp.groupby("__b").mean()
    yb = pd.Series(y).groupby(b).first().loc[bm.index].to_numpy()
    return bm[[feat]].to_numpy(float), yb


def loso_task(recs, feat, level):
    subs = sorted({d["subject"] for d in recs}, key=W.subject_number)
    accs = []
    for held in subs:
        train = [d for d in recs if d["subject"] != held]
        test = [d for d in recs if d["subject"] == held]
        if not train or not test:
            continue
        Xtr = np.vstack([frame(d, feat, level)[0] for d in train])
        ytr = np.concatenate([frame(d, feat, level)[1] for d in train])
        Xte = np.vstack([frame(d, feat, level)[0] for d in test])
        yte = np.concatenate([frame(d, feat, level)[1] for d in test])
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue
        Xtrn, Xten = W._prepare(Xtr, Xte, [feat], W.LOWVAR_THRESHOLD)
        if Xtrn is None:
            continue
        clf = SVC(kernel="linear", C=1.0, random_state=W.RANDOM_STATE).fit(Xtrn, ytr)
        accs.append(balanced_accuracy_score(yte, clf.predict(Xten)))
    return (float(np.mean(accs)), len(accs)) if accs else (float("nan"), 0)


def direction(recs, feat, expected):
    diffs = []
    for d in recs:
        v = d["eeg_df"][feat].to_numpy(float)
        y = np.asarray(d["y"], int)
        diffs.append(np.nanmean(v[y == 1]) - np.nanmean(v[y == 0]))   # High - Easy, per subject
    diffs = np.array(diffs, float)
    diffs = diffs[np.isfinite(diffs)]
    mean_diff = float(np.mean(diffs))
    dz = mean_diff / np.std(diffs, ddof=1) if diffs.size > 1 and np.std(diffs, ddof=1) > 0 else np.nan
    n_expected = int(np.sum(diffs < 0)) if expected == "down" else int(np.sum(diffs > 0))
    try:
        p = wilcoxon(diffs)[1] if diffs.size > 1 else np.nan
    except Exception:
        p = np.nan
    return mean_diff, dz, n_expected, diffs.size, p


def main():
    idx = load_sesa_by_task()
    print(f"{'='*86}")
    print("SINGLE-FEATURE cross-subject LOSO, per task  (Easy vs High; linear SVM; chance 0.50)")
    print(f"{'='*86}")
    for fname, (feat, expected) in FEATURES.items():
        print(f"\n### {fname}   [{feat}]   (literature: load {expected.upper()})")
        print(f"  {'task':<9} {'trialLOSO':>10} {'blockLOSO':>10}   {'High-Easy':>10} {'dz':>6} "
              f"{'dir(n)':>8} {'Wilcoxon':>9}")
        for t in TASKS:
            recs = idx.get(t, [])
            if not recs:
                continue
            tr = loso_task(recs, feat, "trial")
            bl = loso_task(recs, feat, "block")
            md, dz, ne, n, p = direction(recs, feat, expected)
            dzs = f"{dz:+.2f}" if np.isfinite(dz) else "  na"
            ps = f"{p:.3f}" if np.isfinite(p) else "  na"
            print(f"  {t:<9} {tr[0]:>10.3f} {bl[0]:>10.3f}   {md:>+10.3f} {dzs:>6} "
                  f"{f'{ne}/{n}':>8} {ps:>9}")


if __name__ == "__main__":
    main()
