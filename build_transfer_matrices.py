"""build_transfer_matrices.py

96x96 recording-level pairwise transfer matrices: cell (i,j) = balanced accuracy of an Easy/
High SVM TRAINED on recording i and TESTED on recording j (trial-level, leak-free: i != j are
different recordings). Diagonal (i==i) left blank. Six matrices = {EEG, physio, both} x
{no drift correction, with drift correction}. Drift correction = detrend EACH recording by its
own per-feature linear trend vs block position (label-free, section-37 style), applied to train
and test alike. Physio uses the masked set (section 50). One 2x3 figure (mono Blues).
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import within_subject_blockcv as W

OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EEG_DIR = W.OUTPUT_ROOT / "features_eeg_25062026"
PHYS_MASKED = W.OUTPUT_ROOT / "features_physio_25062026_masked"
LOWVAR = 0.01
TORDER = {"colors": 0, "nback": 1, "rotation": 2, "switch": 3}


def sort_key(label):
    task, rest = label.split("_")[0], label.split("_")[1]
    return (int(rest[:-1]), rest[-1], TORDER.get(task, 9))


def load_set(feature_set):
    """Return ordered list of (label, X, y, block) for all recordings, this feature set."""
    W.FEATURE_SET = feature_set
    W.EEG_DIR = EEG_DIR
    W.PHYSIO_DIR = PHYS_MASKED
    labels = sorted({p.name[:-len("_eeg.csv")] for p in EEG_DIR.glob("*_eeg.csv")}, key=sort_key)
    recs = []
    for lab in labels:
        try:
            d = W.load_recording_by_label(lab)
        except Exception:
            continue
        X = W.feature_frame(d).to_numpy(float)
        recs.append((lab, X, np.asarray(d["y"], int), np.asarray(d["block"], int)))
    return recs


def detrend(X, block):
    """Subtract each feature's linear trend vs block position (keep the mean); label-free."""
    bc = block.astype(float) - block.mean()
    denom = (bc ** 2).sum()
    if denom <= 0:
        return X
    Xd = X.copy()
    for f in range(X.shape[1]):
        col = X[:, f]; m = np.isfinite(col)
        if m.sum() > 2:
            slope = (bc[m] * (col[m] - col[m].mean())).sum() / (bc[m] ** 2).sum()
            Xd[m, f] = col[m] - slope * bc[m]
    return Xd


def fit_train(Xtr, ytr):
    finite = np.all(np.isfinite(Xtr), axis=0)
    if not finite.any():
        return None
    idx = np.where(finite)[0]
    Xs = Xtr[:, idx]
    lv = np.std(Xs, axis=0) >= LOWVAR
    keep = idx[lv]
    if keep.size == 0 or len(np.unique(ytr)) < 2:
        return None
    Xs = Xtr[:, keep]
    sc = StandardScaler().fit(Xs)
    clf = SVC(kernel="linear", C=1.0, random_state=W.RANDOM_STATE).fit(sc.transform(Xs), ytr)
    return keep, Xs.mean(axis=0), sc, clf


def predict(model, Xte, yte):
    keep, means, sc, clf = model
    Xt = Xte[:, keep].astype(float)
    bad = ~np.isfinite(Xt)
    if bad.any():
        Xt[bad] = np.take(means, np.where(bad)[1])
    return balanced_accuracy_score(yte, clf.predict(sc.transform(Xt)))


def build(recs, drift):
    n = len(recs)
    Xs = [detrend(X, b) if drift else X for _, X, _, b in recs]
    ys = [y for _, _, y, _ in recs]
    models = [fit_train(Xs[i], ys[i]) for i in range(n)]
    M = np.full((n, n), np.nan)
    for i in range(n):
        if models[i] is None:
            continue
        for j in range(n):
            if len(np.unique(ys[j])) < 2:
                continue
            M[i, j] = predict(models[i], Xs[j], ys[j])   # diagonal (i==j) = self-fit (~1.0, overfit)
    return M


def main():
    results, labels_ref = {}, None
    for fs in ("eeg", "physio", "both"):
        recs = load_set(fs)
        labels_ref = [r[0] for r in recs]
        for drift in (False, True):
            M = build(recs, drift)
            results[(fs, drift)] = M
            off = M[~np.isnan(M)]
            print(f"{fs:<7} drift={drift!s:<5} mean(off-diag)={off.mean():.3f} "
                  f"[{np.percentile(off,5):.3f}-{np.percentile(off,95):.3f}]")
    np.savez(OUT / "_transfer_matrices.npz",
             **{f"{fs}_{int(dr)}": results[(fs, dr)] for fs, dr in results},
             labels=np.array(labels_ref))

    # SIX separate big monochromatic figures, every recording labelled on both axes (Sveta style)
    n = len(labels_ref)
    fs_label = {"eeg": "EEG", "physio": "physio (masked)", "both": "both"}
    for fs in ("eeg", "physio", "both"):
        for drift in (False, True):
            M = results[(fs, drift)]
            fig, ax = plt.subplots(figsize=(26, 23))
            im = ax.imshow(M, cmap="Blues", vmin=0.40, vmax=1.0, aspect="equal",
                           interpolation="nearest")
            ax.set_xticks(range(n)); ax.set_xticklabels(labels_ref, rotation=90, fontsize=6)
            ax.set_yticks(range(n)); ax.set_yticklabels(labels_ref, fontsize=6)
            ax.set_xticks(np.arange(-.5, n, 1), minor=True)
            ax.set_yticks(np.arange(-.5, n, 1), minor=True)
            ax.grid(which="minor", color="white", lw=0.15); ax.tick_params(which="minor", length=0)
            ax.set_xlabel("data  (TEST recording)", fontsize=14)
            ax.set_ylabel("model  (TRAIN recording)", fontsize=14)
            ax.set_title(f"{fs_label[fs]} - {'WITH' if drift else 'no'} drift correction  "
                         f"(monochromatic; diagonal = self-fit)", fontsize=17)
            cb = fig.colorbar(im, fraction=0.046, pad=0.02)
            cb.set_label("balanced accuracy (chance 0.50)", fontsize=12)
            fig.tight_layout()
            tag = "drift" if drift else "nodrift"
            fig.savefig(OUT / f"_transfer_{fs}_{tag}.png", dpi=140)
            plt.close(fig)
            print(f"  saved _transfer_{fs}_{tag}.png")
    print("saved 6 big matrices + _transfer_matrices.npz")


if __name__ == "__main__":
    main()
