"""online_causal.py

TRUE real-time / causal deployment simulation. For a target recording, walk its units in TEMPORAL
order and normalize each incoming unit by a RUNNING mean/SD over ONLY the PRECEDING units of that
recording (expanding window; label-free; no future/test data). Three schemes are compared, all with a
model trained on the source (other subjects / other session), a linear SVM, balanced accuracy:
  cold          - population only: source StandardScaler applied to the RAW target (no adaptation);
  online        - causal running z-norm from preceding target units, then the source scaler;
  transductive  - full per-recording z-norm of the target (uses ALL its units incl. future) = the
                  offline-optimistic reference used elsewhere in this study.
Block level (each block = the average of its 8 s windows) AND 8-second trial level; EEG and EEG+physio;
cross-subject LOSO and cross-session. A block-position warm-up curve is saved. NON-DESTRUCTIVE.
-> _online_causal_results.json, _online_causal.png
"""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import stage_harness as H

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
WARM = 2  # units needed before the running estimate is used


def train_source(src_list):
    Xs = np.vstack([H.znorm(M) for M, _ in src_list])
    ys = np.concatenate([y for _, y in src_list])
    if len(np.unique(ys)) < 2:
        return None, None
    sc = StandardScaler().fit(np.nan_to_num(Xs))
    clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0)
    clf.fit(sc.transform(np.nan_to_num(Xs)), ys)
    return sc, clf


def online_preds(sc, clf, Xt, order):
    n = Xt.shape[1]
    s = np.zeros(n); ss = np.zeros(n); c = 0
    out = np.empty(len(order), int)
    for k, i in enumerate(order):
        x = Xt[i]
        if c >= WARM:
            mu = s / c
            sd = np.sqrt(np.clip(ss / c - mu * mu, 1e-12, None)) + 1e-8
            xz = (x - mu) / sd
        else:
            xz = x  # population fallback: the source scaler centers it
        out[k] = clf.predict(sc.transform(np.nan_to_num(xz[None])))[0]
        s += x; ss += x * x; c += 1
    return out


def one_target(sc, clf, Xt, yt, order):
    yo = yt[order]
    if len(np.unique(yo)) < 2:
        return None
    cold = clf.predict(sc.transform(np.nan_to_num(Xt[order])))
    trans = clf.predict(sc.transform(np.nan_to_num(H.znorm(Xt)[order])))
    onl = online_preds(sc, clf, Xt, order)
    return {"cold": balanced_accuracy_score(yo, cold),
            "online": balanced_accuracy_score(yo, onl),
            "transductive": balanced_accuracy_score(yo, trans),
            "online_correct": (onl == yo).astype(float), "y": yo}


def temporal_order(level, X, blk):
    return np.argsort(blk) if level == "block" else np.arange(len(X))  # trials already in stim order


def run(level, modality, regime):
    recs, _ = H.load(level, modality, return_blocks=True)
    accs = {m: [] for m in ("cold", "online", "transductive")}
    pos_correct = {}  # block-position -> list of correctness (block level only)
    if regime == "loso":
        ses = {(s, t): v for (s, sess, t), v in recs.items() if sess == "ses-a"}
        for t in H.TASKS:
            subs = sorted({s for (s, tt) in ses if tt == t}, key=H.E.subject_number)
            for tgt in subs:
                Xt, yt, blk = ses[(tgt, t)]
                sc, clf = train_source([(ses[(s, t)][0], ses[(s, t)][1]) for s in subs if s != tgt])
                if sc is None:
                    continue
                o = one_target(sc, clf, Xt, yt, temporal_order(level, Xt, blk))
                if o:
                    for m in accs:
                        accs[m].append(o[m])
                    if level == "block":
                        for p, cval in enumerate(o["online_correct"]):
                            pos_correct.setdefault(p, []).append(cval)
    else:  # cross_session
        pairs = {}
        for (s, sess, t), v in recs.items():
            pairs.setdefault((s, t), {})[sess] = v
        for (s, t), by in pairs.items():
            if "ses-a" in by and "ses-b" in by:
                for src, tg in (("ses-a", "ses-b"), ("ses-b", "ses-a")):
                    Xt, yt, blk = by[tg]
                    sc, clf = train_source([(by[src][0], by[src][1])])
                    if sc is None:
                        continue
                    o = one_target(sc, clf, Xt, yt, temporal_order(level, Xt, blk))
                    if o:
                        for m in accs:
                            accs[m].append(o[m])
                        if level == "block":
                            for p, cval in enumerate(o["online_correct"]):
                                pos_correct.setdefault(p, []).append(cval)
    res = {m: round(float(np.mean(v)), 3) if v else None for m, v in accs.items()}
    if level == "block":
        res["online_by_position"] = [round(float(np.mean(pos_correct[p])), 3)
                                      for p in sorted(pos_correct) if len(pos_correct[p]) >= 5]
    return res


def main():
    R = {}
    for level in ("block", "trial"):
        R[level] = {}
        for modality in ("eeg", "both"):
            R[level][modality] = {}
            for regime in ("loso", "cross_session"):
                R[level][modality][regime] = run(level, modality, regime)
                r = R[level][modality][regime]
                print(f"[{level:5} {modality:4} {regime:13}] cold {r['cold']}  online {r['online']}  "
                      f"transductive {r['transductive']}")
    (HERE / "_online_causal_results.json").write_text(json.dumps(R, indent=2), encoding="utf-8")

    # warm-up figure: block-level online accuracy by block position (LOSO), EEG
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, modality in zip(axes, ("eeg", "both")):
        r = R["block"][modality]["loso"]
        cur = r.get("online_by_position", [])
        xs = np.arange(1, len(cur) + 1)
        ax.plot(xs, cur, "-o", color="#4472C4", lw=2.2, label="online (running z-norm)")
        ax.axhline(r["cold"], color="#808080", ls="--", lw=1.6, label=f"cold/population ({r['cold']})")
        ax.axhline(r["transductive"], color="#C0504D", ls="--", lw=1.6,
                   label=f"transductive/offline ({r['transductive']})")
        ax.axhline(0.5, color="0.6", ls=":", lw=1)
        ax.set_ylim(0.4, 0.8); ax.set_xlabel("block position in session"); ax.grid(alpha=0.25)
        ax.set_ylabel("accuracy"); ax.set_title(f"{modality.upper()} - cross-subject (LOSO)")
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Online/causal deployment: per-block accuracy warms up toward the offline number",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(HERE / "_online_causal.png", dpi=170)
    plt.close(fig)
    print("\nsaved _online_causal_results.json, _online_causal.png")


if __name__ == "__main__":
    main()
