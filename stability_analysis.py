"""stability_analysis.py

Feature-selection STABILITY of her method (prescreen + LASSO cap 60) applied to two feature sets:
  - YOUR model   : your 191 EEG features (features_eeg_25062026, 8 s windows)
  - HER model    : her 3038 features (get_eeg_features_full, her inter-trial windows)
both on the SAME trials (8 s-valid), per recording, across her block-pair CV folds.

Metrics per recording (across folds): Nogueira et al. (2018) stability (0=random, 1=identical;
corrected for #candidates so 191 vs 3038 is a FAIR comparison) + mean pairwise Jaccard. Also the
global selection frequency -> which features her selector keeps most often on each model, and how
stable that is. Caches her 3038 matrices to _sveta_mats/. NON-DESTRUCTIVE.

Usage: python stability_analysis.py [nback|all|smoke]
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E
import sveta_eeg_features as SF
import sveta_cv as SCV

mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
EEG_DIR = E.OUTPUT_ROOT / "features_eeg_25062026"
MATS = HERE / "_sveta_mats"; MATS.mkdir(exist_ok=True)
META = {"subject", "session", "task", "label", "block", "condition", "y"}


def nogueira(Z):
    """Z: M x d binary selection matrix -> stability in ~[0,1] (0 random, 1 identical)."""
    Z = np.asarray(Z, float); M, d = Z.shape
    if M < 2:
        return np.nan
    pf = Z.mean(0)
    kbar = pf.sum()
    num = (M / (M - 1.0)) * np.mean(pf * (1 - pf))
    den = (kbar / d) * (1 - kbar / d)
    return float(1 - num / den) if den > 0 else np.nan


def mean_jaccard(sets):
    js = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            u = len(a | b)
            js.append(len(a & b) / u if u else np.nan)
    return float(np.nanmean(js)) if js else np.nan


def fold_selections(X, y, block):
    """her block-pair outer folds -> list of selected-index sets + binary matrix (folds x p)."""
    easy_b = np.sort(np.unique(block[y == 0])); hard_b = np.sort(np.unique(block[y == 1]))
    n_iter = min(len(easy_b), len(hard_b))
    sets, rows = [], []
    for i in range(n_iter):
        te = np.isin(block, [easy_b[i], hard_b[i]]); tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        Xt = np.nan_to_num(StandardScaler().fit_transform(X[tr]))
        idx = SCV._feature_select(Xt, y[tr])
        sets.append(set(idx.tolist()))
        z = np.zeros(X.shape[1]); z[idx] = 1; rows.append(z)
    return sets, (np.array(rows) if rows else np.zeros((0, X.shape[1])))


def load_sveta(fif, label, trials_valid, timesmp, ch, eeg2d, fs):
    cache = MATS / f"{label}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], list(d["names"])
    X, names = SF.extract_all(eeg2d, fs, timesmp, ch)
    np.savez_compressed(cache, X=X, names=np.array(names, dtype=object))
    return X, names


def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task); label = E.make_file_label(subject, session, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    fs = float(raw.info["sfreq"]); ch = raw.ch_names
    data = raw.get_data() * 1e6; data = data - data.mean(0, keepdims=True); eeg2d = data.T
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    tdf = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw),
                              subject, session, task, stem)
    timesmp = tdf["window_start_sample"].to_numpy(float)
    valid = tdf["valid_window"].to_numpy(bool); block = tdf["block"].to_numpy(int)
    y = tdf["y"].to_numpy(int)
    Xs, sveta_names = load_sveta(fif, label, valid, timesmp, ch, eeg2d, fs)

    ue = pd.read_csv(EEG_DIR / f"{label}_eeg.csv")
    user_names = [c for c in ue.columns if c not in META]
    Xu = ue[user_names].to_numpy(float)
    n = min(len(tdf), len(Xs), len(Xu))
    m = valid[:n] & (np.isfinite(Xs[:n]).any(1)) & (np.isfinite(Xu[:n]).any(1))
    if m.sum() < 8 or len(np.unique(y[:n][m])) < 2:
        return None
    out = {"label": label, "task": task}
    for tag, X, names in (("user", Xu[:n][m], user_names), ("sveta", Xs[:n][m], sveta_names)):
        sets, Z = fold_selections(X, y[:n][m], block[:n][m])
        out[f"{tag}_nogueira"] = nogueira(Z)
        out[f"{tag}_jaccard"] = mean_jaccard(sets)
        out[f"{tag}_meanK"] = float(Z.sum(1).mean()) if len(Z) else np.nan
        out[f"{tag}_names"] = names
        out[f"{tag}_Z"] = Z
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "nback"
    fifs = sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    if mode == "nback":
        fifs = [f for f in fifs if "task-nback" in f.name]
    elif mode == "smoke":
        fifs = [f for f in fifs if "task-nback" in f.name][:2]
    print(f"[{mode}] {len(fifs)} recordings")

    recs = []
    user_counts = {}; sveta_counts = {}; user_folds = 0; sveta_folds = 0
    for i, fif in enumerate(fifs, 1):
        try:
            r = process(fif)
        except Exception as exc:
            print(f"  WARN {fif.name}: {exc}"); continue
        if r is None:
            continue
        recs.append({k: r[k] for k in r if not k.endswith("_Z") and not k.endswith("_names")})
        # accumulate global selection frequency
        for tag, counts in (("user", user_counts), ("sveta", sveta_counts)):
            Z = r[f"{tag}_Z"]; names = r[f"{tag}_names"]
            if len(Z):
                for j, c in enumerate(Z.sum(0)):
                    counts[names[j]] = counts.get(names[j], 0) + int(c)
                if tag == "user":
                    user_folds += len(Z)
                else:
                    sveta_folds += len(Z)
        print(f"  {r['label']}: user nog={r['user_nogueira']:.3f} jac={r['user_jaccard']:.3f} | "
              f"sveta nog={r['sveta_nogueira']:.3f} jac={r['sveta_jaccard']:.3f}")
        pd.DataFrame(recs).to_csv(HERE / "_stability_rows.csv", index=False)

    df = pd.DataFrame(recs)
    summ = {"n_recordings": len(df)}
    for tag in ("user", "sveta"):
        summ[tag] = {"nogueira_mean": round(float(df[f"{tag}_nogueira"].mean()), 3),
                     "jaccard_mean": round(float(df[f"{tag}_jaccard"].mean()), 3),
                     "meanK": round(float(df[f"{tag}_meanK"].mean()), 1)}
    def top(counts, folds, k=15):
        s = sorted(counts.items(), key=lambda kv: -kv[1])[:k]
        return [(name, round(c / max(folds, 1), 3)) for name, c in s]
    summ["user_top_features"] = top(user_counts, user_folds)
    summ["sveta_top_features"] = top(sveta_counts, sveta_folds)
    (HERE / "_stability_results.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("\n=== FEATURE-SELECTION STABILITY (her LASSO across block-pair folds) ===")
    print(json.dumps({k: summ[k] for k in ("n_recordings", "user", "sveta")}, indent=2))
    print("\nYOUR most-selected features (fraction of folds):")
    for nm, fr in summ["user_top_features"]:
        print(f"   {fr:.2f}  {nm}")
    print("\nHER most-selected features (fraction of folds):")
    for nm, fr in summ["sveta_top_features"]:
        print(f"   {fr:.2f}  {nm}")


if __name__ == "__main__":
    main()
