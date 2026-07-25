"""physio_isolated_vs_whole.py  (NON-DESTRUCTIVE)
Compare two ways of computing per-8s-window physiology features:
  A) WHOLE-RECORDING -> SLICE  (the current pipeline): detect/decompose once over the whole recording,
     then read off / count events inside each window.
  B) ISOLATED 8 s (the ChatGPT-prompt approach): re-run neurokit detection/decomposition inside each
     isolated 8 s window only.
Focused on the features that depend on detection/decomposition: HRV, HR, SCR count, phasic AUC, resp rate,
blink count. Windows = block-tiled non-overlapping 8 s (reused from _winsweep_10072026 w8). Then runs the
WITHIN-RECORDING Easy/High decode (physio-only, first-half blocks train / second-half test, LinearSVC,
balanced acc) under BOTH feature sets, for ALL recordings. -> _physio_isolated_vs_whole/ (csv + figures)."""
import glob
import os
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import neurokit2 as nk
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
FIFROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_15072026")
WIN = HERE / "_winsweep_10072026"          # reuse w8 window definitions (t_start, block, y)
OUT = HERE / "_physio_isolated_vs_whole"; OUT.mkdir(exist_ok=True)
WSEC = 8.0
FEATS = ["ecg_mean_HR", "ecg_std_HR", "ecg_HRV_RMSSD", "ecg_HRV_pNN50",
         "gsr_SCR_count", "gsr_phasic_AUC", "resp_rate_per_min", "resp_rate_std"]   # EOG excluded per user
TASK_DISPLAY = {"colors": "color", "nback": "nback", "rotation": "rotation", "switch": "switch"}


def _c(raw, name):
    return np.asarray(raw.get_data(picks=[name]).squeeze(), float) if name in raw.ch_names else None


def hrv_from_rr(rr):
    rr = rr[(rr > 0) & np.isfinite(rr)]
    f = {k: np.nan for k in ("ecg_mean_HR", "ecg_std_HR", "ecg_HRV_RMSSD", "ecg_HRV_pNN50")}
    if rr.size:
        hr = 60.0 / rr
        f["ecg_mean_HR"] = float(np.mean(hr)); f["ecg_std_HR"] = float(np.std(hr))
        if rr.size > 1:
            dd = np.diff(rr * 1000.0)
            f["ecg_HRV_RMSSD"] = float(np.sqrt(np.mean(dd ** 2)))
            f["ecg_HRV_pNN50"] = float(100.0 * np.mean(np.abs(dd) > 50.0))
    return f


def feat_row_whole(W, s, e, fs):
    f = {}
    rp = W["rpeaks"]; w = rp[(rp >= s) & (rp < e)]
    f.update(hrv_from_rr(np.diff(w) / fs))
    sp = W["scr"]; f["gsr_SCR_count"] = int(((sp >= s) & (sp < e)).sum())
    ph = W["phasic"][s:e]; f["gsr_phasic_AUC"] = float(np.trapezoid(np.clip(ph, 0, None), dx=1.0 / fs)) if ph.size else np.nan
    seg = W["rate"][s:e]; f["resp_rate_per_min"] = float(np.nanmean(seg)) if seg.size else np.nan
    f["resp_rate_std"] = float(np.nanstd(seg)) if seg.size else np.nan
    return f


def feat_row_isolated(sig, s, e, fs):
    f = {k: np.nan for k in FEATS}
    ecg = sig["ecg"][s:e]
    try:
        _, info = nk.ecg_peaks(ecg, sampling_rate=fs, correct_artifacts=True)
        pk = np.asarray(info.get("ECG_R_Peaks", []), int)
        f.update(hrv_from_rr(np.diff(pk) / fs))
    except Exception:
        pass
    eda = sig["eda"][s:e]
    try:
        ph = nk.eda_phasic(eda, sampling_rate=fs)["EDA_Phasic"].to_numpy()
        f["gsr_phasic_AUC"] = float(np.trapezoid(np.clip(ph, 0, None), dx=1.0 / fs))
        try:
            _, pinfo = nk.eda_peaks(ph, sampling_rate=fs)
            f["gsr_SCR_count"] = int(len(pinfo.get("SCR_Peaks", [])))
        except Exception:
            f["gsr_SCR_count"] = 0
    except Exception:
        pass
    rsp = sig["rsp"][s:e]
    try:
        s2, _ = nk.rsp_process(rsp, sampling_rate=fs)
        r = s2["RSP_Rate"].to_numpy()
        f["resp_rate_per_min"] = float(np.nanmean(r)); f["resp_rate_std"] = float(np.nanstd(r))
    except Exception:
        pass
    return f


def within_decode(df, cols):
    """first-half blocks train / second-half test, LinearSVC, balanced acc (physio-only)."""
    blks = sorted(df["block"].unique())
    if len(blks) < 4:
        return np.nan
    half = blks[:len(blks) // 2]
    tr = df[df["block"].isin(half)]; te = df[~df["block"].isin(half)]
    if tr["y"].nunique() < 2 or te["y"].nunique() < 2:
        return np.nan
    Xtr = tr[cols].to_numpy(float); Xte = te[cols].to_numpy(float)
    mu = np.nanmean(Xtr, 0); mu = np.where(np.isfinite(mu), mu, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, mu); Xte = np.where(np.isfinite(Xte), Xte, mu)
    sc = StandardScaler().fit(Xtr)
    clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0)
    clf.fit(sc.transform(Xtr), tr["y"].to_numpy(int))
    return balanced_accuracy_score(te["y"].to_numpy(int), clf.predict(sc.transform(Xte)))


def process(label):
    m = re.match(r"([a-z]+)_(\d+)([ab])", label)
    disp = {v: k for k, v in TASK_DISPLAY.items()}
    task_bids = {"color": "color", "nback": "nback", "rotation": "rotation", "switch": "switch"}[TASK_DISPLAY[m.group(1)]]
    sub = f"sub-{int(m.group(2)):03d}"; ses = f"ses-{m.group(3)}"
    fifs = glob.glob(str(FIFROOT / sub / ses / "eeg" / f"*task-{task_bids}*_desc-preprocessed_eeg.fif"))
    wcsv = WIN / f"{label}_w8.csv"
    if not fifs or not wcsv.exists():
        return None
    raw = mne.io.read_raw_fif(fifs[0], preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"]); n = int(raw.n_times)
    wdf = pd.read_csv(wcsv)
    wins = [(int(round(t * fs)), min(int(round(t * fs)) + int(round(WSEC * fs)), n), int(b), int(y))
            for t, b, y in zip(wdf["t_start"], wdf["block"], wdf["y"])]
    sig = {"ecg": _c(raw, "ECG_clean"), "eda": _c(raw, "EDA_clean"), "rsp": _c(raw, "RSP_clean")}
    if any(v is None for v in sig.values()):
        return None
    # ---- method A whole-recording detections ----
    _, info = nk.ecg_peaks(sig["ecg"], sampling_rate=fs, correct_artifacts=True)
    rpeaks = np.asarray(info.get("ECG_R_Peaks", []), int)
    phasic = _c(raw, "EDA_phasic")
    try:
        _, pinfo = nk.eda_peaks(phasic, sampling_rate=fs); scr = np.asarray(pinfo.get("SCR_Peaks", []), int)
    except Exception:
        scr = np.array([], int)
    rate = _c(raw, "RSP_rate")
    W = {"rpeaks": rpeaks, "scr": scr, "phasic": phasic, "rate": rate}
    rowsA, rowsB = [], []
    for s, e, b, y in wins:
        rowsA.append({"block": b, "y": y, **feat_row_whole(W, s, e, fs)})
        rowsB.append({"block": b, "y": y, **feat_row_isolated(sig, s, e, fs)})
    A = pd.DataFrame(rowsA); B = pd.DataFrame(rowsB)
    accA = within_decode(A, FEATS); accB = within_decode(B, FEATS)
    return {"label": label, "task": TASK_DISPLAY[m.group(1)], "A": A, "B": B, "accA": accA, "accB": accB}


def main():
    labels = sorted(p.name[:-len("_w8.csv")] for p in WIN.glob("*_w8.csv"))
    allA, allB, accrows = [], [], []
    for i, lab in enumerate(labels, 1):
        r = process(lab)
        if r is None:
            print(f"[{i}/{len(labels)}] {lab} skip"); continue
        r["A"]["label"] = lab; r["B"]["label"] = lab
        allA.append(r["A"]); allB.append(r["B"])
        accrows.append({"label": lab, "task": r["task"], "acc_whole": r["accA"], "acc_isolated": r["accB"]})
        print(f"[{i}/{len(labels)}] {lab}: within-acc whole={r['accA']:.3f} isolated={r['accB']:.3f}")
    A = pd.concat(allA, ignore_index=True); B = pd.concat(allB, ignore_index=True)
    acc = pd.DataFrame(accrows); acc.to_csv(OUT / "within_decode_whole_vs_isolated.csv", index=False)

    # feature-level degradation
    frows = []
    for f in FEATS:
        a = A[f].to_numpy(float); b = B[f].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        corr = float(np.corrcoef(a[both], b[both])[0, 1]) if both.sum() > 2 and np.std(a[both]) > 0 and np.std(b[both]) > 0 else np.nan
        frows.append({"feature": f, "nan_pct_whole": round(100 * np.mean(~np.isfinite(a)), 1),
                      "nan_pct_isolated": round(100 * np.mean(~np.isfinite(b)), 1),
                      "corr_whole_vs_isolated": round(corr, 3) if corr == corr else np.nan,
                      "mean_whole": round(float(np.nanmean(a)), 3), "mean_isolated": round(float(np.nanmean(b)), 3)})
    fdf = pd.DataFrame(frows); fdf.to_csv(OUT / "feature_degradation.csv", index=False)
    print("\n=== FEATURE DEGRADATION (whole -> slice  vs  isolated 8s) ===")
    print(fdf.to_string(index=False))
    print("\n=== WITHIN-RECORDING physio decode (mean balanced acc) ===")
    print(acc.groupby("task")[["acc_whole", "acc_isolated"]].mean().round(3))
    print("OVERALL:", acc[["acc_whole", "acc_isolated"]].mean().round(3).to_dict())

    # ---- figures ----
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    # (1) within-recording decode acc per task
    g = acc.groupby("task")[["acc_whole", "acc_isolated"]].mean().reindex(["color", "nback", "rotation", "switch"])
    x = np.arange(len(g)); w = 0.38
    ax[0].bar(x - w / 2, g["acc_whole"], w, label="whole-recording -> slice (current)", color="#4C72B0")
    ax[0].bar(x + w / 2, g["acc_isolated"], w, label="isolated 8 s (prompt)", color="#C44E52")
    ax[0].axhline(0.5, color="k", ls=":", lw=1); ax[0].set_xticks(x); ax[0].set_xticklabels(g.index)
    ax[0].set_ylabel("within-recording balanced acc (physio-only)"); ax[0].set_ylim(0.45, 0.65)
    ax[0].set_title("Within-recording Easy/High decode (physio-only), per task"); ax[0].legend(fontsize=9)
    for xi, (a, b) in enumerate(zip(g["acc_whole"], g["acc_isolated"])):
        ax[0].text(xi - w / 2, a + .003, f"{a:.3f}", ha="center", fontsize=8)
        ax[0].text(xi + w / 2, b + .003, f"{b:.3f}", ha="center", fontsize=8)
    # (2) feature NaN rates
    y = np.arange(len(FEATS))
    ax[1].barh(y - 0.2, fdf["nan_pct_whole"], 0.4, label="whole", color="#4C72B0")
    ax[1].barh(y + 0.2, fdf["nan_pct_isolated"], 0.4, label="isolated 8 s", color="#C44E52")
    ax[1].set_yticks(y); ax[1].set_yticklabels(FEATS, fontsize=8); ax[1].invert_yaxis()
    ax[1].set_xlabel("% undefined (NaN) windows"); ax[1].set_title("Feature undefined-rate: whole vs isolated 8 s")
    ax[1].legend(fontsize=9)
    for yi, (a, b, c) in enumerate(zip(fdf["nan_pct_whole"], fdf["nan_pct_isolated"], fdf["corr_whole_vs_isolated"])):
        ax[1].text(max(a, b) + 1, yi, f"r={c}", va="center", fontsize=7, color="0.3")
    fig.suptitle("Physiology per-8s features: whole-recording->slice (current) vs isolated-8s (prompt)  -  all 96 recordings",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(OUT / "whole_vs_isolated_summary.png", dpi=150); plt.close(fig)
    print(f"\nsaved to {OUT.name}/")


if __name__ == "__main__":
    main()
