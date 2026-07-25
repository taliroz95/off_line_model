"""p3b_vs_tonic_nback.py  (NON-DESTRUCTIVE)
Single-feature decoding of Easy vs High for N-BACK, comparing the target-locked centro-parietal P3b
(the P300b we found) against the 5 tonic workload EEG features, at BLOCK level.

Per n-back recording (both sessions): each block -> one sample.
  * P3b_target : mean centro-parietal (Pz/CPz/CP1/CP2/P1/P2) 300-500 ms amplitude (baseline -200..0),
                 averaged over the block's TARGET trials (keypress matches). P3b_all = all trials.
  * 5 tonic   : block-mean of workload_frontal_theta_power / posterior_alpha_power / low_beta_power /
                theta_alpha_ratio / engagement_index (from features_eeg_10072026, dB vs rest).
Each feature is fed ALONE to a linear SVM; within-recording block-CV balanced accuracy (StratifiedKFold on
the 8 blocks), averaged over recordings. Also reports within-recording AUC and Cohen's dz (High-Easy).
-> _p3b_vs_tonic_nback.csv + printed ranked table.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_10072026 as E

mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
BEH = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\results only")
EEG_FEAT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica\features_eeg_10072026")
DS = 300
TMIN, TMAX = 0.2, 0.8            # epoch -200..+800 ms
REGION = ["Pz", "CPz", "CP1", "CP2", "P1", "P2"]
P3B_LO, P3B_HI = 300, 500        # ms
TPB = 40                          # n-back trials per block
COND = {"back_0": 0, "back_2": 1}
TONIC = ["workload_frontal_theta_power", "workload_posterior_alpha_power", "workload_low_beta_power",
         "workload_theta_alpha_ratio", "workload_engagement_index"]


def match_region(chs):
    low = {c.lower(): c for c in chs}
    return [low[r.lower()] for r in REGION if r.lower() in low]


def per_block_p3b(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    if task != "nback":
        return None
    num = E.subject_number(subject); sl = session.replace("ses-", "")
    bfs = sorted((BEH / sl).glob(f"subj_{num:03d}{sl}_nback_*.xlsx"))
    if not bfs:
        return None
    b = pd.read_excel(bfs[0])
    b = b[b["phase"].astype(str).str.upper() == "TEST"].reset_index(drop=True)
    is_target = (b["correct_response"].astype(str) == "keypress").to_numpy()

    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"]); chs = raw.ch_names
    data = raw.get_data() * 1e6
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), E.get_task_design(subject, task), stem)
    n = min(len(stim), len(is_target)); stim = stim[:n]; is_target = is_target[:n]
    pre, post = int(round(TMIN * fs)), int(round(TMAX * fs))
    times = (np.arange(-pre, post) / fs) * 1000.0
    p3bwin = (times >= P3B_LO) & (times <= P3B_HI)
    idx = [chs.index(c) for c in match_region(chs)]
    if not idx:
        return None

    rows = {}  # block -> {"tgt": [amp...], "all": [amp...]}
    for i, (s, tg) in enumerate(zip(stim, is_target)):
        a, z = s - pre, s + post
        if a < 0 or z > data.shape[1]:
            continue
        seg = data[idx, a:z]
        seg = seg - seg[:, :pre].mean(axis=1, keepdims=True)     # baseline -200..0
        amp = float(seg.mean(0)[p3bwin].mean())                  # region-mean, P3b window
        blk = i // TPB + 1
        rows.setdefault(blk, {"tgt": [], "all": []})
        rows[blk]["all"].append(amp)
        if tg:
            rows[blk]["tgt"].append(amp)
    label = E.make_file_label(subject, session, task)
    out = []
    for blk, d in rows.items():
        out.append({"rec": f"{num:02d}{sl}", "label": label, "block": blk,
                    "P3b_target": float(np.mean(d["tgt"])) if len(d["tgt"]) >= 3 else np.nan,
                    "P3b_all": float(np.mean(d["all"])) if len(d["all"]) >= 3 else np.nan})
    return pd.DataFrame(out)


def block_table():
    recs = []
    fifs = [f for f in sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
            if "task-nback" in f.name]
    for i, fif in enumerate(fifs, 1):
        p = per_block_p3b(fif)
        if p is None:
            continue
        lab = p["label"].iloc[0]
        fcsv = EEG_FEAT / f"{lab}_eeg.csv"
        if not fcsv.exists():
            continue
        e = pd.read_csv(fcsv)
        agg = e.groupby("block").agg({**{t: "mean" for t in TONIC}, "y": "first"}).reset_index()
        m = p.merge(agg, on="block", how="inner")
        recs.append(m)
        print(f"[{i}/{len(fifs)}] {lab}: {len(m)} blocks")
    return pd.concat(recs, ignore_index=True)


def decode_within(df, feat):
    """Within-recording single-feature block-CV balanced acc + AUC + Cohen's dz, averaged over recordings."""
    accs, aucs, ds = [], [], []
    for rec, g in df.groupby("rec"):
        g = g.dropna(subset=[feat, "y"])
        y = g["y"].to_numpy(int); x = g[feat].to_numpy(float)[:, None]
        if len(np.unique(y)) < 2 or len(y) < 4:
            continue
        # AUC (directional) + effect size
        try:
            auc = roc_auc_score(y, x[:, 0]); aucs.append(max(auc, 1 - auc))
        except Exception:
            pass
        e, h = x[y == 0, 0], x[y == 1, 0]
        sd = np.sqrt((e.var(ddof=1) + h.var(ddof=1)) / 2) if len(e) > 1 and len(h) > 1 else np.nan
        if sd and np.isfinite(sd) and sd > 0:
            ds.append((h.mean() - e.mean()) / sd)
        # within-recording block-CV single-feature SVM
        nsp = min(4, int((y == 0).sum()), int((y == 1).sum()))
        if nsp < 2:
            continue
        skf = StratifiedKFold(n_splits=nsp, shuffle=True, random_state=0)
        fold = []
        for tr, te in skf.split(x, y):
            if len(np.unique(y[tr])) < 2:
                continue
            sc = StandardScaler().fit(x[tr])
            clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=0)
            clf.fit(sc.transform(x[tr]), y[tr])
            fold.append(balanced_accuracy_score(y[te], clf.predict(sc.transform(x[te]))))
        if fold:
            accs.append(np.mean(fold))
    return (round(float(np.mean(accs)), 3) if accs else np.nan,
            round(float(np.mean(aucs)), 3) if aucs else np.nan,
            round(float(np.mean(ds)), 3) if ds else np.nan, len(accs))


def main():
    df = block_table()
    df.to_csv(HERE / "_p3b_vs_tonic_nback.csv", index=False)
    feats = ["P3b_target", "P3b_all"] + TONIC
    print(f"\n{'='*74}\nN-BACK single-feature block-level decoding (within-recording), Easy vs High\n{'='*74}")
    print(f"{'feature':32} {'SVM bal.acc':>11} {'AUC':>6} {'Cohen dz':>9} {'nRec':>5}")
    rows = []
    for f in feats:
        acc, auc, dz, nr = decode_within(df, f)
        rows.append((f, acc, auc, dz, nr))
    for f, acc, auc, dz, nr in sorted(rows, key=lambda r: (-(r[1] if r[1] == r[1] else 0))):
        nm = f.replace("workload_", "").replace("_power", "")
        print(f"{nm:32} {acc:>11} {auc:>6} {dz:>9} {nr:>5}")
    print(f"\nblocks total: {len(df)}  recordings: {df['rec'].nunique()}")
    print("saved _p3b_vs_tonic_nback.csv")


if __name__ == "__main__":
    main()
