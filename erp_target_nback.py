"""erp_target_nback.py

Target-locked n-back ERP. Splits test stimuli into TARGET (a match, response required -> behaviour
col correct_response == 'keypress') vs NON-TARGET, crossed with load (condition back_0 = Easy / back_2
= High), and averages the stimulus-locked epoch (-200..+800 ms, baseline -200..0) over the
centro-parietal P300 region (Pz/CPz/CP1/CP2/P1/P2). Group = per-subject mean then across-subject mean
with BETWEEN-SUBJECT SEM. Windowed Wilcoxon (P3b 300-500 ms, late 500-800 ms) tests whether the classic
target-P3b LOAD effect (reduced/delayed under High) exists - the one the all-stimulus ERP would wash out.

Behaviour TEST-phase trials align 1:1, in order, with the EEG test stimuli. Both sessions used.
NON-DESTRUCTIVE. Usage: python erp_target_nback.py [smoke|all]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

mne.set_log_level("ERROR")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
BEH = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\results only")
DS = 300
TMIN, TMAX = 0.2, 0.8
REGION = ["Pz", "CPz", "CP1", "CP2", "P1", "P2"]
COND = {"back_0": "Easy", "back_2": "High"}


def beh_file(subject, sess_letter):
    num = E.subject_number(subject)
    hits = sorted((BEH / sess_letter).glob(f"subj_{num:03d}{sess_letter}_nback_*.xlsx"))
    return hits[0] if hits else None


def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    if task != "nback":
        return None
    sess_letter = session.replace("ses-", "")
    bf = beh_file(subject, sess_letter)
    if bf is None:
        print(f"  no behaviour for {subject} {session}"); return None
    b = pd.read_excel(bf)
    b = b[b["phase"].astype(str).str.upper() == "TEST"].reset_index(drop=True)
    is_target = (b["correct_response"].astype(str) == "keypress").to_numpy()
    cond = b["condition"].astype(str).to_numpy()

    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if float(raw.info["sfreq"]) > DS:
        raw.resample(DS, verbose="ERROR")
    fs = float(raw.info["sfreq"]); chs = raw.ch_names
    data = raw.get_data() * 1e6
    design = E.get_task_design(subject, task)
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    n = min(len(stim), len(b))
    if abs(len(stim) - len(b)) > 5:
        print(f"  {stem}: EEG stimuli {len(stim)} vs behaviour TEST {len(b)} (aligning to {n})")
    stim = stim[:n]; is_target = is_target[:n]; cond = cond[:n]
    pre, post = int(round(TMIN * fs)), int(round(TMAX * fs))
    times = np.arange(-pre, post) / fs
    idx = [chs.index(c) for c in E._match_channels_case_insensitive(chs, REGION)]

    ep = {}  # (cond, target) -> list of region waveforms
    for s, tg, cd in zip(stim, is_target, cond):
        if cd not in COND:
            continue
        a, z = s - pre, s + post
        if a < 0 or z > data.shape[1]:
            continue
        seg = data[idx, a:z]
        seg = seg - seg[:, :pre].mean(axis=1, keepdims=True)
        ep.setdefault((COND[cd], bool(tg)), []).append(seg.mean(0))
    out = {k: np.mean(v, axis=0) for k, v in ep.items() if len(v) >= 3}
    counts = {k: len(v) for k, v in ep.items()}
    return out, times, subject, counts


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    fifs = [f for f in sorted(E.PREPROCESSED_ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
            if "task-nback" in f.name]
    if mode == "smoke":
        fifs = fifs[:2]
    print(f"[{mode}] {len(fifs)} n-back recordings")
    acc = {}; times = None; allcounts = {}
    for fif in fifs:
        r = process(fif)
        if r is None:
            continue
        out, times, subj, counts = r
        for k, w in out.items():
            acc.setdefault((subj,) + k, []).append(w)
        for k, c in counts.items():
            allcounts[k] = allcounts.get(k, 0) + c
    subj_mean = {k: np.mean(v, axis=0) for k, v in acc.items()}
    print("total epochs by (cond,target):", allcounts)
    if mode == "smoke":
        print("smoke ok; keys:", sorted(set((k[1], k[2]) for k in subj_mean))); return

    def grp(cond, target):
        subs = [subj_mean[k] for k in subj_mean if k[1] == cond and k[2] == target]
        if len(subs) < 2:
            return None
        M = np.vstack(subs)
        return M.mean(0), M.std(0, ddof=1) / np.sqrt(len(subs)), len(subs), M

    def win(cond, target, lo, hi):
        g = grp(cond, target)
        if g is None:
            return None
        m = (times * 1000 >= lo) & (times * 1000 <= hi)
        return g[3][:, m].mean(1)

    # stats: target-P3b Easy vs High, and non-target Easy vs High
    print("\nWindowed centro-parietal amplitude, Easy vs High (Wilcoxon across subjects):")
    for target, tlab in ((True, "TARGET"), (False, "non-target")):
        for lab, lo, hi in (("P3b 300-500", 300, 500), ("late 500-800", 500, 800)):
            e = win("Easy", target, lo, hi); h = win("High", target, lo, hi)
            if e is None or h is None:
                continue
            nn = min(len(e), len(h)); diff = h[:nn] - e[:nn]
            p = wilcoxon(diff)[1] if np.any(diff) else 1.0
            print(f"  {tlab:10} {lab:13} Easy {e.mean():+.2f} / High {h.mean():+.2f} / "
                  f"d {diff.mean():+.2f} (p={p:.3f}, {int((diff>0).sum())}/{nn} up)")

    # figure: 2 panels (Target, Non-target), Easy vs High
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, target, tlab in ((axes[0], True, "TARGET (match)"), (axes[1], False, "NON-target")):
        for cond, col in (("Easy", "#2C6FB5"), ("High", "#E07B2A")):
            g = grp(cond, target)
            if g is None:
                continue
            m, sem, ns, _ = g
            ax.plot(times * 1000, m, color=col, lw=2, label=f"{cond} (n={ns})")
            ax.fill_between(times * 1000, m - sem, m + sem, color=col, alpha=0.25, lw=0)
        ax.axvline(0, color="0.5", lw=0.8); ax.axhline(0, color="0.5", lw=0.6)
        ax.axvspan(300, 500, color="0.85", alpha=0.4, zorder=0)
        ax.set_title(f"n-back {tlab} - centro-parietal", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time from stimulus (ms)"); ax.grid(alpha=0.2); ax.legend(fontsize=9)
    axes[0].set_ylabel("Amplitude (uV)")
    fig.suptitle("Target-locked n-back ERP: does the P3b differ by load? (shaded band = P3b 300-500 ms; "
                 "ribbons = +/-1 between-subject SEM)", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(HERE / "_erp_target_nback.png", dpi=180)
    print("\nsaved _erp_target_nback.png")


if __name__ == "__main__":
    main()
