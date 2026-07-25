"""window_validity_audit.py  (READ-ONLY AUDIT; creates NO features, edits NO pipeline files)
Using the existing preprocessing_15072026 FIFs + their stimulus/boundary annotations, reconstruct the
task windows EXACTLY as extract_*_15072026.build_trial_table does, then compare two validity rules:
  current  : duration >= 1 s   (MIN_FEATURE_WINDOW_SEC = 1.0)
  proposed : duration == 8 s within one-sample tolerance
For every recording x block: counts, % retained, excluded trial positions, excluded durations, and the
truncation cause (task-block boundary [BAD boundary] / EDGE boundary / end of recording / other).
Group summaries + chi-square tests (easy vs hard, early vs late blocks, tasks, session A vs B).
-> _window_validity_audit_20072026/ (per_window_audit.csv, per_block_summary.csv, summary.txt). NON-DESTRUCTIVE."""
import sys
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from scipy.stats import chi2_contingency

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_15072026 as E     # read-only import: window/design helpers (no __main__ run)

mne.set_log_level("ERROR")
ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_15072026")
OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_window_validity_audit_20072026"); OUT.mkdir(exist_ok=True)
DESIRED_SEC = 8.0
MIN_SEC = 1.0


def boundary_desc_map(raw):
    m = {}
    first = raw.first_samp
    for onset, desc in zip(raw.annotations.onset, raw.annotations.description):
        dl = str(desc).strip().lower()
        if ("boundary" in dl) or dl.startswith("bad") or dl.startswith("edge"):
            samp = int(raw.time_as_index(onset, use_rounding=True)) - first
            m.setdefault(samp, set()).add(str(desc))
    return m


def classify_boundary(bmap, sample):
    descs = set()
    for s in range(sample - 3, sample + 4):
        descs |= bmap.get(s, set())
    dl = " ".join(descs).lower()
    if "bad boundary" in dl:
        return "task_block_boundary(BAD boundary)", " | ".join(sorted(descs))
    if "edge" in dl:
        return "EDGE_boundary", " | ".join(sorted(descs))
    if descs:
        return "other_annotation", " | ".join(sorted(descs))
    return "unknown_boundary", ""


def audit_recording(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=False, verbose="ERROR")
    fs = float(raw.info["sfreq"]); n_times = int(raw.n_times)
    desired = int(round(DESIRED_SEC * fs)); min_len = int(round(MIN_SEC * fs))
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    bsamp = np.asarray(E.get_boundary_samples(raw), int)
    bmap = boundary_desc_map(raw)
    tpb = int(design["trials_per_block"]); order = list(design["block_order"])
    rows = []
    for trial_zero, start in enumerate(stim):
        start = int(start)
        block = trial_zero // tpb + 1
        trial_in_block = trial_zero % tpb + 1
        cond = order[block - 1]; y = 0 if cond == E.EASY else 1
        nb = bsamp[bsamp > start]
        nb0 = int(nb[0]) if nb.size else None
        natural = start + desired
        end = min(natural, nb0 if nb0 is not None else n_times, n_times)
        dur = end - start
        full8 = abs(dur - desired) <= 1
        cur_valid = dur >= min_len
        if full8:
            cause, cdesc = "full_8s", ""
        elif nb0 is not None and end == nb0 and nb0 < natural:
            cause, cdesc = classify_boundary(bmap, nb0)
        elif end == n_times and n_times < natural:
            cause, cdesc = "end_of_recording", ""
        else:
            cause, cdesc = "other", ""
        rows.append(dict(subject=subject, session=session, task=task, block=block,
                         trial_in_block=trial_in_block, condition=cond, y=y,
                         start=start, end=end, duration_sec=round(dur / fs, 3),
                         current_valid=cur_valid, full_8s=full8,
                         excluded_by_exact=(cur_valid and not full8), cause=cause, cause_desc=cdesc))
    return pd.DataFrame(rows)


def prop_test(df, group_col, name, txt):
    d = df[df["current_valid"]].copy()
    d["status"] = np.where(~d["full_8s"], "excluded", "retained")
    tab = pd.crosstab(d[group_col], d["status"])
    for c in ("retained", "excluded"):
        if c not in tab.columns:
            tab[c] = 0
    tab = tab[["retained", "excluded"]]
    tot = tab.sum(axis=1); pct = (tab["excluded"] / tot * 100).round(1)
    txt.append(f"\n[{name}] proportion of current-valid windows EXCLUDED by exact-8s rule:")
    for g in tab.index:
        txt.append(f"    {str(g):12} excluded {int(tab.loc[g, 'excluded']):5d}/{int(tot.loc[g]):5d} = {pct.loc[g]:5.1f}%")
    try:
        chi2, p, _, _ = chi2_contingency(tab.values)
        txt.append(f"    chi-square: chi2={chi2:.1f}  p={p:.2e}  -> "
                   f"{'DIFFERENT proportions across groups' if p < 0.05 else 'no significant difference'}")
    except Exception as e:
        txt.append(f"    chi-square failed: {e}")


def main():
    fifs = sorted(ROOT.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"{len(fifs)} recordings")
    allw = []
    for i, f in enumerate(fifs, 1):
        try:
            allw.append(audit_recording(f))
        except Exception as e:
            print(f"[{i}] {f.name} FAILED: {e}")
    W = pd.concat(allw, ignore_index=True)
    W.to_csv(OUT / "per_window_audit.csv", index=False)

    # per-recording x block summary
    def agg(g):
        cur = g["current_valid"].sum(); full = g["full_8s"].sum()
        exc = g[g["excluded_by_exact"]]
        return pd.Series({
            "condition": g["condition"].iloc[0], "y": g["y"].iloc[0],
            "n_stimuli": len(g), "current_valid_ge1s": int(cur), "full_8s": int(full),
            "excluded_by_exact": int(len(exc)),
            "pct_retained_of_current": round(100 * full / cur, 1) if cur else np.nan,
            "excluded_trial_positions": ",".join(map(str, sorted(exc["trial_in_block"].tolist()))),
            "excluded_durations_sec": ",".join(map(lambda x: f"{x:.2f}", exc["duration_sec"].tolist())),
            "causes": ",".join(sorted(set(exc["cause"].tolist())))})
    B = (W.groupby(["subject", "session", "task", "block"]).apply(agg).reset_index())
    B.to_csv(OUT / "per_block_summary.csv", index=False)

    # ---- text summary ----
    txt = []
    tot_cur = int(W["current_valid"].sum()); tot_full = int(W["full_8s"].sum())
    tot_exc = int(W["excluded_by_exact"].sum())
    txt.append("WINDOW VALIDITY AUDIT  (current >=1s  vs  proposed ==8s)")
    txt.append(f"recordings: {W[['subject','session','task']].drop_duplicates().shape[0]}   "
               f"total stimulus windows: {len(W)}")
    txt.append(f"current-valid (>=1s): {tot_cur}   full-8s: {tot_full}   "
               f"EXCLUDED by exact-8s rule: {tot_exc}  ({100*tot_exc/tot_cur:.1f}% of current-valid)")
    txt.append("\n--- excluded-window truncation causes ---")
    for cause, c in W[W["excluded_by_exact"]]["cause"].value_counts().items():
        txt.append(f"    {cause:38} {c}")
    txt.append("\n--- % of current-valid EXCLUDED, by TASK ---")
    for task, g in W.groupby("task"):
        cur = g["current_valid"].sum(); exc = (g["current_valid"] & ~g["full_8s"]).sum()
        txt.append(f"    {task:9} {int(exc):5d}/{int(cur):5d} = {100*exc/cur:5.1f}%   "
                   f"(trials/block={E.get_task_design('sub-001', task)['trials_per_block']})")
    # trial position within block
    txt.append("\n--- excluded windows by trial position within block (top 12 positions) ---")
    pos = W[W["excluded_by_exact"]]["trial_in_block"].value_counts().sort_index()
    txt.append("    " + ", ".join(f"pos{p}:{c}" for p, c in pos.items()))
    # statistical tests
    prop_test(W, "condition", "EASY vs HARD", txt)
    Wm = W.copy()
    nb_per_task = {t: W[W.task == t]["block"].max() for t in W.task.unique()}
    Wm["block_half"] = Wm.apply(lambda r: "early" if r["block"] <= nb_per_task[r["task"]] / 2 else "late", axis=1)
    prop_test(Wm, "block_half", "EARLY vs LATE blocks", txt)
    prop_test(W, "task", "TASK", txt)
    prop_test(W, "session", "SESSION A vs B", txt)

    (OUT / "summary.txt").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
