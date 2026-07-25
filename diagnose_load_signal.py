"""diagnose_load_signal.py

Diagnostic: WHY is leak-free Easy-vs-High decoding near chance?

Three checks on the saved feature CSVs:

  (1) LABEL SANITY
      Print, per task, the block -> condition pattern and Easy/Hard trial counts,
      to confirm the per-block labels line up with the experiment design.

  (2) MARGINAL FEATURE SEPARABILITY
      For each feature, per recording, compute the trial-level AUC between Easy
      and High trials (rank-based, so robust to scale). Average across recordings
      per task. AUC ~0.5 => the feature does not separate load on its own.
      Reports the most separating features per task.

  (3) BLOCK vs CONDITION VARIANCE  (the leakage mechanism)
      For each feature compute eta^2 (fraction of variance explained) for the
      CONDITION grouping (Easy/High, 2 groups) and for the BLOCK grouping
      (block identity, 6-8 groups). Because each block is a single condition,
      block_eta2 >= condition_eta2; the GAP is within-condition, block-to-block
      structure -- the nuisance that a leaky random-CV classifier exploits.
      If block_eta2 >> condition_eta2, that explains both the inflated 0.90
      (random CV) and the ~0.53 leak-free result.

Reads OUTPUT_ROOT / features_eeg + features_physio. No prompts.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUTPUT_ROOT = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica")
EEG_DIR     = OUTPUT_ROOT / "features_eeg"
PHYSIO_DIR  = OUTPUT_ROOT / "features_physio"

FEATURE_SET = "both"      # 'both' | 'eeg' | 'physio'
TASK_ORDER  = ["color", "nback", "rotation", "switch"]
META_COLS   = ["subject", "session", "task", "label", "block", "condition", "y"]


def subject_number(s):
    return int(re.search(r"sub-(\d+)", str(s)).group(1))


def _trials_per_block(subject, task):
    n = subject_number(subject); task = str(task).lower()
    if task in ("switch", "nback"):
        return 40
    if task == "rotation":
        return 12
    if task == "color":
        return 20 if n <= 3 else 16
    raise ValueError(task)


def _need_eeg():  return FEATURE_SET in ("both", "eeg")
def _need_phys(): return FEATURE_SET in ("both", "physio")


def load_recording(label):
    eeg_df = phys_df = None
    meta = None
    if _need_eeg():
        full = pd.read_csv(EEG_DIR / f"{label}_eeg.csv"); meta = full
        eeg_df = full.drop(columns=[c for c in META_COLS if c in full.columns])
    if _need_phys():
        full = pd.read_csv(PHYSIO_DIR / f"{label}_physio.csv")
        if meta is None: meta = full
        phys_df = full.drop(columns=[c for c in META_COLS if c in full.columns])
    subject = str(meta["subject"].iloc[0]); task = str(meta["task"].iloc[0])
    block = (meta["block"].to_numpy(int) if "block" in meta.columns
             else np.arange(len(meta)) // _trials_per_block(subject, task) + 1)
    feat = pd.concat([df for df in (eeg_df, phys_df) if df is not None], axis=1)
    return {"label": label, "subject": subject, "session": str(meta["session"].iloc[0]),
            "task": task, "feat": feat, "y": meta["y"].to_numpy(int), "block": block}


def discover_labels():
    d, suf = (EEG_DIR, "_eeg.csv") if _need_eeg() else (PHYSIO_DIR, "_physio.csv")
    return sorted(p.name[:-len(suf)] for p in d.glob("*" + suf)) if d.exists() else []


def eta2(x, g):
    """Fraction of variance of x explained by grouping g (one-way)."""
    m = np.isfinite(x)
    x = x[m]; g = np.asarray(g)[m]
    if x.size < 3:
        return np.nan
    grand = x.mean()
    ss_tot = float(np.sum((x - grand) ** 2))
    if ss_tot <= 0:
        return np.nan
    ss_between = 0.0
    for gv in np.unique(g):
        xi = x[g == gv]
        ss_between += xi.size * (xi.mean() - grand) ** 2
    return ss_between / ss_tot


def main():
    labels = discover_labels()
    recs = [load_recording(l) for l in labels]
    print(f"Loaded {len(recs)} recordings  (feature set: {FEATURE_SET})")

    # ---- (1) LABEL SANITY ------------------------------------------------
    print(f"\n{'='*72}\n(1) LABEL SANITY  -- block -> condition pattern (one recording per task)\n{'='*72}")
    for task in TASK_ORDER:
        r = next((x for x in recs if x["task"] == task), None)
        if r is None:
            continue
        bc = pd.DataFrame({"block": r["block"], "y": r["y"]})
        pattern = bc.groupby("block")["y"].agg(lambda s: "Easy" if s.iloc[0] == 0 else "High")
        mixed = bc.groupby("block")["y"].nunique()
        n_easy = int((r["y"] == 0).sum()); n_hard = int((r["y"] == 1).sum())
        flag = "" if (mixed == 1).all() else "  <-- WARNING: block has mixed labels!"
        print(f"  {task:<8} [{r['label']}]: blocks={list(pattern.values)}  "
              f"(Easy {n_easy} / High {n_hard} trials){flag}")

    # ---- (2) MARGINAL FEATURE SEPARABILITY (trial-level AUC) -------------
    print(f"\n{'='*72}\n(2) MARGINAL SEPARABILITY  -- trial-level AUC (Easy vs High), avg over recordings\n{'='*72}")
    per_task_feat_auc = {t: {} for t in TASK_ORDER}
    for r in recs:
        y = r["y"]
        if len(np.unique(y)) < 2:
            continue
        for col in r["feat"].columns:
            x = r["feat"][col].to_numpy(float)
            m = np.isfinite(x)
            if m.sum() < 10 or len(np.unique(y[m])) < 2 or np.unique(x[m]).size < 2:
                continue
            auc = roc_auc_score(y[m], x[m])
            per_task_feat_auc[r["task"]].setdefault(col, []).append(auc)

    overall = {}
    for task in TASK_ORDER:
        d = per_task_feat_auc[task]
        # mean AUC across recordings; rank by distance from 0.5 (direction-agnostic)
        rows = [(c, float(np.mean(v)), len(v)) for c, v in d.items() if len(v) >= 3]
        rows.sort(key=lambda t: abs(t[1] - 0.5), reverse=True)
        print(f"\n  {task}:  top features by |AUC-0.5|")
        for c, a, n in rows[:6]:
            print(f"    {c:<34} AUC={a:.3f}  (|d|={abs(a-0.5):.3f}, n={n})")
        if rows:
            mean_abs = float(np.mean([abs(a - 0.5) for _, a, _ in rows]))
            best = rows[0]
            print(f"    -> mean |AUC-0.5| over all features = {mean_abs:.3f};  best = {best[0]} ({best[1]:.3f})")
        for c, a, n in rows:
            overall.setdefault(c, []).append(abs(a - 0.5))

    print(f"\n  Features most consistently separating across tasks (mean |AUC-0.5|):")
    ov = sorted(((c, float(np.mean(v))) for c, v in overall.items() if len(v) >= 2),
                key=lambda t: t[1], reverse=True)[:10]
    for c, v in ov:
        print(f"    {c:<34} mean|AUC-0.5|={v:.3f}")

    # ---- (3) BLOCK vs CONDITION VARIANCE --------------------------------
    print(f"\n{'='*72}\n(3) BLOCK vs CONDITION VARIANCE  -- eta^2 averaged over features & recordings\n{'='*72}")
    print(f"  condition_eta2 = variance explained by Easy/High (the signal we want)")
    print(f"  block_eta2     = variance explained by block identity")
    print(f"  gap            = block_eta2 - condition_eta2 = within-condition block nuisance (leak source)\n")
    print(f"    {'task':<8}  cond_eta2  block_eta2   gap")
    task_cond, task_block = {}, {}
    for task in TASK_ORDER:
        c_list, b_list = [], []
        for r in [x for x in recs if x["task"] == task]:
            y = r["y"]; blk = r["block"]
            for col in r["feat"].columns:
                x = r["feat"][col].to_numpy(float)
                ce = eta2(x, y); be = eta2(x, blk)
                if np.isfinite(ce): c_list.append(ce)
                if np.isfinite(be): b_list.append(be)
        cm = float(np.mean(c_list)) if c_list else np.nan
        bm = float(np.mean(b_list)) if b_list else np.nan
        task_cond[task] = cm; task_block[task] = bm
        print(f"    {task:<8}  {cm:8.3f}   {bm:8.3f}   {bm-cm:7.3f}")
    allc = float(np.nanmean(list(task_cond.values())))
    allb = float(np.nanmean(list(task_block.values())))
    print(f"    {'ALL':<8}  {allc:8.3f}   {allb:8.3f}   {allb-allc:7.3f}")

    print(f"\n{'='*72}\nREAD-OUT\n{'='*72}")
    print(f"  * Condition explains ~{allc*100:.1f}% of feature variance on average;")
    print(f"    block identity explains ~{allb*100:.1f}%.")
    print(f"  * The block>>condition gap is what a random-trial-CV classifier")
    print(f"    memorizes (block fingerprints), inflating within-recording CV to ~0.90,")
    print(f"    while the true Easy/High signal (leak-free) stays near chance.")


if __name__ == "__main__":
    main()
