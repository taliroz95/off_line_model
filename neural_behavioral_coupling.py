"""neural_behavioral_coupling.py

Adjudicates: is the within-session DRIFT on hard blocks REAL cognitive-load
decrease (learning/habituation) or just time/novelty?

Decoding can't tell them apart (under the learning hypothesis time and load
change together). Behaviour is the arbiter. Within the HARD blocks of each
recording, across the session, we test whether the EEG load index moves toward
'easy' IN STEP with behavioural improvement:

  neural load index (per block) = z(workload_theta_alpha_ratio) - z(workload_
      posterior_alpha_power)  -> higher = more load (literature-fixed signs;
      both were robust group-level load markers in section 13). Baseline-
      corrected features (features_eeg_rest); z-scored within recording.
  behaviour (per block) = accuracy (and RT on correct trials).

Per task, pooled over recordings (hard blocks only):
  rho(hard_order, neural)   : does the EEG become less load-like later?  (<0 = yes)
  rho(hard_order, accuracy) : does behaviour improve later?              (>0 = yes)
  rho(neural, accuracy)     : do they couple?                            (<0 = yes)
  PARTIAL rho(neural, accuracy | hard_order) : coupling BEYOND time  <-- decisive
If neural drifts + behaviour improves + they couple beyond time -> real load
(learning). If neural drifts but behaviour is flat / no partial coupling -> time.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, pearsonr

import within_subject_blockcv as W
W.FEATURE_SET = "eeg"
W.EEG_DIR = W.OUTPUT_ROOT / "features_eeg_rest"   # baseline-corrected EEG

from behavioral_learning_analysis import load_behavior

TASK_ORDER = ["color", "nback", "rotation", "switch"]
RT_TASKS = {"color", "rotation", "switch"}        # nback RT too sparse


def _z(x):
    x = np.asarray(x, dtype=float)
    m = np.isfinite(x)
    if m.sum() < 2:
        return np.full_like(x, np.nan)
    mu, sd = np.nanmean(x[m]), np.nanstd(x[m])
    return (x - mu) / sd if sd > 0 else np.zeros_like(x)


def partial_spearman(a, b, c):
    """Spearman partial correlation of a,b controlling for c."""
    a, b, c = rankdata(a), rankdata(b), rankdata(c)
    X = np.c_[np.ones_like(c), c]
    ra = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
    rb = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    if np.std(ra) == 0 or np.std(rb) == 0:
        return np.nan, np.nan
    return pearsonr(ra, rb)


def recordings():
    for p in sorted(W.EEG_DIR.glob("*a_eeg.csv")):
        label = p.name[:-len("_eeg.csv")]
        try:
            d = W.load_recording_by_label(label)
        except Exception:
            continue
        if d["session"] == "ses-a":
            yield label, d


def main():
    print(f"{'='*72}\nNEURAL-BEHAVIOURAL COUPLING WITHIN HARD BLOCKS\n{'='*72}")
    pool = {t: [] for t in TASK_ORDER}     # rows: (hard_order, neural, acc, rt)
    n_rec = 0
    for label, d in recordings():
        task = d["task"]
        eeg = d["eeg_df"]
        if "workload_theta_alpha_ratio" not in eeg or "workload_posterior_alpha_power" not in eeg:
            continue
        load_idx = _z(eeg["workload_theta_alpha_ratio"].to_numpy(float)) \
            - _z(eeg["workload_posterior_alpha_power"].to_numpy(float))
        block = np.asarray(d["block"], int); y = np.asarray(d["y"], int)
        # behaviour
        subj_num = W.subject_number(d["subject"])
        beh_task = "colors" if task == "color" else task   # behavioural files use 'colors'
        beh = load_behavior(f"{subj_num:03d}", beh_task)
        if beh is None or beh.empty:
            continue
        beh_acc = beh.groupby("block")["correct"].mean()
        beh_rt = beh[beh["correct"] == 1].groupby("block")["rt"].mean()
        # hard blocks in time order
        hard_blocks = sorted(b for b in np.unique(block) if y[block == b][0] == 1)
        n_rec += 1
        for order, b in enumerate(hard_blocks, start=1):
            neural = float(np.nanmean(load_idx[block == b]))
            acc = float(beh_acc.get(b, np.nan))
            rt = float(beh_rt.get(b, np.nan))
            pool[task].append((order, neural, acc, rt))

    print(f"  {n_rec} recordings\n")
    print(f"  {'task':<8} {'rho(ord,neural)':>15} {'rho(ord,acc)':>13} {'rho(neur,acc)':>14} "
          f"{'partial(neur,acc|ord)':>22}")
    for task in TASK_ORDER:
        arr = np.array(pool[task], dtype=float)
        if arr.shape[0] < 8:
            print(f"  {task:<8}  (insufficient: {arr.shape[0]} pts)"); continue
        order, neural, acc, rt = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        m = np.isfinite(neural) & np.isfinite(acc)
        rho_on = spearmanr(order[m], neural[m]).correlation
        rho_oa = spearmanr(order[m], acc[m]).correlation
        rho_na = spearmanr(neural[m], acc[m]).correlation
        pr, pp = partial_spearman(neural[m], acc[m], order[m])
        star = "  <-- coupling" if (np.isfinite(pr) and pr < -0.1 and pp < 0.05) else ""
        print(f"  {task:<8} {rho_on:>15.3f} {rho_oa:>13.3f} {rho_na:>14.3f} "
              f"{pr:>16.3f} (p={pp:.3f}){star}")

    print(f"\n  Reading: rho(ord,neural)<0 = EEG less load-like on later hard blocks; "
          f"rho(ord,acc)>0 = behaviour improves; rho(neur,acc)<0 = more EEG load <-> worse "
          f"behaviour. The PARTIAL correlation is decisive: if it stays negative & significant, "
          f"the EEG tracks behavioural load BEYOND time -> real learning-driven load decrease "
          f"(graded relabel justified). If ~0, the drift is time/novelty, not load.")


if __name__ == "__main__":
    main()
