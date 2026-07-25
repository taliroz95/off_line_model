"""behavioral_learning_analysis.py

Tests the hypothesis: the per-block Easy/Hard DESIGN label may be a poor proxy
for true cognitive load because subjects LEARN over the session -- later "hard"
blocks may become easier (lower load). If so, behaviour should show:
  (A) a real Easy/Hard manipulation effect (hard = worse accuracy / slower RT),
  (B) improvement over the session, and the Easy-Hard performance GAP shrinking
      from the early half to the late half (hard becoming easy), and
  (C) the EEG/physio per-block drift should track behavioural performance.

Behavioural data: first sessions (ses-a), 7 subjects (009 has no file here).
RT is in seconds; n-back RT is sparse (responses only on presses) so n-back uses
accuracy only.
"""
import re
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

BEH_DIR = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\results only\a")
FEAT_EEG = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica\features_eeg")
FEAT_PHYS = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\cross_generalisation_varica\features_physio")
META_COLS = ["subject", "session", "task", "label", "block", "condition", "y"]

TASKS = ["colors", "nback", "rotation", "switch"]
COND_MAP = {
    "nback":    {"back_0": 0, "back_2": 1},
    "switch":   {"predictable": 0, "unpredictable": 1},
    "rotation": {"30_deg": 0, "120_deg": 1},
    # colors: the EASY level changed between subjects (n_2 for subj 001-003,
    # n_1 for subj 004+); HARD stayed n_4. Both easy variants -> 0.
    "colors":   {"n_1": 0, "n_2": 0, "n_4": 1},
}
USE_RT = {"nback": False, "switch": True, "rotation": True, "colors": True}


def subjects_present():
    """Subjects with BOTH behavioural files AND saved EEG features (the analysed
    EEG cohort). Behavioural-only subjects without preprocessing are excluded so
    the behavioural analysis matches the EEG sample."""
    beh = {int(m.group(1)) for f in BEH_DIR.glob("subj_*a_*.xlsx")
           if (m := re.match(r"subj_(\d+)a_", f.name))}
    eeg = {int(m.group(1)) for p in FEAT_EEG.glob("*_eeg.csv")
           if (m := re.search(r"_(\d+)[ab]_eeg\.csv$", p.name))}
    return [f"{n:03d}" for n in sorted(beh & eeg)]


def load_behavior(subj, task):
    files = list(BEH_DIR.glob(f"subj_{subj}a_{task}_*.xlsx"))
    if not files:
        return None
    sheet = "Trials" if task == "rotation" else 0
    df = pd.read_excel(files[0], sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]
    if "phase" in df.columns:
        df = df[df["phase"].astype(str).str.upper() == "TEST"].copy()
    df["load"] = df["condition"].map(COND_MAP[task])
    df = df[df["load"].notna()].copy()
    df["load"] = df["load"].astype(int)
    df["block"] = pd.to_numeric(df["block_num"], errors="coerce")
    df = df[df["block"].notna()].copy()
    df["block"] = df["block"].astype(int)
    df["correct"] = df["correct"].astype(bool).astype(int)
    df["rt"] = pd.to_numeric(df["reaction_time"], errors="coerce")
    df = df.sort_values("block", kind="stable").reset_index(drop=True)
    return df


def main():
    subs = subjects_present()
    print(f"Behavioural subjects (ses-a): {subs}")

    # ------------------------------------------------------------------ A
    print(f"\n{'='*72}\n(A) MANIPULATION CHECK  -- Easy vs Hard (per task, mean over subjects)\n{'='*72}")
    print(f"  {'task':<9} {'acc_easy':>8} {'acc_hard':>8} {'dAcc':>7}   {'rt_easy':>7} {'rt_hard':>7} {'dRT':>7}  n_subj")
    A_rows = []
    for task in TASKS:
        accE, accH, rtE, rtH = [], [], [], []
        for s in subs:
            d = load_behavior(s, task)
            if d is None or d.empty:
                continue
            accE.append(d.loc[d.load == 0, "correct"].mean())
            accH.append(d.loc[d.load == 1, "correct"].mean())
            if USE_RT[task]:
                cE = d[(d.load == 0) & (d.correct == 1)]["rt"]
                cH = d[(d.load == 1) & (d.correct == 1)]["rt"]
                rtE.append(cE.mean()); rtH.append(cH.mean())
        aE, aH = np.nanmean(accE), np.nanmean(accH)
        if USE_RT[task]:
            rE, rH = np.nanmean(rtE), np.nanmean(rtH)
            print(f"  {task:<9} {aE:>8.3f} {aH:>8.3f} {aE-aH:>7.3f}   {rE:>7.3f} {rH:>7.3f} {rH-rE:>7.3f}  {len(accE)}")
        else:
            print(f"  {task:<9} {aE:>8.3f} {aH:>8.3f} {aE-aH:>7.3f}   {'--':>7} {'--':>7} {'--':>7}  {len(accE)}")
        A_rows.append((task, aE, aH))
    print("  (dAcc>0 and dRT>0 mean the Hard condition really is harder.)")

    # ------------------------------------------------------------------ B
    print(f"\n{'='*72}\n(B) LEARNING OVER THE SESSION  -- does performance improve with block order?\n{'='*72}")
    print("  Spearman(block_num, accuracy) and Spearman(block_num, RT), mean over subjects.")
    print("  Negative RT corr / positive acc corr = improvement (learning).")
    print(f"\n  {'task':<9} {'rho(blk,acc)':>13} {'rho(blk,RT)':>12}   {'hardEARLY->LATE acc':>20} {'hardEARLY->LATE RT':>19}")
    B_rows = []
    for task in TASKS:
        racc, rrt = [], []
        hardEarlyAcc, hardLateAcc, hardEarlyRT, hardLateRT = [], [], [], []
        for s in subs:
            d = load_behavior(s, task)
            if d is None or d.empty:
                continue
            # per-block accuracy & RT
            pb = d.groupby("block").agg(acc=("correct", "mean"),
                                        rt=("rt", lambda x: x[d.loc[x.index, "correct"] == 1].mean()),
                                        load=("load", "first")).reset_index()
            if pb["block"].nunique() >= 3:
                rho_a = spearmanr(pb["block"], pb["acc"]).correlation
                racc.append(rho_a)
                if USE_RT[task] and pb["rt"].notna().sum() >= 3:
                    rho_r = spearmanr(pb["block"], pb["rt"]).correlation
                    rrt.append(rho_r)
            # hard blocks early vs late (split hard blocks by order)
            hb = pb[pb["load"] == 1].sort_values("block")
            if len(hb) >= 2:
                k = len(hb) // 2
                early, late = hb.iloc[:k], hb.iloc[-k:]
                hardEarlyAcc.append(early["acc"].mean()); hardLateAcc.append(late["acc"].mean())
                if USE_RT[task]:
                    hardEarlyRT.append(early["rt"].mean()); hardLateRT.append(late["rt"].mean())
        ra = np.nanmean(racc) if racc else np.nan
        rr = np.nanmean(rrt) if rrt else np.nan
        hEA, hLA = np.nanmean(hardEarlyAcc), np.nanmean(hardLateAcc)
        rt_str = "--"
        if USE_RT[task] and hardEarlyRT:
            hER, hLR = np.nanmean(hardEarlyRT), np.nanmean(hardLateRT)
            rt_str = f"{hER:.3f} -> {hLR:.3f}"
        rr_str = f"{rr:>12.3f}" if not np.isnan(rr) else f"{'--':>12}"
        print(f"  {task:<9} {ra:>13.3f} {rr_str}   {hEA:>8.3f} -> {hLA:<7.3f} {rt_str:>19}")
        B_rows.append((task, ra, rr, hEA, hLA))

    # ------------------------------------------------------------------ B2: gap shrink
    print(f"\n{'='*72}\n(B2) DOES THE EASY-HARD GAP SHRINK FROM EARLY TO LATE HALF?  (core of the theory)\n{'='*72}")
    print("  gap = easy_acc - hard_acc, computed in the early half vs late half of blocks.")
    print("  Theory predicts: late gap < early gap (hard becomes easy).")
    print(f"\n  {'task':<9} {'gap_early':>10} {'gap_late':>9} {'shrinks?':>9}  {'n_subj_shrink':>13}")
    for task in TASKS:
        gapsE, gapsL, n_shrink, n_tot = [], [], 0, 0
        for s in subs:
            d = load_behavior(s, task)
            if d is None or d.empty:
                continue
            blocks = sorted(d["block"].unique())
            mid = blocks[len(blocks)//2]
            early = d[d["block"] < mid]; late = d[d["block"] >= mid]
            def gap(dd):
                e = dd.loc[dd.load == 0, "correct"].mean()
                h = dd.loc[dd.load == 1, "correct"].mean()
                return e - h
            ge, gl = gap(early), gap(late)
            if np.isfinite(ge) and np.isfinite(gl):
                gapsE.append(ge); gapsL.append(gl); n_tot += 1
                if gl < ge:
                    n_shrink += 1
        gE, gL = np.nanmean(gapsE), np.nanmean(gapsL)
        print(f"  {task:<9} {gE:>10.3f} {gL:>9.3f} {('YES' if gL < gE else 'no'):>9}  {n_shrink:>6}/{n_tot}")

    # ------------------------------------------------------------------ C
    print(f"\n{'='*72}\n(C) DO EEG/PHYSIO BLOCK-DRIFTS TRACK BEHAVIOUR?\n{'='*72}")
    print("  For each recording: per-block mean of each feature vs per-block accuracy")
    print("  (Spearman across the 8 blocks). Mean |rho| over features, then over recordings.")
    print("  Compared with how well features track block ORDER (pure time) and the")
    print("  binary CONDITION. If behaviour ~ order ~ condition, drift is just time/label.")
    print(f"\n  {'task':<9} {'|rho| vs ACC':>12} {'|rho| vs ORDER':>15} {'|rho| vs COND':>14}")
    for task in TASKS:
        disp = {"colors": "colors"}.get(task, task)
        rec_acc, rec_ord, rec_cond = [], [], []
        for s in subs:
            d = load_behavior(s, task)
            if d is None or d.empty:
                continue
            num = int(s)
            label = f"{disp}_{num:02d}a"
            fe = FEAT_EEG / f"{label}_eeg.csv"
            fp = FEAT_PHYS / f"{label}_physio.csv"
            if not fe.exists() or not fp.exists():
                continue
            efull = pd.read_csv(fe); pfull = pd.read_csv(fp)
            feat = pd.concat([efull.drop(columns=[c for c in META_COLS if c in efull.columns]),
                              pfull.drop(columns=[c for c in META_COLS if c in pfull.columns])], axis=1)
            n = len(feat)
            tpb = {"nback": 40, "switch": 40, "rotation": 12,
                   "colors": 20 if num <= 3 else 16}[task]
            blk = np.arange(n) // tpb + 1
            feat = feat.copy(); feat["__blk"] = blk
            fb = feat.groupby("__blk").mean(numeric_only=True)
            # behaviour per block
            pb = d.groupby("block").agg(acc=("correct", "mean"), load=("load", "first"))
            common = [b for b in fb.index if b in pb.index]
            if len(common) < 4:
                continue
            fb = fb.loc[common]; pbb = pb.loc[common]
            acc = pbb["acc"].to_numpy(); order = np.array(common, float); cond = pbb["load"].to_numpy()
            ra, ro, rc = [], [], []
            for col in fb.columns:
                v = fb[col].to_numpy()
                if np.unique(v).size < 3:
                    continue
                ra.append(abs(spearmanr(v, acc).correlation))
                ro.append(abs(spearmanr(v, order).correlation))
                rc.append(abs(spearmanr(v, cond).correlation))
            if ra:
                rec_acc.append(np.nanmean(ra)); rec_ord.append(np.nanmean(ro)); rec_cond.append(np.nanmean(rc))
        if rec_acc:
            print(f"  {task:<9} {np.nanmean(rec_acc):>12.3f} {np.nanmean(rec_ord):>15.3f} {np.nanmean(rec_cond):>14.3f}")
        else:
            print(f"  {task:<9} {'(no data)':>12}")

    print(f"\n{'='*72}\nDONE\n{'='*72}")


if __name__ == "__main__":
    main()
