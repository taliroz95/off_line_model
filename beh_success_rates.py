"""beh_success_rates.py  (reads behaviour xlsx read-only; NON-DESTRUCTIVE)
Scan every recording's behavioural file (4 tasks x 12 subjects x 2 sessions) and compute the TEST-phase
success rate (mean 'correct') per CONDITION (Easy / High) for each task. Merge with the within-recording
EEG w8 causal-z (no-calibration) decode accuracy. -> _beh_success_rates.csv + printed tables."""
import glob
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

BEH = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\results only")
HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
SUBS = ["001", "002", "003", "004", "005", "007", "008", "009", "010", "011", "012", "013"]
SESS = ["a", "b"]
# per-task condition -> Easy/High mapping (verified from the files; switch order matches E,H,H,E blocks)
COND = {
    "colors":   {"n_1": "Easy", "n_2": "Easy", "n_4": "High"},   # n_1 (8-block) or n_2 (6-block early) = Easy
    "nback":    {"back_0": "Easy", "back_2": "High"},
    "rotation": {"30_deg": "Easy", "120_deg": "High"},
    "switch":   {"predictable": "Easy", "unpredictable": "High"},
}
TASK_ORDER = ["colors", "nback", "rotation", "switch"]
# the column holding the CORRECT answer/class -> balanced accuracy = mean recall over its classes
# (n-back = go/no-go: keypress vs no_keypress; the others are 2-AFC left/right).
TRUE_CLASS = {"colors": "correct_response", "nback": "correct_response",
              "rotation": "correct_answer", "switch": "correct_key"}


def success_rates(fpath, task):
    df = pd.read_excel(fpath)
    df = df[df["phase"].astype(str).str.upper() == "TEST"].copy()
    df["cond"] = df["condition"].astype(str).map(COND[task])
    df = df[df["cond"].isin(["Easy", "High"])]
    df["correct"] = df["correct"].astype(bool)
    cls_col = TRUE_CLASS[task]
    out = {}
    for c in ("Easy", "High"):
        g = df[df["cond"] == c]
        if not len(g):
            out[c] = (np.nan, np.nan, 0); continue
        plain = float(g["correct"].mean())
        # balanced accuracy = macro-recall over the true-answer classes (sensitivity+specificity)/2
        per_class = g.groupby(g[cls_col].astype(str))["correct"].mean()
        bal = float(per_class.mean()) if len(per_class) else np.nan
        out[c] = (round(bal, 3), round(plain, 3), int(len(g)))
    return out


def eeg_within():
    d = json.load(open(HERE / "_winsweep_results_10072026" / "w8_eeg.json"))["within"]["per_recording"]
    # keys like colors_01a -> map to (task, sub, sess)
    m = {}
    for k, v in d.items():
        parts = k.rsplit("_", 1)          # e.g. colors_01a
        task = parts[0]; ss = parts[1]
        sub = ss[:-1]; sess = ss[-1]
        m[(task, f"0{sub}" if len(sub) == 2 else sub, sess)] = v
    return d, m


def main():
    per_rec = json.load(open(HERE / "_winsweep_results_10072026" / "w8_eeg.json"))["within"]["per_recording"]
    rows = []
    for sub in SUBS:
        num = int(sub)
        for sess in SESS:
            for task in TASK_ORDER:
                hits = sorted(glob.glob(str(BEH / sess / f"subj_{num:03d}{sess}_{task}_*.xlsx")))
                rec_key = f"{task}_{sub[-2:]}{sess}"   # matches eeg key style: colors_01a
                eeg_acc = per_rec.get(rec_key)
                if not hits:
                    rows.append({"subject": sub, "session": sess, "task": task,
                                 "eeg_w8_within_acc": eeg_acc, "easy_bal": np.nan, "high_bal": np.nan,
                                 "easy_plain": np.nan, "high_plain": np.nan, "beh_file": "MISSING"})
                    continue
                sr = success_rates(hits[0], task)
                rows.append({"subject": sub, "session": sess, "task": task,
                             "eeg_w8_within_acc": round(eeg_acc, 3) if eeg_acc is not None else np.nan,
                             "easy_bal": sr["Easy"][0], "high_bal": sr["High"][0],
                             "easy_plain": sr["Easy"][1], "high_plain": sr["High"][1],
                             "beh_file": os.path.basename(hits[0])})
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "_beh_success_rates.csv", index=False)

    # per-task printed tables
    disp = {"colors": "COLOUR", "nback": "N-BACK", "rotation": "ROTATION", "switch": "SWITCH"}
    for task in TASK_ORDER:
        t = df[df["task"] == task]
        print(f"\n{'='*78}\n{disp[task]}   (EEG w8 within | BALANCED success % [plain %])\n{'='*78}")
        print(f"{'rec':6} {'eeg':>6}  {'Easy_bal':>8} {'Easy_pl':>7}  {'High_bal':>8} {'High_pl':>7}")
        for _, r in t.iterrows():
            rec = f"{r['subject'][-2:]}{r['session']}"
            def p(v): return f"{v*100:5.1f}" if v == v else "  -  "
            a = f"{r['eeg_w8_within_acc']:.3f}" if r['eeg_w8_within_acc'] == r['eeg_w8_within_acc'] else "  -  "
            print(f"{rec:6} {a:>6}  {p(r['easy_bal']):>8} {p(r['easy_plain']):>7}  "
                  f"{p(r['high_bal']):>8} {p(r['high_plain']):>7}")
        print(f"{'MEAN':6} {t['eeg_w8_within_acc'].mean():>6.3f}  "
              f"{t['easy_bal'].mean()*100:>8.1f} {t['easy_plain'].mean()*100:>7.1f}  "
              f"{t['high_bal'].mean()*100:>8.1f} {t['high_plain'].mean()*100:>7.1f}")
    print("\nsaved _beh_success_rates.csv")


if __name__ == "__main__":
    main()
