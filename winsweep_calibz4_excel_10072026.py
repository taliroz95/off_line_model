"""winsweep_calibz4_excel_10072026.py  -  elaborate Excel workbook for the 15 s CALIBRATION experiment
(window_sweep_decode_calibz4_10072026 results). Single window (15 s), so EVERY sheet is laid out with the
FIVE feature sets as columns, making explicit the result for:
   eeg | physio (no eog) | eog | eeg_physio (eeg + physio, no eog) | full (eeg + physio + eog).
Sheets: README, overall_by_featureset (all regimes + subregimes), task_<regime> (one per regime,
tasks x 5 feature sets), loso_loto_subregimes, pw_matrix_<featureset> (5 full 96x96 matrices),
pairwise_avg_as_TRAIN/TEST, pairwise_vs_loso. -> _winsweep_calibz4_report_10072026.xlsx. NON-DESTRUCTIVE."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RES = HERE / "_winsweep_calibz4_results_10072026"
XLSX = HERE / "_winsweep_calibz4_report_10072026.xlsx"
SIZE = "w15"
FEATS = ["eeg", "physio", "eog", "eeg_physio", "full"]
FEAT_LABEL = {"eeg": "EEG only", "physio": "Physio only (no EOG)", "eog": "EOG only",
              "eeg_physio": "EEG + Physio (no EOG)", "full": "All (EEG+Physio+EOG)"}
TASKS = ["color", "nback", "rotation", "switch"]


def R(sub):
    p = RES / f"{SIZE}_{sub}.json"
    return json.load(open(p)) if p.exists() else {}


ALL = {sub: R(sub) for sub in FEATS}


def headline(regime, res):
    if not res:
        return np.nan
    if regime == "pairwise":
        return res.get("overall_diff_subject", np.nan)
    if regime in ("loso", "loto_cross"):
        return res.get("all", {}).get("overall", np.nan)
    return res.get("overall", np.nan)


def per_task_of(regime, res):
    if not res:
        return {t: np.nan for t in TASKS}
    if regime == "pairwise":
        d = res.get("per_task_bothsame", {})
    elif regime == "loto_within":
        a, b = res.get("per_task_ses_a", {}), res.get("per_task_ses_b", {})
        d = {t: np.nanmean([a.get(t, np.nan), b.get(t, np.nan)]) for t in TASKS}
    elif regime in ("loso", "loto_cross"):
        d = res.get("all", {}).get("per_task", {})
    else:
        d = res.get("per_task", {})
    return {t: d.get(t, np.nan) for t in TASKS}


def rnd(v):
    return round(float(v), 4) if v is not None and np.isfinite(v) else np.nan


def matrix_df(sub):
    cell = ALL[sub].get("pairwise", {}).get("matrix", {})
    if not cell:
        return None
    labs = sorted({k.split(">")[0] for k in cell} | {k.split(">")[1] for k in cell})
    M = pd.DataFrame(np.nan, index=labs, columns=labs)
    for k, v in cell.items():
        a, b = k.split(">")
        if v is not None:
            M.loc[a, b] = rnd(v)
    M.index.name = "train\\test"
    return M


def main():
    with pd.ExcelWriter(XLSX, engine="openpyxl") as xw:
        # 0) README
        readme = pd.DataFrame({
            "item": ["EXPERIMENT", "window", "within-recording", "generalization CALIBRATION",
                     "test set (generalization)", "causal z-norm", "", "FEATURE SETS (columns)",
                     "eeg", "physio", "eog", "eeg_physio", "full"],
            "description": [
                "15 s Z-NORM-ONLY calibration (calibz4): the target's first 4 blocks are used ONLY to seed "
                "the causal z-norm; their LABELS are NOT used. Unsupervised sibling of calib4. Balanced acc.",
                "15 s non-overlapping windows tiling each block (reused from the window sweep).",
                "LEFT AS-IS: train on first half of blocks, test on second half, causal z-norm.",
                "target recording's FIRST 4 BLOCKS used ONLY to seed the target's causal z-normalization; "
                "labels NOT used, so the classifier is trained on the SOURCE recordings only.",
                "target's REMAINING blocks (5-8) only.",
                "running mean/SD over preceding windows; warm-started from the 4 calibration blocks (seed).",
                "", "Each sheet reports all five side by side:",
                "191 EEG band-power features only.",
                "17 physiological features (ECG/GSR/RSP), NO EOG.",
                "5 ocular (EOG) features only.",
                "EEG + physio (no EOG) = 208 features.",
                "EEG + physio + EOG = 213 features (everything)."]})
        readme.to_excel(xw, "README", index=False)

        # 1) overall (regimes + subregimes) x 5 feature sets
        rows = []
        def add_row(name, getter):
            rows.append({"regime": name, **{sub: rnd(getter(sub)) for sub in FEATS}})
        add_row("within", lambda s: headline("within", ALL[s].get("within")))
        add_row("xsession", lambda s: headline("xsession", ALL[s].get("xsession")))
        add_row("pairwise (diff-subject)", lambda s: headline("pairwise", ALL[s].get("pairwise")))
        for sr in ("ses-a", "ses-b", "all"):
            add_row(f"loso [{sr}]", lambda s, sr=sr: ALL[s].get("loso", {}).get(sr, {}).get("overall", np.nan))
        for sr in ("ses-a", "ses-b", "all"):
            add_row(f"loto_cross [{sr}]", lambda s, sr=sr: ALL[s].get("loto_cross", {}).get(sr, {}).get("overall", np.nan))
        add_row("loto_within", lambda s: headline("loto_within", ALL[s].get("loto_within")))
        add_row("xsubj_xtask", lambda s: headline("xsubj_xtask", ALL[s].get("xsubj_xtask")))
        ov = pd.DataFrame(rows)[["regime"] + FEATS]
        ov = ov.rename(columns=FEAT_LABEL)
        ov.to_excel(xw, "overall_by_featureset", index=False)

        # 2) one sheet per regime: tasks (+overall) rows x 5 feature sets columns
        for reg in ["within", "xsession", "pairwise", "loso", "loto_cross", "loto_within", "xsubj_xtask"]:
            data = {}
            for sub in FEATS:
                pt = per_task_of(reg, ALL[sub].get(reg))
                col = {t: rnd(pt[t]) for t in TASKS}
                col["overall"] = rnd(headline(reg, ALL[sub].get(reg)))
                data[FEAT_LABEL[sub]] = col
            df = pd.DataFrame(data, index=TASKS + ["overall"])
            df.index.name = "task"
            df.to_excel(xw, f"task_{reg}"[:31])

        # 3) loso / loto_cross subregimes (ses-a/ses-b/all) overall x 5 feature sets
        srows = []
        for reg in ("loso", "loto_cross"):
            for sr in ("ses-a", "ses-b", "all"):
                srows.append({"regime": reg, "subregime": sr,
                              **{FEAT_LABEL[sub]: rnd(ALL[sub].get(reg, {}).get(sr, {}).get("overall", np.nan))
                                 for sub in FEATS}})
        pd.DataFrame(srows).to_excel(xw, "loso_loto_subregimes", index=False)

        # 4) FULL 96x96 pairwise matrices: one sheet per feature set
        for sub in FEATS:
            M = matrix_df(sub)
            if M is not None:
                M.to_excel(xw, f"pw_matrix_{sub}"[:31])

        # 5) pairwise per-recording averages (avg as TRAIN / avg as TEST) x 5 feature sets
        for role, key in (("TRAIN", "avg_as_train"), ("TEST", "avg_as_test")):
            d = {FEAT_LABEL[sub]: ALL[sub].get("pairwise", {}).get(key, {}) for sub in FEATS}
            df = pd.DataFrame(d).round(4); df.index.name = "recording"
            df.to_excel(xw, f"pairwise_avg_as_{role}")

        # 6) pairwise-vs-LOSO (per task) for every feature set
        rows = []
        for t in TASKS:
            row = {"task": t}
            for sub in FEATS:
                pw = ALL[sub].get("pairwise", {}).get("per_task_bothsame", {}).get(t, np.nan)
                ls = ALL[sub].get("loso", {}).get("all", {}).get("per_task", {}).get(t, np.nan)
                row[f"{sub}__pairwise"] = rnd(pw)
                row[f"{sub}__LOSO"] = rnd(ls)
            rows.append(row)
        pd.DataFrame(rows).to_excel(xw, "pairwise_vs_loso", index=False)

    print("wrote", XLSX.name)
    # console headline table
    print("\n=== calibz4 @ 15 s  overall balanced accuracy by feature set ===")
    print(f"{'regime':26} " + " ".join(f"{s:>11}" for s in FEATS))
    for r in rows_console():
        print(r)


def rows_console():
    out = []
    def line(name, getter):
        vals = " ".join(f"{(rnd(getter(s)) if rnd(getter(s))==rnd(getter(s)) else float('nan')):>11.4f}" for s in FEATS)
        return f"{name:26} {vals}"
    out.append(line("within", lambda s: headline("within", ALL[s].get("within"))))
    out.append(line("xsession", lambda s: headline("xsession", ALL[s].get("xsession"))))
    out.append(line("pairwise(diff-subj)", lambda s: headline("pairwise", ALL[s].get("pairwise"))))
    out.append(line("loso[all]", lambda s: ALL[s].get("loso", {}).get("all", {}).get("overall", np.nan)))
    out.append(line("loto_cross[all]", lambda s: ALL[s].get("loto_cross", {}).get("all", {}).get("overall", np.nan)))
    out.append(line("loto_within", lambda s: headline("loto_within", ALL[s].get("loto_within"))))
    out.append(line("xsubj_xtask", lambda s: headline("xsubj_xtask", ALL[s].get("xsubj_xtask"))))
    return out


if __name__ == "__main__":
    main()
