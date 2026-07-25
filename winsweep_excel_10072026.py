"""winsweep_excel_10072026.py  -  rebuild the pairwise/regime Excel workbook from the corrected-channel
decode results, richer than the auto-report: (1) fixes the per-task sheets for every regime (incl.
loto_within), (2) writes the FULL 96x96 pairwise transfer matrices with real numbers (one sheet per
window size, full feature set, + one for EEG at 8 s), and (3) adds a pairwise-vs-LOSO comparison
(per task x window: single-recording cross-subject transfer vs LOSO cross-subject). Does NOT touch the
Word doc. -> _winsweep_report_10072026.xlsx (overwritten). NON-DESTRUCTIVE to data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RES = HERE / "_winsweep_results_10072026"
XLSX = HERE / "_winsweep_report_10072026.xlsx"
SIZES = ["w2", "w4", "w8", "w15", "w30", "w60", "wblock"]
SUBSETS = ["eeg", "physio", "eog", "full"]
TASKS = ["color", "nback", "rotation", "switch"]
REGIMES = ["within", "xsession", "pairwise", "loso", "loto_cross", "loto_within", "xsubj_xtask"]


def R(size, sub):
    p = RES / f"{size}_{sub}.json"
    return json.load(open(p)) if p.exists() else {}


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


def matrix_df(size, sub):
    res = R(size, sub).get("pairwise", {})
    cell = res.get("matrix", {})
    if not cell:
        return None
    labs = sorted({k.split(">")[0] for k in cell} | {k.split(">")[1] for k in cell})
    M = pd.DataFrame(np.nan, index=labs, columns=labs)
    for k, v in cell.items():
        a, b = k.split(">")
        if v is not None:
            M.loc[a, b] = round(float(v), 4)
    M.index.name = "train\\test"
    return M


def main():
    with pd.ExcelWriter(XLSX, engine="openpyxl") as xw:
        # 1) overall acc: regime x (size x subset)
        blocks = []
        for reg in REGIMES:
            t = pd.DataFrame({sub: [round(headline(reg, R(s, sub).get(reg)), 4) for s in SIZES]
                              for sub in SUBSETS}, index=SIZES)
            t.insert(0, "regime", reg); t.index.name = "size"
            blocks.append(t.reset_index())
        pd.concat(blocks, ignore_index=True).to_excel(xw, "overall", index=False)

        # 2) per-task per regime (FULL feature set), size x task  (now correct for every regime)
        for reg in REGIMES:
            df = pd.DataFrame({s: per_task_of(reg, R(s, "full").get(reg)) for s in SIZES}).T[TASKS].round(4)
            df.index.name = "size"
            df.to_excel(xw, f"task_{reg}"[:31])

        # 3) LOSO / LOTO-cross sub-regimes (ses-a / ses-b / all) overall, full set
        sub_rows = []
        for reg in ("loso", "loto_cross"):
            for s in SIZES:
                res = R(s, "full").get(reg, {})
                for sr in ("ses-a", "ses-b", "all"):
                    node = res.get(sr, {})
                    sub_rows.append({"regime": reg, "size": s, "subregime": sr,
                                     "overall": round(node.get("overall", np.nan), 4) if node else np.nan})
        pd.DataFrame(sub_rows).to_excel(xw, "loso_loto_subregimes", index=False)

        # 4) FULL 96x96 pairwise matrices (real numbers): one sheet per window size (full set) + w8 eeg
        for s in SIZES:
            M = matrix_df(s, "full")
            if M is not None:
                M.to_excel(xw, f"pw_matrix_{s}_full"[:31])
        Me = matrix_df("w8", "eeg")
        if Me is not None:
            Me.to_excel(xw, "pw_matrix_w8_eeg")

        # 5) pairwise per-recording averages (avg as TRAIN / avg as TEST) across sizes, full set
        atr = pd.DataFrame({s: R(s, "full").get("pairwise", {}).get("avg_as_train", {}) for s in SIZES}).round(4)
        ate = pd.DataFrame({s: R(s, "full").get("pairwise", {}).get("avg_as_test", {}) for s in SIZES}).round(4)
        atr.index.name = "recording"; ate.index.name = "recording"
        atr.to_excel(xw, "pairwise_avg_as_TRAIN"); ate.to_excel(xw, "pairwise_avg_as_TEST")

        # 6) pairwise-vs-LOSO comparison (per task x window): single-recording cross-subject transfer
        #    (pairwise, diff-subject same-task) vs LOSO cross-subject (train on all other subjects).
        rows = []
        for s in SIZES:
            pw = R(s, "full").get("pairwise", {}).get("per_task_bothsame", {})
            ls = R(s, "full").get("loso", {}).get("all", {}).get("per_task", {})
            pw_e = R(s, "eeg").get("pairwise", {}).get("per_task_bothsame", {})
            ls_e = R(s, "eeg").get("loso", {}).get("all", {}).get("per_task", {})
            for t in TASKS:
                p, l = pw.get(t, np.nan), ls.get(t, np.nan)
                rows.append({"window": s, "task": t,
                             "pairwise_1rec_full": round(p, 4) if p == p else np.nan,
                             "LOSO_full": round(l, 4) if l == l else np.nan,
                             "LOSO_minus_pairwise_full": round(l - p, 4) if (p == p and l == l) else np.nan,
                             "pairwise_1rec_eeg": round(pw_e.get(t, np.nan), 4) if pw_e.get(t, np.nan) == pw_e.get(t, np.nan) else np.nan,
                             "LOSO_eeg": round(ls_e.get(t, np.nan), 4) if ls_e.get(t, np.nan) == ls_e.get(t, np.nan) else np.nan})
        pd.DataFrame(rows).to_excel(xw, "pairwise_vs_loso", index=False)

    print("wrote", XLSX.name)
    # print the w8 comparison the user asked for
    print("\n--- pairwise (single-recording, diff-subject same-task) vs LOSO cross-subject, 8 s, FULL ---")
    pw = R("w8", "full").get("pairwise", {}).get("per_task_bothsame", {})
    ls = R("w8", "full").get("loso", {}).get("all", {}).get("per_task", {})
    for t in TASKS:
        print(f"  {t:9}: pairwise 1-rec = {pw.get(t, float('nan')):.3f}   |   LOSO cross-subject = {ls.get(t, float('nan')):.3f}")


if __name__ == "__main__":
    main()
