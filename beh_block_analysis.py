"""beh_block_analysis.py  (NEW FILE - reads behaviour xlsx read-only, modifies nothing)

Per n-back recording, per block: condition (Easy/High), overall accuracy, target hit-rate, mean RT on
target responses (hits), and target miss-rate. MAIN GOAL: test whether the neural 'habituation' of the
later HARD blocks (low-beta / posterior alpha rising = load looking lower) is DISENGAGEMENT (participants
trying less toward the end) - which would show as accuracy DROPPING and/or RT rising in later hard blocks
- versus efficient habituation (performance maintained). Prints a per-recording per-block table + the
hard-block-order trend (Spearman across recordings), and saves _beh_block.csv. NON-DESTRUCTIVE.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
BEH = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\results only")
COND = {"back_0": "Easy", "back_2": "High"}
SUBS = ["001", "002", "003", "004", "005", "007", "008", "009", "010", "011", "012", "013"]


def per_block(bf):
    b = pd.read_excel(bf)
    b = b[b["phase"].astype(str).str.upper() == "TEST"].copy()
    b["is_target"] = b["correct_response"].astype(str) == "keypress"
    b["correct"] = b["correct"].astype(bool)
    b["rt"] = pd.to_numeric(b["reaction_time"], errors="coerce")
    rows = []
    for blk, g in b.groupby("block_num"):
        cond = COND.get(str(g["condition"].iloc[0]), str(g["condition"].iloc[0]))
        tg = g[g["is_target"]]
        hits = tg[tg["correct"]]
        rows.append({
            "block": int(blk), "cond": cond,
            "overall_acc": round(float(g["correct"].mean()), 3),
            "target_hit": round(float(tg["correct"].mean()), 3) if len(tg) else np.nan,
            "miss_rate": round(float(1 - tg["correct"].mean()), 3) if len(tg) else np.nan,
            "mean_rt": round(float(hits["rt"].mean()), 3) if len(hits) and hits["rt"].notna().any() else np.nan,
            "n_target": int(len(tg))})
    return sorted(rows, key=lambda r: r["block"])


def main():
    allrows = []
    print("PER-RECORDING PER-BLOCK  (E/H = Easy/High; acc = overall accuracy; hit = target hit-rate; "
          "rt = mean RT on hits, s)\n")
    for sub in SUBS:
        num = E.subject_number(f"sub-{sub}")
        for sess in ("a", "b"):
            hits = sorted((BEH / sess).glob(f"subj_{num:03d}{sess}_nback_*.xlsx"))
            if not hits:
                continue
            rec = f"nback_{sub}{sess}"
            rows = per_block(hits[0])
            line = "  ".join(f"b{r['block']}{r['cond'][0]}:acc{r['overall_acc']:.2f}/hit{r['target_hit']:.2f}/"
                             f"rt{r['mean_rt']:.2f}" for r in rows)
            print(f"{rec}:  {line}")
            for r in rows:
                allrows.append({"rec": rec, "sub": sub, "sess": sess, **r})
    df = pd.DataFrame(allrows)
    df.to_csv(HERE / "_beh_block.csv", index=False)

    # ---- disengagement test: trend across HARD blocks in temporal order ----
    import json
    import warnings
    warnings.filterwarnings("ignore")
    print("\n" + "=" * 78)
    print("DISENGAGEMENT TEST - do LATER blocks of each condition get WORSE (acc down / RT up)?")
    stats = {"test": {}, "hetero": {}}
    for cond in ("High", "Easy"):
        d = df[df["cond"] == cond].copy()
        d["order"] = d.groupby("rec")["block"].rank().astype(int)
        stats["test"][cond] = {}
        for metric in ("overall_acc", "target_hit", "mean_rt", "miss_rate"):
            rhos = []
            for rec, g in d.groupby("rec"):
                g = g.dropna(subset=[metric])
                if g["order"].nunique() >= 3:
                    rho = spearmanr(g["order"], g[metric]).correlation
                    if np.isfinite(rho):
                        rhos.append(rho)
            rhos = np.array(rhos)
            p = wilcoxon(rhos).pvalue if len(rhos) > 5 else np.nan
            early = float(d[d["order"] <= 2][metric].mean())
            late = float(d[d["order"] >= 3][metric].mean())
            stats["test"][cond][metric] = {
                "early": round(early, 3), "late": round(late, 3), "delta": round(late - early, 3),
                "mean_rho": round(float(rhos.mean()), 3), "median_rho": round(float(np.median(rhos)), 3),
                "p": round(float(p), 3) if p == p else None, "n": len(rhos),
                "n_neg": int((rhos < 0).sum()), "n_pos": int((rhos > 0).sum())}
            print(f"  {cond:4} {metric:12}: early(1-2)={early:.3f}  late(3-4)={late:.3f}  "
                  f"delta={late-early:+.3f}  | mean rho={rhos.mean():+.3f} median {np.median(rhos):+.3f} "
                  f"p={p:.3f}  n={len(rhos)}")
    # ---- per-recording heterogeneity for HARD blocks ----
    d = df[df["cond"] == "High"].copy(); d["order"] = d.groupby("rec")["block"].rank().astype(int)
    hit_down = rt_up = diseng = n = 0
    diseng_recs = []
    for rec, g in d.groupby("rec"):
        e, l = g[g["order"] <= 2], g[g["order"] >= 3]
        dh = l["target_hit"].mean() - e["target_hit"].mean()
        dr = l["mean_rt"].mean() - e["mean_rt"].mean()
        n += 1
        hit_down += int(dh < 0); rt_up += int(dr > 0)
        if dh < -0.05 and dr > 0.02:
            diseng += 1; diseng_recs.append(rec)
    stats["hetero"] = {"n": n, "hit_down_late": hit_down, "rt_slower_late": rt_up,
                       "disengagement_quadrant": diseng, "disengagement_recs": diseng_recs}
    print(f"\nHETEROGENEITY (hard blocks): hit drops late {hit_down}/{n}; RT slower late {rt_up}/{n}; "
          f"disengagement quadrant (hit<-0.05 & RT>+0.02) {diseng}/{n} -> {diseng_recs}")
    json.dump(stats, open(HERE / "_beh_block_stats.json", "w"), indent=2)
    print("\nsaved _beh_block.csv, _beh_block_stats.json")


if __name__ == "__main__":
    main()
