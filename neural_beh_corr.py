"""neural_beh_corr.py  (NEW FILE - reads frozen feature CSVs + _beh_block.csv, modifies nothing)

Does the NEURAL 'habituation' in the LAST hard block(s) - the rise of fronto-central low-beta and
posterior alpha (= load looking lower) late in the session - correlate, PER RECORDING, with a
behavioural shift? Specifically the user's fear: some participants stop caring and 'press quickly
without thinking' -> FASTER RT and LOWER accuracy on the late hard blocks. If that drives the neural
habituation, then recordings with a bigger neural rise should show more negative RT change (faster) and
more negative accuracy change (worse).

Per n-back recording, for the HIGH blocks (temporal blocks 2,3 = early; 6,7 = last-two; 7 = last-one):
  dBeta  = low-beta(late) - low-beta(early)   (dB; + = habituation, power rose)
  dAlpha = posterior-alpha(late) - (early)    (dB; +)
  dHit   = target hit-rate(late) - (early)    (- = accuracy dropped)
  dRT    = mean RT on hits(late) - (early)    (- = faster)
Correlations across recordings (Spearman) are computed SEPARATELY for RT and accuracy, and for beta and
alpha, at both the last-one and last-two definitions. Prints a per-recording table. NON-DESTRUCTIVE
-> _neural_beh_corr.json
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import calibration_benchmark as CB
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
BETA, ALPHA = "workload_low_beta_power", "workload_posterior_alpha_power"
EARLY, LAST2, LAST1 = [2, 3], [6, 7], [7]


def neural_per_block():
    rows = []
    for ef in sorted(CB.EEG_DIR.glob("nback_*_eeg.csv")):
        d = pd.read_csv(ef)
        subj, sess = str(d["subject"].iloc[0]), str(d["session"].iloc[0])
        rec = f"nback_{E.subject_number(subj):03d}{sess.replace('ses-', '')}"
        for blk, g in d.groupby("block"):
            rows.append({"rec": rec, "block": int(blk),
                         "beta": float(g[BETA].mean()), "alpha": float(g[ALPHA].mean()),
                         "y": int(round(g["y"].mean()))})
    return pd.DataFrame(rows)


def blkmean(df, rec, blocks, col):
    v = df[(df["rec"] == rec) & (df["block"].isin(blocks))][col]
    return float(v.mean()) if len(v) and v.notna().any() else np.nan


def main():
    neu = neural_per_block()
    beh = pd.read_csv(HERE / "_beh_block.csv")
    recs = sorted(set(neu["rec"]) & set(beh["rec"]))

    def delta(df, rec, col, late):
        return blkmean(df, rec, late, col) - blkmean(df, rec, EARLY, col)

    per = []
    for rec in recs:
        row = {"rec": rec}
        for tag, late in (("last2", LAST2), ("last1", LAST1)):
            row[f"dBeta_{tag}"] = delta(neu, rec, "beta", late)
            row[f"dAlpha_{tag}"] = delta(neu, rec, "alpha", late)
            row[f"dHit_{tag}"] = delta(beh, rec, "target_hit", late)
            row[f"dRT_{tag}"] = delta(beh, rec, "mean_rt", late)
        per.append(row)
    P = pd.DataFrame(per)

    print("PER-RECORDING (last-two hard blocks 6,7 minus early hard blocks 2,3); "
          "flag: BAD = accuracy dropped >0.05, with RT type):")
    print(f"{'rec':12}{'dBeta':>8}{'dAlpha':>8}{'dHit':>8}{'dRT':>8}   flag")
    for _, r in P.iterrows():
        flag = ""
        if r["dHit_last2"] < -0.05:
            flag = "BAD-careless(fast)" if r["dRT_last2"] < 0 else "BAD-disengaged(slow)"
        print(f"{r['rec']:12}{r['dBeta_last2']:+8.2f}{r['dAlpha_last2']:+8.2f}"
              f"{r['dHit_last2']:+8.2f}{r['dRT_last2']:+8.2f}   {flag}")

    from scipy.stats import mannwhitneyu
    out = {}
    print("\nCORRELATIONS across recordings (Spearman r, p). Bad behaviour = accuracy drop (either RT "
          "direction); RT change magnitude |dRT| captures fast OR slow:")
    for tag in ("last2", "last1"):
        out[tag] = {}
        for neu_c in ("dBeta", "dAlpha"):
            specs = [("dHit", "accuracy(KEY: neg=habituation->worse)"),
                     ("dRT", "RT signed"), ("absdRT", "|RT change| (any shift)")]
            for beh_c, lab in specs:
                a = P[f"{neu_c}_{tag}"].to_numpy()
                b = (np.abs(P[f"dRT_{tag}"]) if beh_c == "absdRT" else P[f"{beh_c}_{tag}"]).to_numpy()
                m = np.isfinite(a) & np.isfinite(b)
                r, p = spearmanr(a[m], b[m])
                out[tag][f"{neu_c}_vs_{beh_c}"] = {"r": round(float(r), 3), "p": round(float(p), 3),
                                                   "n": int(m.sum())}
                print(f"  [{tag}] {neu_c} vs {beh_c:6} ({lab:42}): r={r:+.3f} p={p:.3f} n={int(m.sum())}")

    # bad behaviour = accuracy dropped (RT-agnostic). Do those recordings habituate MORE neurally?
    print("\nDo the accuracy-DROP recordings show BIGGER neural habituation? (Mann-Whitney)")
    bad = P["dHit_last2"] < -0.05
    for neu_c in ("dBeta", "dAlpha"):
        g_bad = P.loc[bad, f"{neu_c}_last2"].dropna(); g_ok = P.loc[~bad, f"{neu_c}_last2"].dropna()
        try:
            u, pu = mannwhitneyu(g_bad, g_ok)
        except Exception:
            pu = np.nan
        out.setdefault("badsplit", {})[neu_c] = {
            "bad_median": round(float(g_bad.median()), 3), "ok_median": round(float(g_ok.median()), 3),
            "p": round(float(pu), 3) if pu == pu else None, "n_bad": int(len(g_bad)), "n_ok": int(len(g_ok))}
        print(f"  {neu_c}: accuracy-drop recs median {g_bad.median():+.2f} (n={len(g_bad)}) vs "
              f"others {g_ok.median():+.2f} (n={len(g_ok)})  p={pu:.3f}")
    # type breakdown among accuracy-drop recordings
    fast_bad = P[(P["dHit_last2"] < -0.05) & (P["dRT_last2"] < 0)]
    slow_bad = P[(P["dHit_last2"] < -0.05) & (P["dRT_last2"] > 0)]
    out["bad_types_last2"] = {"n_total_bad": int(bad.sum()),
                              "fast_careless": {"n": len(fast_bad), "recs": list(fast_bad["rec"])},
                              "slow_disengaged": {"n": len(slow_bad), "recs": list(slow_bad["rec"])}}
    print(f"\n  accuracy-drop recordings: {int(bad.sum())}/{len(P)} "
          f"({len(fast_bad)} fast/careless, {len(slow_bad)} slow/disengaged)")
    json.dump(out, open(HERE / "_neural_beh_corr.json", "w"), indent=2)
    P.to_csv(HERE / "_neural_beh_corr.csv", index=False)
    print("\nsaved _neural_beh_corr.json, _neural_beh_corr.csv")


if __name__ == "__main__":
    main()
