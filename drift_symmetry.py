"""drift_symmetry.py

Is the within-session drift SYMMETRIC (both conditions drift together, gap preserved) or ASYMMETRIC
(High habituates toward Easy, gap shrinks)? For posterior alpha and fronto-central low-beta, split
each recording into its FIRST half and SECOND half of blocks (each half has both Easy and High under
the E,H,H,E,E,H,H,E design), and measure per recording:
  gap_early = mean(High) - mean(Easy) in the first half
  gap_late  = mean(High) - mean(Easy) in the second half
  dEasy = Easy_late - Easy_early     dHard = High_late - High_early
Aggregated across recordings (Wilcoxon across subjects, overall and per task). Absolute dB values
(no z-norm), so real drift is visible. NON-DESTRUCTIVE, read-only. -> prints a table.
"""
import sys
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import stage_harness as H

FEATS = [("posterior_alpha", "workload_posterior_alpha_power"),
         ("low_beta", "workload_low_beta_power")]


def analyse(recs, fi):
    rows = []  # (task, gap_early, gap_late, dEasy, dHard, Ee, He, El, Hl)
    for (s, ses, t), (X, y, blk) in recs.items():
        order = np.argsort(blk)
        n = len(order)
        if n < 4:
            continue
        h = n // 2
        first, second = order[:h], order[h:]

        def cond_mean(idx, cls):
            v = [X[i, fi] for i in idx if y[i] == cls]
            return np.mean(v) if v else np.nan
        Ee, He = cond_mean(first, 0), cond_mean(first, 1)
        El, Hl = cond_mean(second, 0), cond_mean(second, 1)
        if not all(np.isfinite([Ee, He, El, Hl])):
            continue
        rows.append((t, He - Ee, Hl - El, El - Ee, Hl - He, Ee, He, El, Hl))
    return rows


def summarise(rows, label):
    a = np.array([[r[1], r[2], r[3], r[4]] for r in rows], float)
    ge, gl, de, dh = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    narrowing = np.abs(gl) - np.abs(ge)  # >0 means gap WIDENS, <0 means NARROWS
    try:
        p_gap = wilcoxon(np.abs(gl), np.abs(ge)).pvalue
    except Exception:
        p_gap = np.nan
    try:
        p_de = wilcoxon(de).pvalue
        p_dh = wilcoxon(dh).pvalue
    except Exception:
        p_de = p_dh = np.nan
    print(f"\n[{label}]  n={len(rows)} recordings")
    print(f"  gap High-Easy   early = {ge.mean():+.3f}   late = {gl.mean():+.3f}   dB")
    print(f"  |gap| change late-vs-early = {narrowing.mean():+.3f} dB  "
          f"(<0 = NARROWS)   Wilcoxon p={p_gap:.3f}")
    print(f"  Easy drift  dEasy = {de.mean():+.3f} dB (p={p_de:.3f}) | "
          f"High drift  dHard = {dh.mean():+.3f} dB (p={p_dh:.3f})")
    print(f"  -> {'SYMMETRIC (dEasy~=dHard)' if abs(de.mean()-dh.mean())<0.05 else 'ASYMMETRIC'}; "
          f"gap {'narrows' if narrowing.mean()<0 else 'widens/stable'}")


def pack(rows):
    a = np.array([[r[1], r[2], r[3], r[4]] for r in rows], float)
    ge, gl, de, dh = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    def wp(x, y=None):
        try:
            return round(float(wilcoxon(x, y).pvalue), 3) if y is not None else round(float(wilcoxon(x).pvalue), 3)
        except Exception:
            return None
    return {"n": len(rows), "gap_early": round(float(ge.mean()), 3), "gap_late": round(float(gl.mean()), 3),
            "dEasy": round(float(de.mean()), 3), "dHard": round(float(dh.mean()), 3),
            "p_gap_narrow": wp(np.abs(gl), np.abs(ge)), "p_dEasy": wp(de), "p_dHard": wp(dh)}


def main():
    import json
    from pathlib import Path
    recs, cols = H.load("block", "eeg", return_blocks=True)
    out = {}
    for name, col in FEATS:
        fi = cols.index(col)
        rows = analyse(recs, fi)
        out[name] = {"all": pack(rows)}
        summarise(rows, f"{name} - ALL tasks")
        for t in H.TASKS:
            rt = [r for r in rows if r[0] == t]
            if rt:
                out[name][t] = pack(rt)
                summarise(rt, f"{name} - {t}")
    Path(r"C:\Users\USER\PycharmProjects\off_line_model\_drift_symmetry.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("\nsaved _drift_symmetry.json")


if __name__ == "__main__":
    main()
