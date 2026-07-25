"""block8_reversion.py

Tests the user's observation: under the E,H,H,E,E,H,H,E order, does the LAST Easy block (position 8)
revert back toward the FIRST Easy block (position 1) - against the rising trend of the middle Easy
blocks (positions 4,5) - and is that reversion real in INDIVIDUAL recordings or only in the
over-all-subjects average? If block 8 reverts, it drags the second-half Easy mean down and can
manufacture the apparent High>Easy drift asymmetry.

For posterior alpha, fronto-central low-beta and frontal-midline theta, restricted to the standard
8-block recordings (last block is Easy). Per-recording z-scored block series so trajectories are
comparable. Outputs stats (_block8_reversion.json) + a figure (_block8_reversion.png). NON-DESTRUCTIVE.
"""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import stage_harness as H

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
FEATS = [("workload_posterior_alpha_power", "posterior alpha"),
         ("workload_low_beta_power", "fronto-central low-beta"),
         ("workload_frontal_theta_power", "frontal-midline theta")]


def series8(recs, fi):
    """z-scored 8-value series per recording (blocks ordered), only standard 8-block, last block Easy."""
    out = []
    for (s, ses, t), (X, y, blk) in recs.items():
        order = np.argsort(blk)
        if len(order) != 8:
            continue
        yo = y[order]
        # standard alternating design: Easy at ordinal 1,4,5,8 (0-idx 0,3,4,7), last block Easy
        if yo[7] != 0:
            continue
        v = X[order, fi].astype(float)
        z = (v - v.mean()) / (v.std() + 1e-9)
        out.append((t, z, yo))
    return out


def main():
    recs, cols = H.load("block", "eeg", return_blocks=True)
    res = {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for j, (col, name) in enumerate(FEATS):
        fi = cols.index(col)
        S = series8(recs, fi)
        Z = np.array([z for _, z, _ in S])          # n x 8 (z-scored)
        yo = S[0][2]                                  # design labels (same for all standard recs)
        easy_pos = [p for p in range(8) if yo[p] == 0]   # [0,3,4,7]
        # --- block-8 reversion statistic per recording ---
        # fit trend over the first 3 Easy blocks (pos 1,4,5 = idx 0,3,4), predict the last Easy (idx 7)
        xe = np.array(easy_pos[:-1], float)          # [0,3,4]
        xlast = easy_pos[-1]                          # 7
        resid, drop, closer = [], [], []
        for z in Z:
            a, b = np.polyfit(xe, z[easy_pos[:-1]], 1)   # line through first 3 easy
            pred = a * xlast + b
            resid.append(z[xlast] - pred)                # <0 = block8 below trend (reverts / harder-looking)
            drop.append(z[easy_pos[-1]] - z[easy_pos[-2]])  # pos8 - pos5
            closer.append(abs(z[xlast] - z[easy_pos[0]]) < abs(z[easy_pos[-2]] - z[easy_pos[0]]))
        resid = np.array(resid); drop = np.array(drop)
        # --- section-73 asymmetry with vs without block 8 ---
        # dEasy_incl8 = mean(pos5,pos8)-mean(pos1,pos4); dEasy_excl8 = pos5-mean(pos1,pos4)
        dE_in = Z[:, [4, 7]].mean(1) - Z[:, [0, 3]].mean(1)
        dE_ex = Z[:, 4] - Z[:, [0, 3]].mean(1)
        dH = Z[:, [5, 6]].mean(1) - Z[:, [1, 2]].mean(1)
        res[name] = {
            "n": len(Z),
            "resid_mean": round(float(resid.mean()), 3),
            "resid_frac_negative": round(float((resid < 0).mean()), 3),
            "p_resid": round(float(wilcoxon(resid).pvalue), 4) if len(resid) > 5 else None,
            "drop_pos8_minus_pos5_mean": round(float(drop.mean()), 3),
            "frac_block8_closer_to_first": round(float(np.mean(closer)), 3),
            "asym_incl8": round(float((dH - dE_in).mean()), 3),
            "asym_excl8": round(float((dH - dE_ex).mean()), 3),
            "dEasy_incl8": round(float(dE_in.mean()), 3),
            "dEasy_excl8": round(float(dE_ex.mean()), 3),
            "dHard": round(float(dH.mean()), 3),
        }
        # --- top row: trajectories (spaghetti + group mean, condition-colored markers) ---
        ax = axes[0, j]
        xs = np.arange(1, 9)
        for z in Z:
            ax.plot(xs, z, color="0.8", lw=0.6, alpha=0.5, zorder=1)
        m = Z.mean(0); sem = Z.std(0) / np.sqrt(len(Z))
        ax.plot(xs, m, "-", color="0.15", lw=2.5, zorder=3)
        ax.fill_between(xs, m - sem, m + sem, color="0.5", alpha=0.3, zorder=2)
        for p in range(8):
            ax.scatter(p + 1, m[p], s=90, zorder=4,
                       color=("#4472C4" if yo[p] == 0 else "#C0504D"),
                       edgecolor="k", linewidth=0.8)
        ax.axvline(8, color="0.7", ls=":", lw=1)
        ax.set_title(f"{name}\n(blue=Easy, red=Hard; block 8 = last Easy)", fontsize=11)
        ax.set_xlabel("block position (1-8)"); ax.set_ylabel("z (within recording)")
        ax.set_xticks(xs); ax.grid(alpha=0.2)
        # --- bottom row: per-recording block-8 residual distribution ---
        ax2 = axes[1, j]
        ax2.hist(resid, bins=18, color="#8064A2", alpha=0.85, edgecolor="w")
        ax2.axvline(0, color="k", ls="--", lw=1.2)
        ax2.axvline(resid.mean(), color="#C0504D", lw=2,
                    label=f"mean {resid.mean():+.2f}\n{(resid<0).mean()*100:.0f}% revert")
        ax2.set_title(f"{name}: block-8 residual from Easy trend", fontsize=10)
        ax2.set_xlabel("block-8 value minus extrapolated Easy trend (z)")
        ax2.set_ylabel("recordings"); ax2.legend(fontsize=9); ax2.grid(alpha=0.2)
    fig.suptitle("Does the last Easy block (position 8) revert toward the first Easy block? "
                 "(gray = individual recordings)", fontsize=13.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(HERE / "_block8_reversion.png", dpi=170); plt.close(fig)
    (HERE / "_block8_reversion.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for name, r in res.items():
        print(f"\n[{name}]  n={r['n']}")
        print(f"  block-8 residual from Easy trend: mean {r['resid_mean']:+.3f} "
              f"({r['resid_frac_negative']*100:.0f}% of recordings revert, p={r['p_resid']})")
        print(f"  block8-block5 drop: {r['drop_pos8_minus_pos5_mean']:+.3f}; "
              f"block8 closer to first-Easy than block5 is: {r['frac_block8_closer_to_first']*100:.0f}%")
        print(f"  sec-73 asymmetry (dHard-dEasy):  WITH block8 {r['asym_incl8']:+.3f}  ->  "
              f"WITHOUT block8 {r['asym_excl8']:+.3f}   "
              f"(dEasy {r['dEasy_incl8']:+.3f}->{r['dEasy_excl8']:+.3f}, dHard {r['dHard']:+.3f})")
    print("\nsaved _block8_reversion.json, _block8_reversion.png")


if __name__ == "__main__":
    main()
