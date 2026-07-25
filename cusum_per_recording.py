"""cusum_per_recording.py  (NEW FILE)

One panel per n-back recording showing the ONLINE CUSUM difficulty classification from LOW-BETA ONLY:
the low-beta level (raw + 15 s moving average), the CUSUM detections (triangles, direction-coloured),
and the reconstructed difficulty label (red step on the right axis: E/H) over the true difficulty
(background shading: light red = High block). Each title gives that recording's % of the session
classified correctly; the figure title gives the overall mean. Uses (read-only) the change_detect
helpers and the cached traces. NON-DESTRUCTIVE -> _cusum_per_recording.png, _cusum_per_recording.json
"""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import change_detect as CD   # imports helpers + loads the traces (no main() run on import)

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
H_CUSUM = json.load(open(HERE / "_change_detect_results.json"))["beta_only"]["cusum_h"]
K = 0.3


def segments(v):
    segs, pt, py = [], 0.0, v["boundaries"][0]["y_before"]
    for bd in v["boundaries"]:
        segs.append((pt, bd["time_s"], py)); pt, py = bd["time_s"], bd["y_after"]
    segs.append((pt, v["dur_s"], py))
    return segs


def main():
    names = sorted(CD.D.keys())
    accs = {}
    rows, cols = 12, 2
    fig, axes = plt.subplots(rows, cols, figsize=(17, 32))
    for i, name in enumerate(names):
        ax = axes.flat[i]
        v = CD.D[name]
        t = np.asarray(v["t"]); beta = np.asarray(v["beta_db"])
        sig = CD.load_signal(v, combined=False)          # low-beta only: L = -low-beta
        dets = CD.cusum(sig, K, H_CUSUM)
        ts = CD.true_state(v)
        dec = CD.decode_timeline(dets, len(ts), start=int(ts[0]))
        acc = float((dec == ts).mean()); accs[name] = round(acc, 3)
        sm = np.convolve(beta, np.ones(15) / 15, mode="same")
        # true difficulty background (shade the HIGH blocks)
        for s, e, y in segments(v):
            if y == 1:
                ax.axvspan(s, e, color="#F7DEDE", zorder=0)
        ax.plot(t, beta, color="0.8", lw=0.4, zorder=1)
        ax.plot(t, sm, color="#1F3864", lw=1.5, zorder=2)
        for idx, sgn in dets:
            ax.scatter(idx, sm[int(idx)], marker="v" if sgn > 0 else "^", s=45, zorder=5,
                       color=("#C0504D" if sgn > 0 else "#2E7D32"), edgecolor="k", linewidth=0.5)
        ax.set_ylabel("low-beta dB", fontsize=7); ax.tick_params(labelsize=7)
        ax.set_xlim(0, v["dur_s"])
        axr = ax.twinx()
        axr.step(t, dec, where="post", color="#C0504D", lw=1.7, zorder=4)
        axr.set_ylim(-0.35, 1.4); axr.set_yticks([0, 1]); axr.set_yticklabels(["Easy", "High"], fontsize=7)
        ax.set_title(f"{name}:  CUSUM low-beta = {acc*100:.0f}% of session correct", fontsize=9)
        if i >= (rows - 1) * cols:
            ax.set_xlabel("time (s)", fontsize=8)
    mean_acc = float(np.mean(list(accs.values())))
    base = float(np.mean([(CD.true_state(CD.D[n]) == 0).mean() for n in names]))
    handles = [plt.Line2D([0], [0], color="#1F3864", lw=2, label="15 s low-beta (blue), shaded=True High block"),
               plt.Line2D([0], [0], color="#C0504D", lw=2, label="decoded difficulty (right axis E/H)"),
               plt.Line2D([0], [0], marker="v", color="#C0504D", lw=0, label="detected harder"),
               plt.Line2D([0], [0], marker="^", color="#2E7D32", lw=0, label="detected easier")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.997))
    fig.suptitle(f"Online CUSUM difficulty classification per n-back recording (LOW-BETA ONLY) - "
                 f"overall {mean_acc*100:.1f}% of session correct (always-Easy baseline {base*100:.0f}%)",
                 fontsize=13, y=0.999)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(HERE / "_cusum_per_recording.png", dpi=95); plt.close(fig)
    json.dump({"per_recording": accs, "overall_mean": round(mean_acc, 3),
               "baseline_alwaysEasy": round(base, 3), "cusum_h": H_CUSUM},
              open(HERE / "_cusum_per_recording.json", "w"), indent=2)
    print(f"Online CUSUM (low-beta only) difficulty classification, % of session correct:")
    for n in names:
        print(f"  {n:12} {accs[n]*100:5.0f}%")
    print(f"\n  OVERALL MEAN {mean_acc*100:.1f}%   (always-Easy baseline {base*100:.0f}%)")
    print("saved _cusum_per_recording.png, _cusum_per_recording.json")


if __name__ == "__main__":
    main()
