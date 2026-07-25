"""loso_source_size.py

Source-size control for section 63: is the LOSO-vs-cross-session level difference a DOMAIN effect or a
TRAINING-SET-SIZE effect? Cross-session trains on ~8 blocks (one other session); LOSO on ~88 (11 other
subjects). Here we vary the number of source SUBJECTS pooled for LOSO (1,2,3,5,8,11) and see whether
LOSO accuracy climbs from ~cross-session level (few sources) to the full-LOSO level (many sources).

Reuses the leak-free machinery of calibration_benchmark (block-level, per-recording centering, K=0 cold
start / K=2 with calibration). Overall and n-back. NON-DESTRUCTIVE.
"""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import calibration_benchmark as CB
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
TASKS = CB.TASKS
NSRC = [1, 2, 3, 5, 8, 11]
KS_SHOW = [0, 2]
R_OUTER = 10
rng = np.random.default_rng(1)


def loso_nsrc(recs, n_src, task_filter=None):
    ses = {(s, t): v for (s, sess, t), v in recs.items() if sess == "ses-a"}
    out = {k: [] for k in KS_SHOW}
    tasks = TASKS if task_filter is None else [task_filter]
    for t in tasks:
        subs = sorted({s for (s, tt) in ses if tt == t}, key=E.subject_number)
        for target in subs:
            others = [s for s in subs if s != target]
            if len(others) < n_src:
                continue
            Xt, yt = ses[(target, t)]
            for _ in range(R_OUTER):
                chosen = rng.choice(len(others), n_src, replace=False)
                src_list = [ses[(others[i], t)] for i in chosen]
                o = CB.one_target(src_list, Xt, yt)
                for k in KS_SHOW:
                    if o[k]:
                        out[k].append(np.mean(o[k]))
    return {k: round(float(np.mean(v)), 3) if v else None for k, v in out.items()}


def main():
    recs = CB.load("eeg")
    cal = json.load(open(HERE / "_calibration_results.json"))["eeg"]
    curves = {"overall": {k: [] for k in KS_SHOW}, "nback": {k: [] for k in KS_SHOW}}
    for n in NSRC:
        ov = loso_nsrc(recs, n, None)
        nb = loso_nsrc(recs, n, "nback")
        for k in KS_SHOW:
            curves["overall"][k].append(ov[k]); curves["nback"][k].append(nb[k])
        print(f"n_src={n:2d}  overall K0={ov[0]} K2={ov[2]}   nback K0={nb[0]} K2={nb[2]}")

    ref = {"overall": cal["overall"], "nback": cal["by_task"]["nback"]}
    print("\ncross-session reference  overall K0=%s K2=%s | nback K0=%s K2=%s" % (
        ref["overall"]["cross_session"]["0"], ref["overall"]["cross_session"]["2"],
        ref["nback"]["cross_session"]["0"], ref["nback"]["cross_session"]["2"]))
    json.dump({"nsrc": NSRC, "curves": curves, "cross_session_ref":
               {g: {"K0": ref[g]["cross_session"]["0"], "K2": ref[g]["cross_session"]["2"]}
                for g in ("overall", "nback")}},
              open(HERE / "_loso_source_size.json", "w"), indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, g, title in ((axes[0], "overall", "All tasks"), (axes[1], "nback", "n-back")):
        for k, c, lab in ((0, "#C0504D", "LOSO cold start (K=0)"), (2, "#7030A0", "LOSO + 2 calib (K=2)")):
            ax.plot(NSRC, curves[g][k], "-o", color=c, lw=2.2, ms=7, label=lab)
        cs0 = ref[g]["cross_session"]["0"]; cs2 = ref[g]["cross_session"]["2"]
        ax.axhline(cs0, color="#4472C4", ls="--", lw=1.6, label=f"cross-session K=0 ({cs0:.2f})")
        ax.axhline(cs2, color="#4472C4", ls=":", lw=1.6, label=f"cross-session K=2 ({cs2:.2f})")
        ax.axhline(0.5, color="0.6", ls=":", lw=1.0)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of source subjects pooled for LOSO", fontsize=11)
        ax.set_xticks(NSRC); ax.grid(alpha=0.25); ax.tick_params(labelsize=10)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("Block-level balanced accuracy", fontsize=11)
    fig.suptitle("LOSO accuracy vs number of source subjects: the LOSO/cross-session gap is "
                 "training-set SIZE, not domain", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(HERE / "_loso_source_size.png", dpi=200)
    print("\nsaved _loso_source_size.json + _loso_source_size.png")


if __name__ == "__main__":
    main()
