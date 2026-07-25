"""stage_figures.py - PI-ready figures for sections 68-73 from the saved result JSONs.
-> _fig68_extratrees.png, _fig69_appel.png, _fig70_tjm.png, _fig71_maxsource.png,
   _fig72_masking.png, _fig73_drift.png. NON-DESTRUCTIVE."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
BLUE, RED, GREY, PURP, GREEN = "#4472C4", "#C0504D", "#808080", "#8064A2", "#4E9A06"


def L(n):
    return json.load(open(HERE / n))


def chance(ax):
    ax.axhline(0.5, color="0.5", ls=":", lw=1.2, zorder=0)


def fig68():
    S = L("_stage1_results.json")
    regs = [("within", "within-subj"), ("loso", "cross-subj"), ("loto", "cross-task"),
            ("cross_session", "cross-sess")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (w, tt) in zip(axes, [("block", "Block level"), ("trial", "8-second level")]):
        svm = [S[w]["eeg"]["svm"][r] for r, _ in regs]
        et = [S[w]["eeg"]["extratrees"][r] for r, _ in regs]
        x = np.arange(len(regs))
        ax.bar(x - 0.2, svm, 0.4, label="linear SVM", color=BLUE)
        ax.bar(x + 0.2, et, 0.4, label="Extra-Trees", color=RED)
        chance(ax)
        ax.set_xticks(x); ax.set_xticklabels([t for _, t in regs]); ax.set_title(tt)
        ax.set_ylim(0.45, 0.72); ax.grid(axis="y", alpha=0.25)
        for i, (a, b) in enumerate(zip(svm, et)):
            ax.text(i - 0.2, a + 0.005, f"{a:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.2, b + 0.005, f"{b:.2f}", ha="center", fontsize=8)
    axes[0].set_ylabel("balanced accuracy"); axes[0].legend(loc="upper right", fontsize=9)
    fig.suptitle("Extra-Trees vs linear SVM (EEG): the cross-task rescue", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(HERE / "_fig68_extratrees.png", dpi=170)
    plt.close(fig)


def fig69():
    A = L("_appel_results.json")
    ns = ["appel_1", "appel_3", "appel_5", "appel_all"]
    xl = ["n=1", "n=3", "n=5", "n=all"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (w, tt) in zip(axes, [("block", "Block level"), ("trial", "8-second level")]):
        for m, c in [("eeg", BLUE), ("physio", GREEN), ("both", PURP)]:
            ax.plot(range(4), [A[w][m][n] for n in ns], "-o", color=c, lw=2, label=f"{m} (Appel)")
            ax.axhline(A[w][m]["pooled_0"], color=c, ls="--", lw=1.3, alpha=0.8)
        chance(ax)
        ax.set_xticks(range(4)); ax.set_xticklabels(xl); ax.set_title(tt)
        ax.set_ylim(0.48, 0.68); ax.grid(alpha=0.25); ax.set_xlabel("neighbours kept")
    axes[0].set_ylabel("balanced accuracy (cross-subject LOSO)")
    axes[0].legend(fontsize=8, loc="lower right", title="dashed = pooled Extra-Trees")
    fig.suptitle("Appel baseline-similarity voting: n=1 worst, rises to n=all ~= pooled "
                 "(similarity selection doesn't help)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(HERE / "_fig69_appel.png", dpi=170)
    plt.close(fig)


def fig70():
    B = L("_stage2_block_results.json")["block"]
    T = L("_stage2_trial_results.json")["trial"]
    regs = [("loso", "cross-subj"), ("cross_session", "cross-sess"), ("zhou", "cross-task (Zhou)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (src, tt) in zip(axes, [(B, "Block level"), (T, "8-second level")]):
        x = np.arange(len(regs))
        for k, (meth, c, lab) in enumerate([("none", GREY, "none"), ("znorm", BLUE, "z-norm"),
                                            ("tjm", RED, "TJM")]):
            vals = [src["eeg"][r][meth] for r, _ in regs]
            ax.bar(x + (k - 1) * 0.26, vals, 0.26, color=c, label=lab)
        chance(ax)
        ax.set_xticks(x); ax.set_xticklabels([t for _, t in regs]); ax.set_title(tt)
        ax.set_ylim(0.45, 0.73); ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("balanced accuracy (EEG)"); axes[0].legend(fontsize=9)
    fig.suptitle("Transfer Joint Matching vs z-norm (EEG): z-norm wins; TJM only edges at cross-task",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(HERE / "_fig70_tjm.png", dpi=170)
    plt.close(fig)


def fig71():
    S = L("_stage3_results.json")["all_tasks"]
    feats = [("alpha", "post. alpha"), ("beta", "low-beta"), ("scl", "SCL"), ("hr", "HR"),
             ("both", "alpha+SCL")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    x = np.arange(len(feats))
    ax.bar(x - 0.2, [S[f]["block"]["overall"] for f, _ in feats], 0.4, label="block", color=BLUE)
    ax.bar(x + 0.2, [S[f]["trial"]["overall"] for f, _ in feats], 0.4, label="8-sec", color=RED)
    chance(ax)
    ax.set_xticks(x); ax.set_xticklabels([t for _, t in feats]); ax.set_ylim(0.44, 0.68)
    ax.set_ylabel("balanced accuracy"); ax.set_title("Single feature: block beats 8-sec")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    ax2 = axes[1]
    tasks = ["color", "nback", "rotation", "switch"]
    for f, c, lab in [("alpha", BLUE, "alpha"), ("beta", RED, "low-beta")]:
        ax2.plot(range(4), [S[f]["block"]["by_task"][t] for t in tasks], "-o", color=c, label=lab)
    chance(ax2)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(tasks); ax2.set_ylim(0.44, 0.9)
    ax2.set_title("Per task (block): the signal is in n-back"); ax2.legend(); ax2.grid(alpha=0.25)
    fig.suptitle("Maximal-source single-feature cross-subject decoding", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(HERE / "_fig71_maxsource.png", dpi=170)
    plt.close(fig)


def fig72():
    U = L("_stage2_block_results.json")["block"]
    M = L("_stage2_block_masked_results.json")["block"]
    regs = [("loso", "cross-subj"), ("cross_session", "cross-sess")]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    groups = [("physio", "physio"), ("both", "EEG+physio")]
    x = np.arange(len(regs) * len(groups)); labels = []
    i = 0
    for mod, ml in groups:
        for r, rl in regs:
            u, m = U[mod][r]["znorm"], M[mod][r]["znorm"]
            ax.bar(i - 0.2, u, 0.4, color=GREY, label="unmasked" if i == 0 else None)
            ax.bar(i + 0.2, m, 0.4, color=BLUE, label="masked" if i == 0 else None)
            ax.text(i - 0.2, u + 0.004, f"{u:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.2, m + 0.004, f"{m:.2f}", ha="center", fontsize=8)
            labels.append(f"{ml}\n{rl}"); i += 1
    chance(ax)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.45, 0.74)
    ax.set_ylabel("balanced accuracy (z-norm)"); ax.legend()
    ax.set_title("Masking corrupted channels: physio-alone drops, EEG+physio improves")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(HERE / "_fig72_masking.png", dpi=170); plt.close(fig)


def fig73():
    R = L("_drift_symmetry.json")
    tasks = [("all", "all"), ("nback", "n-back"), ("rotation", "rotation"), ("switch", "switch")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (fk, fl) in zip(axes, [("posterior_alpha", "posterior alpha"),
                                   ("low_beta", "fronto-central low-beta")]):
        x = np.arange(len(tasks))
        de = [R[fk][t]["dEasy"] for t, _ in tasks]
        dh = [R[fk][t]["dHard"] for t, _ in tasks]
        ax.bar(x - 0.2, de, 0.4, label="Easy drift", color=BLUE)
        ax.bar(x + 0.2, dh, 0.4, label="High drift", color=RED)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([t for _, t in tasks]); ax.set_title(fl)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("late - early drift (dB)"); axes[0].legend()
    fig.suptitle("Within-session drift by condition: High drifts more than Easy (mainly n-back)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(HERE / "_fig73_drift.png", dpi=170)
    plt.close(fig)


def main():
    for fn in (fig68, fig69, fig70, fig71, fig72, fig73):
        fn(); print("saved", fn.__name__)


if __name__ == "__main__":
    main()
