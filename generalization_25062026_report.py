"""generalization_25062026_report.py

Drives the §42 comparison. Runs the 4 generalization regimes (within-subject block-CV,
cross-subject LOSO, cross-task LOTO, cross-session) for each feature set
{eeg, physio, both} on:
   OLD features = features_eeg_rest + features_physio_rest_ecgclean   (scipy Welch, no EOG)
   NEW features = features_eeg_25062026 + features_physio_25062026    (MNE Welch, 100% nk,
                                                                       + kept-EOG ocular feats)
plus a NEW "physio without EOG" variant (drops eog_* columns) to isolate the EOG contribution.

Identical leak-free SVM pipeline for every cell, so OLD vs NEW and with/without-EOG are
apples-to-apples. Writes _gen42_results.json + comparison PNGs. Numbers first, then the
append_section42.py writer reads the JSON (never pre-write conclusions).
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import within_subject_blockcv as W
import generalization_25062026 as G   # imports W; defines cross_gen/loso/loto/cross_session

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
OLD = (W.OUTPUT_ROOT / "features_eeg_rest", W.OUTPUT_ROOT / "features_physio_rest_ecgclean")
NEW = (W.OUTPUT_ROOT / "features_eeg_25062026", W.OUTPUT_ROOT / "features_physio_25062026")


def _indices(recs):
    idx = {(d["subject"], d["task"]): d for d in recs if d["session"] == "ses-a"}
    idx_bs = {(d["subject"], d["task"], d["session"]): d for d in recs}
    return idx, idx_bs


def _within(recs):
    vals = []
    for d in recs:
        r = W.within_subject_block_cv(d)
        if not r.get("error"):
            vals.append(r["linear_balanced_accuracy"])
    return float(np.mean(vals)) if vals else float("nan")


def compute_regimes(eegdir, physdir, feature_set, drop_eog=False):
    """Return dict of numbers for one (feature_set) on one feature folder pair."""
    W.EEG_DIR, W.PHYSIO_DIR = eegdir, physdir
    W.FEATURE_SET = feature_set
    recs = G.load_all()
    if drop_eog:
        for d in recs:
            if d.get("phys_df") is not None:
                eog = [c for c in d["phys_df"].columns if c.startswith("eog_")]
                if eog:
                    d["phys_df"] = d["phys_df"].drop(columns=eog)
    idx, idx_bs = _indices(recs)
    out = {"n_recordings": len(recs), "within_block_cv_linear": _within(recs)}
    for level in ("trial", "block"):
        s = G.loso(idx, level); t = G.loto(idx, level); c = G.cross_session(idx_bs, level)
        out[f"loso_{level}"] = {"lin": s[0], "rbf": s[1], "folds": s[2]}
        out[f"loto_{level}"] = {"lin": t[0], "rbf": t[1], "folds": t[2]}
        out[f"xsession_{level}"] = {"lin": c[0], "rbf": c[1], "folds": c[2]}
    return out


def main():
    results = {}
    configs = [
        ("OLD", OLD, "eeg", False), ("OLD", OLD, "physio", False), ("OLD", OLD, "both", False),
        ("NEW", NEW, "eeg", False), ("NEW", NEW, "physio", False), ("NEW", NEW, "both", False),
        ("NEW", NEW, "physio_no_eog", True), ("NEW", NEW, "both_no_eog", True),
    ]
    for tag, (eegd, physd), fs, drop in configs:
        fs_load = fs.replace("_no_eog", "")
        print(f"\n=== {tag} / {fs} ===")
        try:
            res = compute_regimes(eegd, physd, fs_load, drop_eog=drop)
        except Exception as exc:
            print(f"  FAILED: {exc}")
            res = {"error": str(exc)}
        results[f"{tag}_{fs}"] = res
        if "error" not in res:
            print(f"  within {res['within_block_cv_linear']:.3f} | "
                  f"LOSO(block) {res['loso_block']['lin']:.3f} | "
                  f"LOTO(block) {res['loto_block']['lin']:.3f} | "
                  f"x-session(block) {res['xsession_block']['lin']:.3f} | "
                  f"n={res['n_recordings']}")

    out_json = HERE / "_gen42_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")

    _plot_old_vs_new(results)
    _plot_eog(results)


def _block_lin(res, regime):
    if "error" in res:
        return np.nan
    if regime == "within":
        return res["within_block_cv_linear"]
    return res[f"{regime}_block"]["lin"]


def _plot_old_vs_new(results):
    regimes = [("within", "within\nblock-CV"), ("loso", "LOSO"), ("loto", "LOTO"),
               ("xsession", "x-session")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, fs in zip(axes, ["eeg", "physio", "both"]):
        old = [_block_lin(results.get(f"OLD_{fs}", {}), r) for r, _ in regimes]
        new = [_block_lin(results.get(f"NEW_{fs}", {}), r) for r, _ in regimes]
        x = np.arange(len(regimes)); w = 0.38
        ax.bar(x - w / 2, old, w, label="OLD (scipy, no EOG)", color="#9ecae1")
        ax.bar(x + w / 2, new, w, label="NEW (MNE, nk, +EOG)", color="#3182bd")
        ax.axhline(0.5, ls="--", lw=1, color="grey")
        ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=8)
        ax.set_title(fs.upper()); ax.set_ylim(0.40, 0.70)
    axes[0].set_ylabel("block-level linear balanced acc")
    axes[-1].legend(fontsize=7, loc="upper right")
    fig.suptitle("OLD vs NEW pipeline by feature set (block-level, leak-free)")
    fig.tight_layout()
    fig.savefig(HERE / "_gen42_old_vs_new.png", dpi=150)
    plt.close(fig)


def _plot_eog(results):
    regimes = [("within", "within"), ("loso", "LOSO"), ("loto", "LOTO"), ("xsession", "x-session")]
    full = [_block_lin(results.get("NEW_physio", {}), r) for r, _ in regimes]
    noeog = [_block_lin(results.get("NEW_physio_no_eog", {}), r) for r, _ in regimes]
    x = np.arange(len(regimes)); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - w / 2, noeog, w, label="physio WITHOUT EOG", color="#fdae6b")
    ax.bar(x + w / 2, full, w, label="physio WITH EOG", color="#e6550d")
    ax.axhline(0.5, ls="--", lw=1, color="grey")
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(0.40, 0.65); ax.set_ylabel("block-level linear balanced acc")
    ax.set_title("Does keeping the eye ICs as EOG features help? (NEW physio)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "_gen42_eog_contribution.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
