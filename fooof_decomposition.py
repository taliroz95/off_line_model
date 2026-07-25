"""fooof_decomposition.py

Parameterize the EEG power spectrum into APERIODIC (1/f) + PERIODIC (oscillatory peaks)
with FOOOF, per subject x task x condition, on the section-42 preprocessed data.

Outputs:
  * proper peak-removed aperiodic EXPONENT, Easy vs High per task (paired across subjects);
  * per-band PERIODIC (aperiodic-removed) power for theta/alpha/low-beta, Easy vs High;
  * a 4-panel figure (one per task) of the group-mean FLATTENED spectrum (data minus the
    aperiodic fit) for Easy and High, with theta/alpha/low-beta highlighted - so you can see
    whether each oscillatory peak goes UP or DOWN under load.

The PSD per subject x task x condition is the same whole-head Welch PSD as section 44
(8 s windows, 62-channel mean, both sessions pooled, window-weighted). FOOOF is fit on each
subject's own raw PSD (no normalization needed: the exponent is a slope and the periodic peak
power is height ABOVE that subject's own aperiodic background, both amplitude-invariant).
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fooof import FOOOF

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import aperiodic_1f_plot as A    # reuse recording_psd_by_condition / TASKS / CONDS / PRE
import extract_eeg_25062026 as E

FIT_RANGE = (2.0, 35.0)          # avoid the 0.5-40 Hz filter roll-off near 40
BANDS = [("theta", 4.0, 8.0, "#41ab5d"), ("alpha", 8.0, 13.0, "#969696"),
         ("low-beta", 13.0, 20.0, "#807dba")]
TASK_LABEL = A.TASK_LABEL
OUT_PNG = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_fooof_periodic_4panel.png")


def fit_one(freqs, psd):
    """Fit FOOOF; return (exponent, fit_freqs, flattened_spectrum_log10) or None."""
    fm = FOOOF(peak_width_limits=[1.0, 8.0], max_n_peaks=6, min_peak_height=0.05,
               aperiodic_mode="fixed", verbose=False)
    try:
        fm.fit(np.asarray(freqs, float), np.asarray(psd, float), list(FIT_RANGE))
    except Exception:
        return None
    exp = fm.get_params("aperiodic_params", "exponent")
    flat = fm.power_spectrum - fm._ap_fit          # log10 oscillatory residual above 1/f
    return float(exp), fm.freqs.copy(), flat.copy()


def band_power(fit_freqs, flat, lo, hi):
    m = (fit_freqs >= lo) & (fit_freqs < hi)
    return float(np.mean(flat[m])) if m.any() else np.nan


def main():
    # accumulate window-weighted PSD per subject x task x condition (as in section 44)
    acc = defaultdict(lambda: defaultdict(lambda: [None, 0]))
    freqs_ref = None
    fifs = sorted(A.PRE.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
    print(f"{len(fifs)} recordings - computing PSDs...")
    for i, fif in enumerate(fifs, 1):
        try:
            subject, task, out, freqs = A.recording_psd_by_condition(fif)
        except Exception as exc:
            print(f"  skip {fif.name}: {exc}"); continue
        if freqs is None:
            continue
        freqs_ref = freqs
        for cond, (psd, nw) in out.items():
            slot = acc[(task, cond)][subject]
            slot[0] = psd * nw if slot[0] is None else slot[0] + psd * nw
            slot[1] += nw
        if i % 24 == 0:
            print(f"  {i}/{len(fifs)}")
    freqs = freqs_ref

    # FOOOF fit per subject x task x condition
    res = defaultdict(dict)   # (task,cond) -> {subject: dict(exp, flat, theta, alpha, lowbeta)}
    fit_freqs = None
    for (task, cond), subs in acc.items():
        for s, (psum, nw) in subs.items():
            if nw <= 0:
                continue
            r = fit_one(freqs, psum / nw)
            if r is None:
                continue
            exp, ff, flat = r
            fit_freqs = ff
            res[(task, cond)][s] = dict(
                exp=exp, flat=flat,
                theta=band_power(ff, flat, 4, 8),
                alpha=band_power(ff, flat, 8, 13),
                lowbeta=band_power(ff, flat, 13, 20))

    # ---- stats: paired Easy vs High per task ----
    def paired(task, key):
        e = res[(task, "easy")]; h = res[(task, "hard")]
        subs = sorted(set(e) & set(h), key=E.subject_number)
        ev = np.array([e[s][key] for s in subs]); hv = np.array([h[s][key] for s in subs])
        ok = np.isfinite(ev) & np.isfinite(hv)
        ev, hv = ev[ok], hv[ok]
        p = np.nan
        if len(ev) >= 3 and np.any(ev != hv):
            try:
                p = wilcoxon(ev, hv).pvalue
            except Exception:
                p = np.nan
        return ev.mean(), hv.mean(), hv.mean() - ev.mean(), len(ev), p

    print("\n=== APERIODIC EXPONENT (peak-removed) Easy vs High ===")
    exp_rows = {}
    for task in A.TASKS:
        me, mh, d, n, p = paired(task, "exp")
        exp_rows[task] = (me, mh, d, n, p)
        print(f"  {task:<9} Easy {me:+.3f}  High {mh:+.3f}  d {d:+.3f}  n={n}  p={p:.3f}")

    print("\n=== PERIODIC (aperiodic-removed) band power Easy vs High  [log10 above 1/f] ===")
    band_rows = {}
    for task in A.TASKS:
        for key in ("theta", "alpha", "lowbeta"):
            me, mh, d, n, p = paired(task, key)
            band_rows[(task, key)] = (me, mh, d, n, p)
            arrow = "UP" if d > 0 else "DOWN"
            print(f"  {task:<9} {key:<8} Easy {me:+.3f} High {mh:+.3f}  d {d:+.3f} ({arrow})  p={p:.3f}")

    # ---- 4-panel figure: group-mean flattened spectra, Easy vs High, bands highlighted ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    cc = {"easy": "#2c7fb8", "hard": "#d95f0e"}
    for ax, task in zip(axes.ravel(), A.TASKS):
        for cond, clabel in (("easy", "Easy"), ("hard", "High")):
            subs = res[(task, cond)]
            if not subs:
                continue
            M = np.vstack([subs[s]["flat"] for s in subs])
            m = M.mean(0); sem = M.std(0, ddof=1) / np.sqrt(len(subs))
            ax.fill_between(fit_freqs, m - sem, m + sem, color=cc[cond], alpha=0.20, lw=0)
            ax.plot(fit_freqs, m, color=cc[cond], lw=1.9, label=f"{clabel} (n={len(subs)})")
        for name, lo, hi, col in BANDS:
            ax.axvspan(lo, hi, color=col, alpha=0.13, lw=0)
            ax.text((lo + hi) / 2, ax.get_ylim()[1], name, ha="center", va="top",
                    fontsize=8, color=col)
        ax.axhline(0, color="0.4", lw=0.8, ls="--")
        ax.set_xlim(*FIT_RANGE)
        ax.set_title(TASK_LABEL[task], fontsize=11)
        ax.grid(True, ls=":", lw=0.4, alpha=0.5)
        ax.legend(fontsize=8, loc="upper right")
    for ax in axes[-1, :]:
        ax.set_xlabel("Frequency (Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Oscillatory power above 1/f  (log10)")
    fig.suptitle("Periodic (aperiodic-removed) EEG spectra: Easy vs High, per task\n"
                 "FOOOF flattened spectrum (data minus the aperiodic fit); group mean of "
                 f"{12} subjects, shaded +/-1 SEM; bands highlighted", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"\nsaved {OUT_PNG}")

    # dump numbers for the doc writer
    import json
    payload = {
        "exponent": {t: {"easy": exp_rows[t][0], "high": exp_rows[t][1],
                         "delta": exp_rows[t][2], "n": exp_rows[t][3], "p": exp_rows[t][4]}
                     for t in A.TASKS},
        "bands": {f"{t}|{k}": {"easy": band_rows[(t, k)][0], "high": band_rows[(t, k)][1],
                               "delta": band_rows[(t, k)][2], "p": band_rows[(t, k)][4]}
                  for t in A.TASKS for k in ("theta", "alpha", "lowbeta")},
    }
    Path("_fooof_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("saved _fooof_results.json")


if __name__ == "__main__":
    main()
