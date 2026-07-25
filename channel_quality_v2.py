"""channel_quality_v2.py  (NEW, standalone, importable; no side effects)  2026-07-10

Improved per-recording GSR/ECG channel-quality scoring, built after the per-recording plot audit
(_channel_plots/) exposed three failures of the autocorr-only / regularity metric:
  * GSR ignored AMPLITUDE, so it kept a dead ~1e-9 S GSR2 over the real ~1e-6 S GSR1 in switch_01a.
  * GSR over-flagged real traces whose ONSET transient sat inside the scored window.
  * GSR MISSED the railing sub-004b (real shape but impossible ~2e-2 S amplitude; high autocorr).
  * ECG scored by RR-regularity / nk quality index, which SATURATE (both leads detect the same beats)
    and cannot separate the cleaner lead from the weaker one.

Fixes:
  GSR usable  <=>  amplitude range in a physiological BAND  AND  onset-trimmed 5 s-lag autocorr high.
  ECG lead    <=>  ranked by ISOELECTRIC-baseline SNR (R height / resting noise BETWEEN beats). A
                   whole-signal MAD noise is contaminated by T-wave/R-wave amplitude and mis-ranked the
                   leads in one session (sub-005b); the between-beats noise is bias-free. ECG1 is the
                   cleaner lead in 92/96 (only sub-002a genuinely favours ECG2).
"""
import numpy as np
import neurokit2 as nk

# --- GSR: real skin conductance ~1-20 microsiemens (1e-6..2e-5 S), slow and smooth ------------------
# A SMOOTH channel (high onset-trimmed autocorr) whose amplitude is outside the ideal band is a
# recoverable multiplicative GAIN error, not corruption -> 'rescale' (down for sub-004b ~2e-2 S; UP for
# the low-amplitude-responder sub-012a ~1e-8 S, which has thousands of distinct levels + ac 0.79-0.95 =
# real GSR, not ADC-floor noise). Only a NON-smooth channel ('oscillatory', e.g. sub-003b no-battery) or
# one below the absolute noise floor ('dead') is unusable.
GSR_MIN_RANGE = 1e-7      # ideal-band lower edge (in-band + smooth = 'ok')
GSR_MAX_RANGE = 1e-3      # ideal-band upper edge
GSR_DEAD_RANGE = 5e-9     # below this = at/near the ADC floor -> 'dead' regardless of smoothness
GSR_AC_THRESH = 0.20      # onset-trimmed 5 s-lag autocorr below -> not smooth (sub-003b oscillates, <=0.08)
GSR_TRIM_SEC = 45.0       # drop the onset (electrode settling / orienting response) before scoring
GSR_WIN_SEC = 180.0       # then score on up to 3 min
GSR_TARGET_RANGE = 1.5e-6  # cohort-median GSR1 range; fallback rescale target when no subject normal exists
# --- ECG: usable iff it yields a plausible, regular HR; rank leads by R-peak SNR --------------------
ECG_WIN_SEC = 180.0       # score ECG on the first 3 min (speed)
ECG_MIN_SNR = 0.0         # ECG corrupt only if NEITHER lead yields a plausible HR (none are, here)
ECG_TIE_MARGIN = 0.10     # prefer ECG1; pick ECG2 only if it is >10% cleaner (dead-even ties -> ECG1)


def gsr_range(sig):
    """Robust dynamic range (p95-p5) of a raw GSR channel, in Siemens."""
    x = np.asarray(sig, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    p5, p95 = np.percentile(x, [5, 95])
    return float(p95 - p5)


def gsr_ac_trim(sig, sfreq):
    """5 s-lag autocorrelation AFTER dropping the first GSR_TRIM_SEC (onset), decimated to ~20 Hz."""
    x = np.asarray(sig, float)
    a = int(GSR_TRIM_SEC * sfreq)
    b = min(x.size, a + int(GSR_WIN_SEC * sfreq))
    seg = x[a:b]
    seg = seg[np.isfinite(seg)]
    if seg.size < int(30 * sfreq):                     # too short after trim -> use whole channel
        seg = x[np.isfinite(x)]
    step = max(1, int(sfreq // 20))
    xd = seg[::step]
    lag = max(1, int(round(5.0 * sfreq / step)))
    if len(xd) <= lag + 2 or np.std(xd) == 0:
        return np.nan
    return float(np.corrcoef(xd[:-lag], xd[lag:])[0, 1])


def gsr_status(sig, sfreq):
    """Classify a raw GSR channel -> (status, range, autocorr):
      'ok'          amplitude in the ideal band AND smooth (usable as-is)
      'rescale'     smooth but amplitude OUT of band (too large or too small) = a recoverable
                    multiplicative GAIN error (usable after multiplying by a gain): sub-004b ~2e-2 S
                    (real SCR shape, scale down) and sub-012a ~1e-8 S (low-responder, scale up)
      'dead'        below the absolute ADC noise floor (disconnected/floating; e.g. GSR2 ~1e-9)
      'oscillatory' NOT smooth (e.g. sub-003b no-battery oscillation), regardless of amplitude
    """
    rng = gsr_range(sig)
    ac = gsr_ac_trim(sig, sfreq)
    smooth = np.isfinite(ac) and ac >= GSR_AC_THRESH
    if not np.isfinite(rng) or rng < GSR_DEAD_RANGE:
        return "dead", rng, ac
    if not smooth:
        return "oscillatory", rng, ac
    if GSR_MIN_RANGE <= rng <= GSR_MAX_RANGE:
        return "ok", rng, ac
    return "rescale", rng, ac


def gsr_quality(sig, sfreq):
    """Selectable score: onset-trimmed 5 s autocorr for a channel that is 'ok' or 'rescale' (both are
    usable), else -inf (a 'dead' or 'oscillatory' channel is never selected and counts as unusable)."""
    status, rng, ac = gsr_status(sig, sfreq)
    return float(ac) if status in ("ok", "rescale") and np.isfinite(ac) else float("-inf")


def ecg_snr(sig, sfreq):
    """Isoelectric-baseline R-peak SNR = median |R-peak amplitude| / median(std of the mid-diastole
    segment [35-60% of each RR] BETWEEN consecutive beats), on the first ECG_WIN_SEC. The between-beats
    noise is NOT contaminated by T-wave / R-wave size (unlike a whole-signal MAD), so it ranks the
    genuinely cleaner lead. Requires >=5 beats and a plausible median HR (40-180 bpm); -inf otherwise.
    Polarity-invariant. Higher = the cleaner lead."""
    try:
        x = np.asarray(sig, float)[: int(ECG_WIN_SEC * float(sfreq))]
        clean = nk.ecg_clean(x, sampling_rate=float(sfreq))
        _, info = nk.ecg_peaks(clean, sampling_rate=float(sfreq), correct_artifacts=True)
        pk = np.asarray(info.get("ECG_R_Peaks", []), int)
        pk = pk[(pk >= 0) & (pk < clean.size)]
        if pk.size < 5:
            return float("-inf")
        rr = np.diff(pk) / float(sfreq)
        hr = 60.0 / np.median(rr)
        if not (40.0 <= hr <= 180.0):
            return float("-inf")
        iso = [np.std(clean[a + int(0.35 * (b - a)): a + int(0.60 * (b - a))])
               for a, b in zip(pk[:-1], pk[1:]) if b - a > 3]
        noise = float(np.median(iso)) if iso else np.nan
        if not np.isfinite(noise) or noise <= 0:
            return float("-inf")
        return float(np.median(np.abs(clean[pk])) / noise)
    except Exception:
        return float("-inf")


def choose_ecg(snr1, snr2):
    """Pick the ECG lead from the two isoelectric SNRs: DEFAULT to ECG1; choose ECG2 only if it is
    decisively (>ECG_TIE_MARGIN) cleaner. So dead-even ties always resolve to ECG1."""
    s1 = snr1 if np.isfinite(snr1) else -np.inf
    s2 = snr2 if np.isfinite(snr2) else -np.inf
    return "ECG2" if s2 > (1.0 + ECG_TIE_MARGIN) * s1 else "ECG1"


# aliases so a preprocessing copy can drop these in for _nk_gsr_quality / _nk_ecg_quality
ecg_quality = ecg_snr
