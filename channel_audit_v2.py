"""channel_audit_v2.py  (NEW - reads raw EDFs read-only; writes only JSON)  2026-07-10

Per-RECORDING GSR/ECG channel audit using the IMPROVED detector (channel_quality_v2): GSR by
amplitude-band + onset-trimmed autocorr; ECG lead by R-peak SNR. For every raw recording it scores
both channels, picks the better, and flags a metric CORRUPT only if BOTH channels are unusable.
Writes _channel_audit_v2.json (per-rec scores/ranges/choice/corrupt) + _channel_corrupt_mask_v2.json
(recordings where a metric is truly corrupt -> physio cols to blank). Same key schema as the v1 audit
(gsr1/gsr2/gsr_best/gsr_corrupt/ecg1/ecg2/ecg_best/ecg_corrupt) plus range/snr extras, so the plotter
reads it directly. sub-006 (ses-a only, excluded from the 96-rec analysis set) is audited but tagged.
NON-DESTRUCTIVE.
"""
import re
import json
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import mne
mne.set_log_level("ERROR")

# ---- inlined metric-based channel detector (STANDALONE; mirrors preprocessing_10072026) ----------
import neurokit2 as nk
GSR_MIN_RANGE, GSR_MAX_RANGE, GSR_DEAD_RANGE = 1e-7, 1e-3, 5e-9
GSR_AC_THRESH, GSR_TRIM_SEC, GSR_WIN_SEC = 0.20, 45.0, 180.0
GSR_TARGET_RANGE = 1.5e-6
ECG_WIN_SEC, ECG_MIN_SNR, ECG_TIE_MARGIN = 180.0, 0.0, 0.10


def gsr_range(sig):
    x = np.asarray(sig, float); x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    p5, p95 = np.percentile(x, [5, 95]); return float(p95 - p5)


def gsr_ac_trim(sig, sfreq):
    x = np.asarray(sig, float)
    a = int(GSR_TRIM_SEC * sfreq); b = min(x.size, a + int(GSR_WIN_SEC * sfreq))
    seg = x[a:b]; seg = seg[np.isfinite(seg)]
    if seg.size < int(30 * sfreq):
        seg = x[np.isfinite(x)]
    step = max(1, int(sfreq // 20)); xd = seg[::step]
    lag = max(1, int(round(5.0 * sfreq / step)))
    if len(xd) <= lag + 2 or np.std(xd) == 0:
        return np.nan
    return float(np.corrcoef(xd[:-lag], xd[lag:])[0, 1])


def gsr_status(sig, sfreq):
    rng = gsr_range(sig); ac = gsr_ac_trim(sig, sfreq)
    smooth = np.isfinite(ac) and ac >= GSR_AC_THRESH
    if not np.isfinite(rng) or rng < GSR_DEAD_RANGE:
        return "dead", rng, ac
    if not smooth:
        return "oscillatory", rng, ac
    if GSR_MIN_RANGE <= rng <= GSR_MAX_RANGE:
        return "ok", rng, ac
    return "rescale", rng, ac


def gsr_quality(sig, sfreq):
    status, rng, ac = gsr_status(sig, sfreq)
    return float(ac) if status in ("ok", "rescale") and np.isfinite(ac) else float("-inf")


def ecg_snr(sig, sfreq):
    try:
        x = np.asarray(sig, float)[: int(ECG_WIN_SEC * float(sfreq))]
        clean = nk.ecg_clean(x, sampling_rate=float(sfreq))
        _, info = nk.ecg_peaks(clean, sampling_rate=float(sfreq), correct_artifacts=True)
        pk = np.asarray(info.get("ECG_R_Peaks", []), int); pk = pk[(pk >= 0) & (pk < clean.size)]
        if pk.size < 5:
            return float("-inf")
        hr = 60.0 / np.median(np.diff(pk) / float(sfreq))
        if not (40.0 <= hr <= 180.0):
            return float("-inf")
        iso = [np.std(clean[a + int(0.35 * (b - a)): a + int(0.60 * (b - a))])
               for a, b in zip(pk[:-1], pk[1:]) if b - a > 3]
        noise = float(np.median(iso)) if iso else np.nan
        return float(np.median(np.abs(clean[pk])) / noise) if np.isfinite(noise) and noise > 0 else float("-inf")
    except Exception:
        return float("-inf")


def choose_ecg(snr1, snr2):
    s1 = snr1 if np.isfinite(snr1) else -np.inf
    s2 = snr2 if np.isfinite(snr2) else -np.inf
    return "ECG2" if s2 > (1.0 + ECG_TIE_MARGIN) * s1 else "ECG1"
# ---------------------------------------------------------------------------------------------------
import extract_physio_25062026 as P            # for FEATURE_COLUMNS (mask cols)

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
RAW = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
GCOLS = [c for c in P.FEATURE_COLUMNS if c.startswith("gsr_")]
ECOLS = [c for c in P.FEATURE_COLUMNS if c.startswith("ecg_")]
ANALYSIS_SUBJECTS = {f"{i:03d}" for i in range(1, 14)} - {"006"}   # 96-rec set excludes sub-006


def label(sub, sess, task):
    tk = "colors" if task == "color" else task
    return f"{tk}_{int(sub):02d}{sess}"


def jnum(x):
    return round(float(x), 3) if np.isfinite(x) else None


def main():
    edfs = sorted(RAW.glob("sub-*/ses-*/eeg/*task-*_eeg.edf"))
    print(f"{len(edfs)} raw recordings")
    out = {}
    # ---- pass 1: score both channels of every recording ------------------------------------------
    for i, f in enumerate(edfs, 1):
        m = re.search(r"sub-(\d+)_ses-([ab])_task-([a-z]+)", f.name)
        sub, sess, task = m.group(1), m.group(2), m.group(3)
        lab = label(sub, sess, task)
        try:
            raw = mne.io.read_raw_edf(str(f), preload=False, verbose="ERROR")
            picks = [c for c in ["GSR1", "GSR2", "ECG1", "ECG2"] if c in raw.ch_names]
            raw.pick(picks).load_data(verbose="ERROR")
            fs = float(raw.info["sfreq"])

            def dat(ch):
                return raw.get_data(picks=ch)[0] if ch in picks else None

            gstat = {ch: gsr_status(dat(ch), fs) if ch in picks else ("dead", np.nan, np.nan)
                     for ch in ["GSR1", "GSR2"]}
            g1s = gsr_quality(dat("GSR1"), fs) if "GSR1" in picks else float("-inf")
            g2s = gsr_quality(dat("GSR2"), fs) if "GSR2" in picks else float("-inf")
            e1s = ecg_snr(dat("ECG1"), fs) if "ECG1" in picks else float("-inf")
            e2s = ecg_snr(dat("ECG2"), fs) if "ECG2" in picks else float("-inf")

            gbest = "GSR1" if g1s >= g2s else "GSR2"
            ebest = choose_ecg(e1s, e2s)         # default ECG1; ECG2 only if decisively cleaner
            gcorrupt = max(g1s, g2s) < GSR_AC_THRESH          # neither channel usable
            ecorrupt = max(e1s, e2s) <= ECG_MIN_SNR
            bstat, brng, _ = gstat[gbest]
            out[lab] = {"subject": sub, "session": sess, "task": task,
                        "gsr1": jnum(g1s), "gsr2": jnum(g2s),
                        "gsr1_rng": gstat["GSR1"][1], "gsr2_rng": gstat["GSR2"][1],
                        "gsr_best": gbest, "gsr_best_status": bstat, "gsr_best_rng": brng,
                        "gsr_corrupt": bool(gcorrupt), "gsr_rescale": bstat == "rescale",
                        "gsr_gain": 1.0,
                        "ecg1": jnum(e1s), "ecg2": jnum(e2s), "ecg_best": ebest,
                        "ecg_corrupt": bool(ecorrupt),
                        "in_analysis_set": sub in ANALYSIS_SUBJECTS}
            print(f"[{i:3}/{len(edfs)}] {lab:14} GSR best {gbest} [{bstat}]"
                  f"{' CORRUPT' if gcorrupt else ''} | ECG best {ebest}"
                  f"{' CORRUPT' if ecorrupt else ''}")
        except Exception as exc:
            print(f"[{i:3}/{len(edfs)}] {f.name} FAILED: {exc}")

    # ---- pass 2: rescale gain for gain-error recordings = subject-own normal median range / range --
    def subject_target(sub):
        rr = [v["gsr_best_rng"] for v in out.values()
              if v["subject"] == sub and v["gsr_best_status"] == "ok"
              and v["gsr_best_rng"] and np.isfinite(v["gsr_best_rng"])]
        return float(np.median(rr)) if rr else GSR_TARGET_RANGE
    for v in out.values():
        if v["gsr_rescale"] and v["gsr_best_rng"] and np.isfinite(v["gsr_best_rng"]) and v["gsr_best_rng"] > 0:
            v["gsr_gain"] = round(subject_target(v["subject"]) / v["gsr_best_rng"], 8)

    # ---- outputs ---------------------------------------------------------------------------------
    mask = {k: {"cols": (GCOLS if v["gsr_corrupt"] else []) + (ECOLS if v["ecg_corrupt"] else [])}
            for k, v in out.items()
            if v["in_analysis_set"] and (v["gsr_corrupt"] or v["ecg_corrupt"])}
    rescale = {k: {"channel": v["gsr_best"], "gain": v["gsr_gain"], "raw_range": v["gsr_best_rng"]}
               for k, v in out.items() if v["gsr_rescale"] and v["in_analysis_set"]}
    json.dump(out, open(HERE / "_channel_audit_v2.json", "w"), indent=1)
    json.dump(mask, open(HERE / "_channel_corrupt_mask_v2.json", "w"), indent=1)
    json.dump(rescale, open(HERE / "_channel_gsr_rescale_v2.json", "w"), indent=1)

    ana = {k: v for k, v in out.items() if v["in_analysis_set"]}
    gc = sorted(k for k, v in ana.items() if v["gsr_corrupt"])
    ec = sorted(k for k, v in ana.items() if v["ecg_corrupt"])
    g1 = sum(v["gsr_best"] == "GSR1" for v in ana.values())
    e1 = sum(v["ecg_best"] == "ECG1" for v in ana.values())
    print(f"\n[analysis set = {len(ana)} recordings, sub-006 excluded]")
    print(f"GSR corrupt (mask, dead/oscillatory both channels): {len(gc)} -> {gc}")
    print(f"GSR rescale (gain error, salvage): {len(rescale)} -> {sorted(rescale)}")
    for k in sorted(rescale):
        print(f"    {k}: {rescale[k]['channel']} gain x{rescale[k]['gain']:.6g} "
              f"(raw range {rescale[k]['raw_range']:.3g} S)")
    print(f"ECG corrupt (both bad): {len(ec)} -> {ec}")
    print(f"GSR1 chosen {g1}/{len(ana)} | ECG1 chosen {e1}/{len(ana)}")
    print("saved _channel_audit_v2.json + _channel_corrupt_mask_v2.json + _channel_gsr_rescale_v2.json")


if __name__ == "__main__":
    main()
