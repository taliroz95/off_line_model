"""workload_trace.py  (NEW FILE - does not modify any existing script)

Step 1 of the difficulty-change detector: build a CONTINUOUS ~1 Hz workload trace per n-back recording.
For each recording it computes, over sliding 3 s windows (1 s step), the fronto-central low-beta
(13-20 Hz over FC1/FCz/FC2/C1/Cz/C2) and posterior alpha (8-13 Hz over Pz/P3/P4/POz/Oz/O1/O2) power in
dB relative to that session's resting baseline, plus the true block-boundary times with a flag for
whether each boundary is a real difficulty CHANGE (Easy<->High) and its direction. Reuses (read-only)
extract_eeg_25062026 for the BIDS/trial machinery. NON-DESTRUCTIVE -> _workload_traces.pkl
"""
import sys
import pickle
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import mne
mne.set_log_level("ERROR")
from scipy.signal import hilbert

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_eeg_25062026 as E

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
FC = ["FC1", "FCz", "FC2", "C1", "Cz", "C2"]          # low-beta region
PO = ["Pz", "P3", "P4", "POz", "Oz", "O1", "O2"]      # alpha region
WIN_S, STEP_S = 3.0, 1.0
BETA, ALPHA = (13.0, 20.0), (8.0, 13.0)


def region_power_env(raw, chans, band):
    """Per-channel band-pass + Hilbert power, averaged across the region -> 1 power value per sample."""
    ch = [c for c in chans if c in raw.ch_names]
    x = raw.copy().pick(ch).get_data()                         # (n_ch, n_times)
    xf = mne.filter.filter_data(x, raw.info["sfreq"], band[0], band[1], verbose="ERROR")
    p = np.abs(hilbert(xf, axis=1)) ** 2                       # instantaneous power per channel
    return p.mean(axis=0)                                      # region-mean power envelope


def windowed_db(env, fs, base_mean):
    win, step = int(WIN_S * fs), int(STEP_S * fs)
    starts = range(0, len(env) - win + 1, step)
    vals, times = [], []
    for s in starts:
        vals.append(10.0 * np.log10((env[s:s + win].mean()) / (base_mean + 1e-20)))
        times.append((s + win / 2) / fs)
    return np.array(vals), np.array(times)


def process(fif):
    subject, session, task, stem = E.parse_bids_stem(fif)
    design = E.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose="ERROR")
    raw.pick(E.get_channels_by_type(raw, "eeg"))
    if raw.info["sfreq"] > E.DOWNSAMPLE_HZ:
        raw.resample(E.DOWNSAMPLE_HZ, verbose="ERROR")
    fs = raw.info["sfreq"]
    # baseline reference (resting FIF), same processing
    bfif = E._baseline_fif_path(fif)
    rb = mne.io.read_raw_fif(str(bfif), preload=True, verbose="ERROR")
    rb.pick(E.get_channels_by_type(rb, "eeg"))
    if rb.info["sfreq"] > E.DOWNSAMPLE_HZ:
        rb.resample(E.DOWNSAMPLE_HZ, verbose="ERROR")
    beta_env = region_power_env(raw, FC, BETA)
    alpha_env = region_power_env(raw, PO, ALPHA)
    beta_base = region_power_env(rb, FC, BETA).mean()
    alpha_base = region_power_env(rb, PO, ALPHA).mean()
    b, t = windowed_db(beta_env, fs, beta_base)
    a, _ = windowed_db(alpha_env, fs, alpha_base)
    # block boundaries + change flags
    stim = E.select_test_stimuli(E.get_stimulus_samples(raw), design, stem)
    td = E.build_trial_table(stim, raw, design, E.get_boundary_samples(raw), subject, session, task, stem)
    blocks = td.groupby("block").agg(y=("y", "first"),
                                     onset=("window_start_sample", "min")).reset_index()
    blocks = blocks.sort_values("onset")
    bnd = []
    ys = blocks["y"].to_numpy(); on = blocks["onset"].to_numpy()
    for i in range(1, len(blocks)):
        change = int(ys[i] != ys[i - 1])
        bnd.append({"time_s": float(on[i] / fs), "y_before": int(ys[i - 1]), "y_after": int(ys[i]),
                    "is_change": change,
                    "direction": ("harder" if ys[i] > ys[i - 1] else "easier") if change else "none"})
    return E.make_file_label(subject, session, task), {
        "subject": subject, "session": session, "beta_db": b, "alpha_db": a, "t": t,
        "trace_fs": 1.0 / STEP_S, "boundaries": bnd, "dur_s": float(raw.n_times / fs)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["color", "nback", "rotation", "switch"])
    args = ap.parse_args()
    for task in args.tasks:
        fifs = sorted(p for p in Path(E.PREPROCESSED_ROOT).rglob(
            f"*task-{task}*_desc-preprocessed_eeg.fif"))
        print(f"\n=== {task}: {len(fifs)} recordings ===")
        out = {}
        for i, f in enumerate(fifs, 1):
            try:
                k, v = process(f)
                out[k] = v
                nch = sum(x["is_change"] for x in v["boundaries"])
                print(f"  [{i:2}] {k}: {len(v['beta_db'])} pts, "
                      f"{len(v['boundaries'])} boundaries ({nch} real changes)")
            except Exception as exc:
                print(f"  [{i:2}] {f.name} FAILED: {exc}")
        pickle.dump(out, open(HERE / f"_workload_traces_{task}.pkl", "wb"))
        sds = []
        for v in out.values():
            b, t = v["beta_db"], v["t"]
            edges = [0] + [x["time_s"] for x in v["boundaries"]] + [v["dur_s"]]
            for j in range(len(edges) - 1):
                seg = b[(t >= edges[j] + 5) & (t < edges[j + 1] - 5)]
                if len(seg) > 10:
                    sds.append(seg.std())
        print(f"saved _workload_traces_{task}.pkl ({len(out)} recs); within-block low-beta SD "
              f"median {np.median(sds):.3f} dB")


if __name__ == "__main__":
    main()
