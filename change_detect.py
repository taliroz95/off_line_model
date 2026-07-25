"""change_detect.py  (NEW FILE)

Steps 3-6 of the difficulty-change detector. Runs on _workload_traces.pkl (n-back, 1 Hz low-beta +
alpha dB traces with true block boundaries). Two detectors on a LOAD signal L = -low-beta (so a load
INCREASE = L up = 'harder'); optionally a combined L = -(z(beta)+z(alpha))/2:
  STEP  - offline: Delta(t) = mean(L over [t,t+W]) - mean(L over [t-W,t]); peaks of |Delta| > theta.
  CUSUM - online/causal: two-sided cumulative sum vs a slow EWMA reference (absorbs drift), fires at h.
Ground truth: 4 real Easy<->High CHANGES per recording (should fire) + 3 SAME-difficulty boundaries
(should stay silent = specificity control). Metrics: hit rate, direction accuracy, false alarms/min,
same-difficulty trigger rate, latency; ROC over the threshold; a shuffled-boundary permutation null.
NON-DESTRUCTIVE -> _change_detect_results.json, _change_detect.png
"""
import sys
import json
import pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
W = 20          # step half-window (s / trace-samples at 1 Hz)
REFRACT = 40    # min seconds between detections
TOL = 12        # match tolerance (s) between a detection and a true boundary
D = pickle.load(open(HERE / "_workload_traces.pkl", "rb"))


def load_signal(v, combined=False):
    b = np.asarray(v["beta_db"], float)
    if not combined:
        return -b
    a = np.asarray(v["alpha_db"], float)
    zb = (b - b.mean()) / (b.std() + 1e-9)
    za = (a - a.mean()) / (a.std() + 1e-9)
    return -(zb + za) / 2.0


def step_delta(sig):
    d = np.full(len(sig), np.nan)
    for t in range(W, len(sig) - W):
        d[t] = sig[t:t + W].mean() - sig[t - W:t].mean()
    return d


def peaks(delta, theta):
    """local maxima of |delta| above theta, with a refractory gap; returns [(idx, signed_delta)]."""
    cand = [t for t in range(len(delta)) if np.isfinite(delta[t]) and abs(delta[t]) >= theta]
    cand.sort(key=lambda t: -abs(delta[t]))
    chosen = []
    for t in cand:
        if all(abs(t - c) >= REFRACT for c in chosen):
            chosen.append(t)
    return sorted([(t, delta[t]) for t in chosen])


def cusum(sig, k, h, alpha=0.02):
    ref = sig[:W].mean(); sp = sn = 0.0; last = -1e9; out = []
    for t in range(len(sig)):
        x = sig[t]
        sp = max(0.0, sp + (x - ref) - k)
        sn = max(0.0, sn - (x - ref) - k)
        if (sp > h or sn > h) and (t - last) >= REFRACT:
            out.append((t, 1.0 if sp > h else -1.0)); last = t; sp = sn = 0.0
        ref = (1 - alpha) * ref + alpha * x
    return out


def evaluate(dets, v):
    """dets = [(idx, signed)]; times in seconds since trace is 1 Hz (idx == second)."""
    ch = [(b["time_s"], 1 if b["direction"] == "harder" else -1)
          for b in v["boundaries"] if b["is_change"]]
    noch = [b["time_s"] for b in v["boundaries"] if not b["is_change"]]
    hit = [False] * len(ch); dir_ok = 0; dir_tot = 0
    same_trig = 0; fa = 0; lat = []
    for idx, sgn in dets:
        dt = float(idx)
        # nearest real change within TOL
        near = [(abs(dt - ct), j, ct, cs) for j, (ct, cs) in enumerate(ch) if abs(dt - ct) <= TOL]
        if near:
            near.sort()
            _, j, ct, cs = near[0]
            hit[j] = True
            dir_tot += 1; dir_ok += int(np.sign(sgn) == np.sign(cs))
            lat.append(dt - ct)
        elif any(abs(dt - nt) <= TOL for nt in noch):
            same_trig += 1
        else:
            fa += 1
    return {"n_change": len(ch), "n_hit": sum(hit), "dir_ok": dir_ok, "dir_tot": dir_tot,
            "same_trig": same_trig, "fa": fa, "lat": lat, "dur_min": v["dur_s"] / 60.0}


def true_state(v):
    t = np.asarray(v["t"]); ts = np.full(len(t), v["boundaries"][0]["y_before"], int)
    for bd in v["boundaries"]:
        ts[t >= bd["time_s"]] = bd["y_after"]
    return ts


def decode_timeline(dets, n, start):
    """Running difficulty label: start at the known first-block condition, then each detection sets
    High on a 'harder' call and Easy on an 'easier' call, holding between detections."""
    dec = np.empty(n, int); state = int(start); sd = sorted(dets); di = 0
    for i in range(n):
        while di < len(sd) and sd[di][0] <= i:
            state = 1 if sd[di][1] > 0 else 0; di += 1
        dec[i] = state
    return dec


def timeline_acc(dets, v):
    ts = true_state(v)
    dec = decode_timeline(dets, len(ts), start=int(ts[0]))
    return float((dec == ts).mean())


def aggregate(evs):
    nchg = sum(e["n_change"] for e in evs); nhit = sum(e["n_hit"] for e in evs)
    dt = sum(e["dir_tot"] for e in evs); dok = sum(e["dir_ok"] for e in evs)
    fa = sum(e["fa"] for e in evs); mins = sum(e["dur_min"] for e in evs)
    lat = [x for e in evs for x in e["lat"]]
    return {"hit_rate": round(nhit / nchg, 3), "direction_acc": round(dok / dt, 3) if dt else None,
            "fa_per_min": round(fa / mins, 3), "same_trig": sum(e["same_trig"] for e in evs),
            "median_latency_s": round(float(np.median(lat)), 1) if lat else None, "n_hit": nhit,
            "n_change": nchg}


def roc_step(combined, thetas, shuffle=False, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for th in thetas:
        evs = []
        for v in D.values():
            sig = load_signal(v, combined)
            dets = peaks(step_delta(sig), th)
            vv = v
            if shuffle:  # shuffle boundary times to random within-recording times (keep count/dir)
                vv = dict(v); n = len(v["beta_db"])
                rt = sorted(rng.integers(W, n - W, size=len(v["boundaries"])))
                vv["boundaries"] = [{**b, "time_s": float(rt[i])} for i, b in enumerate(v["boundaries"])]
            evs.append(evaluate(dets, vv))
        out.append((round(float(th), 3), aggregate(evs)))
    return out


def main():
    thetas = np.round(np.linspace(0.15, 1.1, 20), 3)
    res = {}
    for combined in (False, True):
        key = "beta+alpha" if combined else "beta_only"
        roc = roc_step(combined, thetas)
        rocn = roc_step(combined, thetas, shuffle=True, seed=1)
        # pick operating point: max hit_rate s.t. fa_per_min <= 0.6
        ok = [(th, m) for th, m in roc if m["fa_per_min"] <= 0.6]
        best = max(ok, key=lambda x: x[1]["hit_rate"]) if ok else max(roc, key=lambda x: x[1]["hit_rate"])
        # cusum at a comparable false-alarm budget
        cusum_roc = []
        for h in np.linspace(2, 16, 15):
            evs = [evaluate(cusum(load_signal(v, combined), k=0.3, h=h), v) for v in D.values()]
            cusum_roc.append((round(float(h), 2), aggregate(evs)))
        okc = [(h, m) for h, m in cusum_roc if m["fa_per_min"] <= 0.6]
        bestc = max(okc, key=lambda x: x[1]["hit_rate"]) if okc else max(cusum_roc, key=lambda x: x[1]["hit_rate"])
        tl_step = np.mean([timeline_acc(peaks(step_delta(load_signal(v, combined)), best[0]), v)
                           for v in D.values()])
        tl_cusum = np.mean([timeline_acc(cusum(load_signal(v, combined), 0.3, bestc[0]), v)
                            for v in D.values()])
        baseline = np.mean([(true_state(v) == 0).mean() for v in D.values()])
        res[key] = {"operating_theta": best[0], "step": best[1],
                    "step_shuffled_at_same_theta": dict(rocn)[best[0]],
                    "cusum_h": bestc[0], "cusum": bestc[1],
                    "timeline_acc_step": round(float(tl_step), 3),
                    "timeline_acc_cusum": round(float(tl_cusum), 3),
                    "timeline_baseline_alwaysEasy": round(float(baseline), 3),
                    "roc": [{"theta": th, **m} for th, m in roc],
                    "roc_shuffled": [{"theta": th, **m} for th, m in rocn]}
        s = res[key]["step"]; c = res[key]["cusum"]; sh = res[key]["step_shuffled_at_same_theta"]
        print(f"[{key}]  STEP  hit {s['hit_rate']} dir {s['direction_acc']} FA/min {s['fa_per_min']} "
              f"lat {s['median_latency_s']}s same_trig {s['same_trig']}  | shuffled hit {sh['hit_rate']}")
        print(f"           CUSUM hit {c['hit_rate']} dir {c['direction_acc']} FA/min {c['fa_per_min']} "
              f"lat {c['median_latency_s']}s")
        print(f"           TIMELINE %-time-correct: step {res[key]['timeline_acc_step']}  cusum "
              f"{res[key]['timeline_acc_cusum']}  (always-Easy baseline "
              f"{res[key]['timeline_baseline_alwaysEasy']})")
    json.dump(res, open(HERE / "_change_detect_results.json", "w"), indent=2)

    # ---- figure: example recording (level + statistic) + ROC ----
    th = res["beta_only"]["operating_theta"]

    def clarity(v):  # pick a clear illustrative recording: many hits, few false alarms
        e = evaluate(peaks(step_delta(-np.asarray(v["beta_db"])), th), v)
        return 2 * e["n_hit"] - e["fa"] - e["same_trig"]
    ex = max(D, key=lambda k: clarity(D[k]))
    v = D[ex]
    t = np.asarray(v["t"]); beta = np.asarray(v["beta_db"])
    delta = step_delta(-beta)                      # statistic on the LOAD signal (-low-beta)
    dets = peaks(delta, th)
    kk = 15; sm = np.convolve(beta, np.ones(kk) / kk, mode="same")   # 15 s moving average
    segs, pt, py = [], 0.0, v["boundaries"][0]["y_before"]
    for bd in v["boundaries"]:
        segs.append((pt, bd["time_s"], py)); pt, py = bd["time_s"], bd["y_after"]
    segs.append((pt, v["dur_s"], py))

    fig = plt.figure(figsize=(13, 14))
    ax1 = fig.add_subplot(4, 1, 1)
    for s, e, y in segs:
        ax1.axvspan(s, e, color=("#DCE6F5" if y == 0 else "#F7DEDE"), zorder=0)
    ax1.plot(t, beta, color="0.7", lw=0.6, zorder=1, label="raw low-beta (3 s windows)")
    ax1.plot(t, sm, color="#1F3864", lw=2.4, zorder=2, label="15 s moving average")
    for bd in v["boundaries"]:
        if bd["is_change"]:
            ax1.axvline(bd["time_s"], color="k", lw=1.3, zorder=3)
    for idx, sgn in dets:
        ax1.scatter(idx, sm[int(idx)], marker="v" if sgn > 0 else "^", s=150, zorder=5,
                    color=("#C0504D" if sgn > 0 else "#2E7D32"), edgecolor="k",
                    label=("detected: harder" if sgn > 0 else "detected: easier"))
    ax1.set_title(f"{ex}: low-beta level - blue shading = Easy block, red = High block; black line = "
                  "true difficulty change; triangles = detections")
    ax1.set_ylabel("low-beta dB")
    h, lab = ax1.get_legend_handles_labels(); seen = dict(zip(lab, h))
    ax1.legend(seen.values(), seen.keys(), fontsize=8, loc="upper right", ncol=2)

    ax2 = fig.add_subplot(4, 1, 2, sharex=ax1)
    ax2.plot(t, delta, color="#8064A2", lw=1.6)
    ax2.axhline(th, color="0.4", ls="--", lw=1.2); ax2.axhline(-th, color="0.4", ls="--", lw=1.2)
    ax2.axhline(0, color="k", lw=0.6)
    for bd in v["boundaries"]:
        if bd["is_change"]:
            ax2.axvline(bd["time_s"], color="k", lw=1.1)
    for idx, sgn in dets:
        ax2.scatter(idx, delta[int(idx)], s=70, zorder=5,
                    color=("#C0504D" if sgn > 0 else "#2E7D32"), edgecolor="k")
    ax2.set_title("Detector statistic  D(t) = mean(next 20 s) - mean(previous 20 s) of the LOAD signal "
                  "(-low-beta); dashed = detection threshold; a peak past the threshold fires")
    ax2.set_ylabel("D  (dB)")

    ax3 = fig.add_subplot(4, 1, 3, sharex=ax1)
    ts = true_state(v); dec = decode_timeline(dets, len(ts), start=int(ts[0]))
    acc = (dec == ts).mean()
    ax3.step(t, ts, where="post", color="k", lw=2.6, label="TRUE difficulty")
    ax3.step(t, dec + 0.05, where="post", color="#C0504D", lw=2.0,
             label=f"DECODED (hold label, flip on each detection): {acc*100:.0f}% of session correct")
    ax3.fill_between(t, ts, dec, step="post", where=(dec != ts), color="#C0504D", alpha=0.25)
    ax3.set_yticks([0, 1]); ax3.set_yticklabels(["Easy", "High"]); ax3.set_ylim(-0.35, 1.4)
    ax3.set_title("THE DECODING: reconstructed difficulty label vs the truth (shaded = mislabelled time)")
    ax3.legend(fontsize=8, loc="upper right"); ax3.set_xlabel("time (s)")

    ax4 = fig.add_subplot(4, 1, 4)
    for key, c in (("beta_only", "#4472C4"), ("beta+alpha", "#8064A2")):
        pts = sorted([(r["fa_per_min"], r["hit_rate"]) for r in res[key]["roc"]])
        ax4.plot(*zip(*pts), "-o", color=c, ms=4, label=f"{key} (real)")
        pn = sorted([(r["fa_per_min"], r["hit_rate"]) for r in res[key]["roc_shuffled"]])
        ax4.plot(*zip(*pn), "--", color=c, alpha=0.5, label=f"{key} (shuffled null)")
    ax4.set_xlabel("false alarms per minute"); ax4.set_ylabel("hit rate (of 4 real changes)")
    ax4.set_title("Detector ROC across all 24 recordings: real boundaries vs shuffled-boundary null")
    ax4.grid(alpha=0.25); ax4.legend(fontsize=8); ax4.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(HERE / "_change_detect.png", dpi=150); plt.close(fig)
    print("\nsaved _change_detect_results.json, _change_detect.png")


if __name__ == "__main__":
    main()
