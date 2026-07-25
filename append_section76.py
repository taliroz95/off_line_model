"""append_section76.py - Section 76: difficulty-change detection + direction readout (the change-point
reframe of online decoding). Reads _change_detect_results.json, embeds _change_detect.png. Stand-alone
opening paragraph. NON-DESTRUCTIVE."""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import prov

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.load(open(HERE / "_change_detect_results.json"))


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("76.") for p in d.paragraphs):
        raise SystemExit("Section 76 already present.")

    d.add_heading("76. Detecting WHEN task difficulty changes, and in which direction: a change-point "
                  "reframe of online cognitive-load monitoring", level=1)
    prov.opening(d)
    prov.raw(d)
    prov.preprocessing(d)

    prov.stephead(d, 3, "Windowing / segmentation - a continuous workload trace")
    prov.sub(d, "3.1", "Scope", "the 24 n-back recordings (12 subjects x 2 sessions) - the one task "
             "with a strong, clean fronto-central low-beta load effect; the other tasks were left out "
             "because their load signal is at chance.")
    prov.sub(d, "3.2", "Downsample", "EEG at 300 Hz (as saved by the preprocessing).")
    prov.sub(d, "3.3", "Sliding windows", "a 3-second window slid in 1-second steps (about 1 sample per "
             "second) over the whole recording; 3 s is spectrally ample for the beta band, and the 1 s "
             "step gives ~1 s resolution for locating a change.")
    prov.sub(d, "3.4", "Power envelope", "for each region the channels are band-pass filtered (zero-"
             "phase FIR) and Hilbert-transformed to an instantaneous power, averaged across the region, "
             "then averaged within each 3 s window.")

    prov.stephead(d, 4, "Feature extraction - two workload bands")
    prov.sub(d, "4.1", "Fronto-central low-beta", "13-20 Hz over FC1/FCz/FC2/C1/Cz/C2 - the marker that "
             "falls most cleanly with load (the primary change signal).")
    prov.sub(d, "4.2", "Posterior alpha", "8-13 Hz over Pz/P3/P4/POz/Oz/O1/O2 - also falls with load "
             "(used to make the direction call more robust).")

    prov.stephead(d, 5, "Baseline / normalization")
    prov.sub(d, "5.1", "dB vs rest", "each window's band power is expressed as 10*log10(window / resting "
             "baseline), where the resting baseline is that session's own task-free rest segment; this "
             "gives a comparable trace but is not essential, because a change detector reads DIFFERENCES "
             "in the trace and is therefore insensitive to the per-recording offset.")

    prov.stephead(d, 6, "This section's processing - the two detectors")
    prov.sub(d, "6.1", "The reframe", "instead of classifying each window's difficulty from its "
             "absolute level (which needs cross-subject normalization), detect the MOMENTS at which "
             "difficulty changes and read the DIRECTION - this is offset-free (it compares the subject "
             "to itself moments earlier) and matches the fact that difficulty is constant within a "
             "block and only steps at block boundaries.")
    prov.sub(d, "6.2", "Load signal", "the detectors run on L = -(low-beta) (so a load INCREASE is an "
             "UPWARD step), and on a combined L = -(z(low-beta) + z(alpha))/2 that uses both bands.")
    prov.sub(d, "6.3", "Step detector (offline analyzer)", "at each time t, Delta(t) = mean(L over the "
             "next 20 s) - mean(L over the previous 20 s); peaks of |Delta| above a threshold are "
             "change-points and the sign of Delta gives the direction. Because a slow drift adds "
             "roughly the same amount to both halves it CANCELS, so only abrupt steps make a peak - this "
             "is what separates a difficulty step from time-on-task drift. A 40 s refractory keeps one "
             "detection per event ('hold the current label until a confirmed change').")
    prov.sub(d, "6.4", "CUSUM detector (online/causal)", "a two-sided cumulative-sum that processes the "
             "trace one sample at a time using ONLY past data: it accumulates deviations of L from a "
             "slowly-adapting (EWMA) reference and fires when the sum crosses a threshold; the slow "
             "reference absorbs drift while an abrupt step makes the sum ramp and cross quickly. This is "
             "the true real-time version and yields a detection latency.")

    prov.stephead(d, 7, "Ground truth, matching & metrics")
    prov.sub(d, "7.1", "Ground truth", "under the E,H,H,E,E,H,H,E order each recording has exactly 4 "
             "real difficulty CHANGES (Easy<->High: two to-harder, two to-easier) and 3 SAME-difficulty "
             "block boundaries; the latter should NOT trigger a difficulty change and serve as a "
             "built-in specificity control.")
    prov.sub(d, "7.2", "Matching", "a detection within 12 s of a real change counts as a HIT (and its "
             "direction is scored); a detection within 12 s of a same-difficulty boundary is a "
             "specificity trigger; any other detection is a mid-block false alarm.")
    prov.sub(d, "7.3", "Metrics", "hit rate (of the 4 real changes), direction accuracy (of hits), "
             "false alarms per minute, median detection latency, pooled over the 24 recordings; the "
             "threshold is swept for an ROC, and a SHUFFLED-boundary null (boundaries placed at random "
             "within each recording) gives the chance hit rate.")

    def block(sig):
        r = R[sig]; s = r["step"]; c = r["cusum"]; sh = r["step_shuffled_at_same_theta"]
        return s, c, sh

    d.add_heading("76.1  Detection & direction accuracy (pooled over 24 n-back recordings)", level=2)
    rows = []
    for sig, lab in (("beta_only", "low-beta"), ("beta+alpha", "low-beta + alpha")):
        s, c, sh = block(sig)
        rows.append([f"{lab} - step (offline)", s["hit_rate"], s["direction_acc"], s["fa_per_min"],
                     s["median_latency_s"], sh["hit_rate"]])
        rows.append([f"{lab} - CUSUM (online)", c["hit_rate"], c["direction_acc"], c["fa_per_min"],
                     c["median_latency_s"], "-"])
    prov.table(d, ["Signal - detector", "hit rate", "direction acc", "false alarm/min",
                   "latency (s)", "shuffled null hit"], rows)
    prov.cap(d, "Table 76.1: the offline step detector finds 62-71% of the real difficulty changes vs "
             "~33-34% at shuffled (random) boundaries, and calls the direction (harder/easier) correctly "
             "91-93% of the time; the online CUSUM catches fewer changes (39-52%) but still calls "
             "direction 82-84% right with a ~3-4 s latency. Combining low-beta and alpha helps detection.")

    prov.img(d, "_change_detect.png")
    prov.cap(d, "Figure 76.1: an example n-back recording (first three panels) and the aggregate ROC "
             "(bottom). PANEL 1 - the low-beta LEVEL with Easy blocks shaded blue and High blocks "
             "shaded red; the dark line is a 15 s moving average showing the tonic level (lower in the "
             "High blocks), black vertical lines mark true difficulty changes, triangles mark "
             "detections (red down = called harder, green up = called easier). PANEL 2 - the detector "
             "statistic D(t) = mean(next 20 s) - mean(previous 20 s) of the load signal (-low-beta); a "
             "peak past the dashed threshold fires a detection (dots) - this smoothed statistic, NOT "
             "the noisy raw trace, is what the detector responds to. PANEL 3 - THE DECODING: the "
             "running difficulty label reconstructed from the detections (red step) overlaid on the "
             "true difficulty (black step); shaded spans are mislabelled time. PANEL 4 - the ROC across "
             "all 24 recordings: real-boundary curves (solid) sit well above the shuffled null (dashed).")
    d.add_paragraph(
        "Turning the detections into an actual running OUTPUT - a difficulty label anchored at the known "
        "first block, set to High on a 'harder' detection and to Easy on an 'easier' one and held in "
        f"between - reproduces the true Easy/High timeline for "
        f"{R['beta+alpha']['timeline_acc_step'] * 100:.0f}% of the session with the offline step "
        f"detector and {R['beta+alpha']['timeline_acc_cusum'] * 100:.0f}% with the online CUSUM, versus "
        f"{R['beta+alpha']['timeline_baseline_alwaysEasy'] * 100:.0f}% for an always-Easy baseline. The "
        "online CUSUM decodes the timeline BEST, because holding a label rewards reliable detections "
        "over maximal sensitivity - a few confident flips beat many noisy ones.", style="Normal")

    d.add_heading("76.2  Interpretation", level=2)
    d.add_paragraph(
        "Reframing online monitoring as 'detect when difficulty changes, then read the direction' works, "
        "and it works best exactly where it should - on the direction call. Detection of the change "
        "itself is modest but genuinely above chance: the offline step detector catches 62-71% of the "
        "four real Easy<->High transitions at about 0.57 false alarms per minute, against a "
        "shuffled-boundary null of only 33-34%, and the online causal CUSUM catches 39-52% with a short "
        "3-4 s latency. The DIRECTION readout is the strong result: whenever a change is detected the "
        "sign of the low-beta step names harder-versus-easier correctly 91-93% of the time (82-84% for "
        "the online version), which confirms that the low-beta direction is a reliable, offset-free cue "
        "for whether load just went up or down. Two design choices proved important. First, comparing "
        "the mean AFTER a point to the mean BEFORE it makes the detector insensitive to the slow "
        "time-on-task drift (the drift cancels between the two windows; only an abrupt step survives), "
        "which is why it can separate a difficulty change from the gradual within-session habituation. "
        "Second, the same-difficulty block boundaries trigger at essentially the chance rate (about 35%, "
        "matching the 33% shuffled null), so the detector is responding to difficulty CHANGES and not to "
        "block boundaries in general - a clean specificity check that the alternating design provides for "
        "free. The ceiling on detection is the signal-to-noise floor: a single 3 s low-beta window has a "
        "within-block standard deviation of about 1.07 dB while the Easy-to-High step is only about 0.44 "
        "dB, so a change can only be confirmed after averaging tens of seconds of post-change data - "
        "instant detection is impossible, and this is why the causal detector needs a few seconds and "
        "why the method is viable for n-back but would fail on the tasks whose load signal is at chance. "
        "The practical takeaway is a deployable design: a real-time monitor can hold a difficulty label, "
        "watch the low-beta (and alpha) stream for an abrupt step, flag a change within a few seconds, "
        "and state its direction with high confidence, updating the label only when a genuine change is "
        "confirmed - which is a more robust and more useful behaviour than trying to output an absolute "
        "difficulty class on every noisy window.")

    d.add_heading("76.3  Caveat: the timeline and direction numbers are inflated by the task design "
                  "(read the ROC instead)", level=2)
    d.add_paragraph(
        "Two features of the fixed block design make the decoded-timeline accuracy and the direction "
        "accuracy reported above look better than a genuine neural decoder would achieve, and they "
        "should be read as illustrative rather than as deployment numbers. First, the decoded "
        "difficulty label is ANCHORED at the true first block (Easy) - information a real-time system "
        "would not have, since knowing the starting difficulty is part of what a decoder is meant to "
        "infer - so it hands over the first block for free and fixes the phase of everything that "
        "follows. Second, the block order E,H,H,E,E,H,H,E makes the four real transitions strictly "
        "alternate in direction (harder, easier, harder, easier); combined with the Easy anchor, the "
        "direction of every change is therefore almost predetermined - simply 'flip from the current "
        "state' reproduces it - so the ~91% direction accuracy is largely a property of the design, "
        "not evidence that the low-beta sign tells you harder-versus-easier. A no-EEG control that "
        "alternates from the anchor at roughly the right times would score similarly on both the "
        "timeline and the direction. Consequently the only result here that is free of these confounds "
        "is the change-detection ROC: the detections align with the real transition times far more "
        "often than with shuffled (random) times (about 0.71 hit-rate versus a 0.33 chance null), which "
        "says the low-beta genuinely changes at real difficulty transitions above chance - a modest, "
        "honest effect. The decoded-timeline percentages (about 64% offline / 79% online) and the "
        "direction accuracy (about 91%) rest on the anchor and the alternating structure and would "
        "collapse under a design without a known start or without a fixed alternation (for example a "
        "randomly interleaved per-trial difficulty); they are retained above only to illustrate how the "
        "pieces fit together, not as a claim of deployable accuracy.", style="Normal")

    try:
        d.save(str(DOC)); print("Appended section 76.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
