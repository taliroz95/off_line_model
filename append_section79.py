"""append_section79.py - Section 79: per-recording correlation of the late-hard-block neural
habituation (low-beta / posterior alpha rise) with behavioural change (accuracy and RT). Reads
_neural_beh_corr.json + _neural_beh_corr.csv. Super-detailed stand-alone opening paragraph.
NON-DESTRUCTIVE."""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
import pandas as pd
sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import prov

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.load(open(HERE / "_neural_beh_corr.json"))
P = pd.read_csv(HERE / "_neural_beh_corr.csv")


def cc(tag, a, b):
    d = R[tag][f"{a}_vs_{b}"]
    return f"{d['r']:+.3f}", f"{d['p']:.3f}"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("79.") for p in d.paragraphs):
        raise SystemExit("Section 79 already present.")

    d.add_heading("79. Does the size of each recording's neural habituation predict a behavioural "
                  "decline? A per-recording correlation of the late-hard-block low-beta / alpha rise "
                  "with accuracy and reaction time", level=1)
    prov.opening(d)

    prov.stephead(d, 1, "Raw files (two sources)")
    prov.sub(d, "1.1", "EEG", "BIDS-format EEG recordings (Subjects/bids_edf/sub-0XX/ses-Y/eeg/"
             "*_eeg.edf) at 1200 Hz with 69 channels (64 EEG including A1/A2, 2 ECG, 2 GSR, 1 "
             "Respiration); the n-back task only.")
    prov.sub(d, "1.2", "Behaviour", "the matching per-trial n-back logs (Subjects/'results only'/{a,b}/"
             "subj_0XX{a,b}_nback_*.xlsx) with block_num (1-8), condition (back_0 = Easy 0-back, back_2 "
             "= High 2-back), correct_response (keypress = a target/match requiring a response), correct "
             "(True/False), reaction_time (seconds) and phase (TRAIN/TEST).")
    prov.sub(d, "1.3", "Dataset", "the 24 n-back recordings (12 subjects, 001-013 no 006, x 2 sessions) "
             "that have BOTH an EEG feature file and a behavioural log; Easy/High load is fixed per "
             "block in the order E,H,H,E,E,H,H,E.")

    prov.preprocessing(d)

    prov.stephead(d, 3, "EEG windowing and the two neural features")
    prov.sub(d, "3.1", "Windows", "an 8-second window at each real (TEST-phase) stimulus, EEG "
             "downsampled 1200 -> 300 Hz; band powers computed with a Welch PSD (Hamming window).")
    prov.sub(d, "3.2", "Fronto-central low-beta", "mean 13-20 Hz power over FC1/FCz/FC2/C1/Cz/C2, "
             "expressed as 10*log10(window / that session's rest) in dB.")
    prov.sub(d, "3.3", "Posterior alpha", "mean 8-13 Hz power over Pz/P3/P4/POz/Oz/O1/O2, in dB "
             "relative to rest.")
    prov.sub(d, "3.4", "Block level", "the 8 s windows of a block are averaged into one value per "
             "block, so each recording yields 8 low-beta and 8 alpha values (one per block).")
    prov.sub(d, "3.5", "Direction of the effect", "both bands are SUPPRESSED (lower power) under load "
             "and RISE across the session as the load response habituates, so a POSITIVE change over "
             "time means the late blocks look LESS loaded - the 'habituation' being tested.")

    prov.stephead(d, 4, "Behavioural metrics per block")
    prov.sub(d, "4.1", "Trials", "keep TEST-phase trials; a TARGET is correct_response == keypress; a "
             "HIT is a correctly answered target.")
    prov.sub(d, "4.2", "Two metrics", "per block, the target HIT-RATE (accuracy on targets) and the "
             "mean REACTION TIME on hits (seconds).")

    prov.stephead(d, 5, "This section's processing - the per-recording deltas")
    prov.sub(d, "5.1", "Hard-block positions", "under E,H,H,E,E,H,H,E the High blocks are the temporal "
             "blocks 2, 3, 6 and 7; EARLY = blocks 2 and 3, LAST-TWO = blocks 6 and 7, LAST-ONE = block "
             "7.")
    prov.sub(d, "5.2", "Neural habituation per recording", "dBeta = low-beta(late) - low-beta(early) "
             "and dAlpha = alpha(late) - alpha(early), in dB; a POSITIVE value means the late hard "
             "blocks are less suppressed = more habituation.")
    prov.sub(d, "5.3", "Behavioural change per recording", "dHit = hit-rate(late) - hit-rate(early) "
             "(NEGATIVE = accuracy dropped) and dRT = mean RT(late) - mean RT(early) (NEGATIVE = faster, "
             "POSITIVE = slower).")
    prov.sub(d, "5.4", "Alignment", "neural and behavioural values are matched by recording and by "
             "block number, and every quantity is computed at BOTH the last-two (6,7) and last-one (7) "
             "definitions.")

    prov.stephead(d, 6, "Statistics")
    prov.sub(d, "6.1", "What counts as bad behaviour", "an accuracy DROP, regardless of RT direction - "
             "fast-and-inaccurate is careless/impulsive, slow-and-inaccurate is disengaged/struggling, "
             "and both are bad; RT is therefore used to characterise the TYPE, not as the flag.")
    prov.sub(d, "6.2", "Correlations", "a Spearman correlation across the 24 recordings, computed "
             "SEPARATELY for accuracy (dHit) and RT (dRT), SEPARATELY for the low-beta and the alpha "
             "habituation, at both the last-two and last-one definitions.")
    prov.sub(d, "6.3", "RT magnitude", "the neural habituation is also correlated with |dRT| (the "
             "absolute RT change) so that a shift in EITHER direction, faster or slower, can be picked "
             "up.")
    prov.sub(d, "6.4", "Bad-behaviour split", "recordings are split by whether the hit-rate dropped by "
             "more than 0.05; the neural habituation of the accuracy-drop group is compared with the "
             "rest by a Mann-Whitney test, and the accuracy-drop recordings are further split into "
             "fast/careless (RT faster) and slow/disengaged (RT slower).")

    d.add_heading("79.1  Per-recording change, last-two hard blocks (6,7) minus early (2,3)", level=2)
    rows = []
    for _, r in P.iterrows():
        flag = ""
        if r["dHit_last2"] < -0.05:
            flag = "BAD - careless (fast)" if r["dRT_last2"] < 0 else "BAD - disengaged (slow)"
        rows.append([r["rec"], f"{r['dBeta_last2']:+.2f}", f"{r['dAlpha_last2']:+.2f}",
                     f"{r['dHit_last2']:+.2f}", f"{r['dRT_last2']:+.2f}", flag])
    prov.table(d, ["recording", "dBeta (dB)", "dAlpha (dB)", "dHit", "dRT (s)", "flag"], rows)
    prov.cap(d, "Table 79.1: each recording's neural habituation (dBeta, dAlpha; + = the late hard "
             "blocks are less loaded) and behavioural change (dHit, dRT). 12 of 24 recordings show an "
             "accuracy drop; a few combine a large habituation with a clear decline (e.g. nback_012a: "
             "dAlpha +2.58, hit -0.31, slower) while others habituate strongly with performance intact "
             "(e.g. nback_003a: dAlpha +2.05, hit -0.06, faster).")

    d.add_heading("79.2  Correlation of neural habituation with behaviour (Spearman, 24 recordings)",
                  level=2)
    tr = []
    for neu, nlab in (("dBeta", "low-beta"), ("dAlpha", "alpha")):
        for beh, blab in (("dHit", "accuracy (dHit)"), ("dRT", "RT signed (dRT)"),
                          ("absdRT", "RT magnitude |dRT|")):
            r2, p2 = cc("last2", neu, beh); r1, p1 = cc("last1", neu, beh)
            tr.append([f"{nlab} vs {blab}", f"{r2} (p={p2})", f"{r1} (p={p1})"])
    prov.table(d, ["neural vs behaviour", "last-two (6,7)", "last-one (7)"], tr)
    prov.cap(d, "Table 79.2: the only relationship pointing toward disengagement is a WEAK, "
             "NON-significant tendency for ALPHA habituation to accompany an accuracy drop (r about "
             "-0.34 to -0.38, p about 0.07-0.10); low-beta is weaker, and neither band shows any "
             "reliable link to RT, signed or in magnitude.")

    d.add_heading("79.3  Do the accuracy-drop recordings habituate more, and of what type?", level=2)
    bs = R["badsplit"]; bt = R["bad_types_last2"]
    prov.table(d, ["Observation", "value"],
               [["recordings with accuracy drop (>0.05), last-two", f"{bt['n_total_bad']}/24"],
                ["  of which fast/careless (RT faster)",
                 f"{bt['fast_careless']['n']}  ({', '.join(bt['fast_careless']['recs'])})"],
                ["  of which slow/disengaged (RT slower)",
                 f"{bt['slow_disengaged']['n']}  ({', '.join(bt['slow_disengaged']['recs'])})"],
                ["alpha habituation: accuracy-drop vs rest (median)",
                 f"{bs['dAlpha']['bad_median']:+.2f} vs {bs['dAlpha']['ok_median']:+.2f}  "
                 f"(p={bs['dAlpha']['p']})"],
                ["low-beta habituation: accuracy-drop vs rest (median)",
                 f"{bs['dBeta']['bad_median']:+.2f} vs {bs['dBeta']['ok_median']:+.2f}  "
                 f"(p={bs['dBeta']['p']})"]])
    prov.cap(d, "Table 79.3: accuracy-drop recordings habituate slightly MORE in alpha (median +0.69 vs "
             "+0.21) but the difference is not significant (p=0.14); the accuracy-drop recordings split "
             "into both careless (fast) and disengaged (slow) types, so RT does not single out one "
             "mechanism.")

    d.add_heading("79.4  Interpretation", level=2)
    d.add_paragraph(
        "This is the direct test of whether the late-hard-block neural 'habituation' is really "
        "behavioural disengagement: for each recording the SIZE of the low-beta and posterior-alpha "
        "rise in the last hard blocks is correlated with the change in accuracy and in reaction time, "
        "treating an accuracy DROP - in either RT direction - as the mark of bad behaviour. The result "
        "is a weak hint in the direction of the concern, but no robust link. The one relationship that "
        "leans the right way is posterior-alpha habituation versus accuracy: recordings whose alpha "
        "rises more in the late hard blocks tend to lose a little more accuracy (Spearman r about -0.34 "
        "at the last two hard blocks and -0.38 at the last one, p about 0.10 and 0.07), and the "
        "accuracy-drop recordings habituate somewhat more in alpha than the rest (median +0.69 vs +0.21 "
        "dB) - but every one of these is NON-significant at 24 recordings, so it is at most an "
        "underpowered trend, and it is specific to alpha; the low-beta habituation shows an even weaker, "
        "clearly non-significant version. Reaction time gives no reliable signal at all: the neural "
        "habituation does not predict faster responses, slower responses, or a larger RT change in "
        "either direction (all correlations near zero and non-significant), so the specific 'press "
        "quickly without thinking' pattern is not what accompanies the neural drift, and among the 12 "
        "accuracy-drop recordings the RT type is mixed - seven look careless (faster) and five look "
        "disengaged (slower). The picture is heterogeneous rather than uniform: a couple of recordings "
        "genuinely combine a large habituation with a clear decline (nback_012a rises 2.58 dB in alpha "
        "while its hit-rate falls 0.31 and it slows; nback_008b is similar), which is exactly the "
        "disengagement the concern anticipated, yet equally strong habituators keep performing (nback_"
        "003a rises 2.05 dB in alpha with essentially no accuracy loss and slightly faster responses), "
        "and it is this split that keeps the correlations weak. The honest conclusion is therefore that "
        "the neural habituation is mostly DECOUPLED from behaviour and best read as efficient adaptation "
        "- the same performance at a lower neural cost - with a genuine but small, alpha-linked "
        "accuracy component that does not reach significance, and a flagged minority of perhaps two to "
        "five individual sessions in which a large habituation does coincide with a real behavioural "
        "decline and which are worth inspecting per subject rather than pooling. The concern is thus "
        "valid for a few subjects, not for the group, and it is an accuracy phenomenon in alpha, not "
        "the fast-careless reaction-time signature specifically.")

    try:
        d.save(str(DOC)); print("Appended section 79.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
