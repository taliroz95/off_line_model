"""append_section63.py
Section 63: the personalized-decoder calibration benchmark - how much cross-session and cross-subject
cognitive-load decoding improves with K labeled calibration blocks from the target, leak-free. Fully
self-contained, explicit opening paragraph (NO cross-references). Reads _calibration_results.json;
embeds _calibration_curve.png and _calibration_by_task.png. NON-DESTRUCTIVE.
"""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
from docx.shared import Pt, Inches

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.load(open(HERE / "_calibration_results.json"))
try:
    L = json.load(open(HERE / "_loso_source_size.json"))
except Exception:
    L = None
KS = [0, 1, 2, 3]
TASKS = ["color", "nback", "rotation", "switch"]
TDISP = {"color": "color", "nback": "n-back", "rotation": "rotation", "switch": "switch"}


def f(v):
    return f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "-"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("63.") for p in d.paragraphs):
        raise SystemExit("Section 63 already present.")

    def bold(t):
        p = d.add_paragraph(); p.add_run(t).bold = True

    def normal(t):
        d.add_paragraph(t, style="Normal")

    def stephead(n, title):
        p = d.add_paragraph(); p.add_run(f"Step {n} - {title}").bold = True

    def sub(num, title, text):
        p = d.add_paragraph()
        p.add_run(f"{num}  ").bold = True
        if title:
            p.add_run(f"{title}: ").bold = True
        p.add_run(text)
        p.paragraph_format.left_indent = Pt(20)

    def table(headers, rows):
        t = d.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
        for i, h in enumerate(headers):
            t.rows[0].cells[i].text = h
        for r in rows:
            c = t.add_row().cells
            for i, v in enumerate(r):
                c[i].text = str(v)
        return t

    def cap(s):
        p = d.add_paragraph(s); p.runs[0].font.size = Pt(9); p.runs[0].italic = True

    def img(name, w=6.2):
        fp = HERE / name
        if fp.exists():
            d.add_picture(str(fp), width=Inches(w))

    d.add_heading("63. Personalized cognitive-load decoding: how much does a short calibration recover "
                  "cross-session and cross-subject generalization?", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source recordings", "BIDS-format EEG+physiology recordings (Subjects/bids_edf/sub-0XX/"
        "ses-Y/eeg/*_eeg.edf) at 1200 Hz with 69 channels - 64 EEG (10-20 layout, incl A1/A2 and "
        "F9/F10) plus 2 ECG, 2 GSR and 1 Respiration.")
    sub("1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions x 4 tasks (color, n-back, "
        "rotation, switch) = 96 recordings.")
    sub("1.3", "Labels", "Easy/High cognitive load is fixed per block; block order E,H,H,E,E,H,H,E, so "
        "each recording has 4 Easy and 4 High blocks (6 for the early colour design).")

    stephead(2, "Preprocessing  (batch_preprocessed_data_25062026)")
    sub("2.1", "EEG", "standard_1020 montage, drop A1/A2 (62 EEG); zero-phase FIR band-pass 0.5-40 Hz; "
        "pyprep bad-channel interpolation; average reference; FastICA removal of cardiac/ocular/muscle "
        "components; kept eye components re-added as EOG channels.")
    sub("2.2", "Physiology", "left unfiltered and cleaned at feature time with neurokit2; the better "
        "ECG and GSR channel of each pair kept by a neurokit2 quality score; ECG R-peaks by "
        "neurokit2 (Kubios correction).")

    stephead(3, "Windowing / segmentation")
    sub("3.1", "Trials", "an 8 s window at each test stimulus (practice stimuli dropped; a window is "
        "skipped if a block boundary falls inside it); EEG downsampled 1200 -> 300 Hz for the spectra.")

    stephead(4, "Feature extraction per 8 s window  (191 EEG + 22 physio)")
    sub("4.1", "EEG (191)", "per channel theta 4-8, alpha 8-13, beta 13-30 Hz power (186), plus 5 "
        "workload aggregates - frontal-midline theta, posterior alpha, fronto-central low-beta, the "
        "theta/alpha ratio, and the Pope engagement index.")
    sub("4.2", "Physiology (22)", "6 ECG/HRV, 3 respiration, 8 GSR/electrodermal and 5 ocular/EOG "
        "features (used only for the optional EEG+physiology variant).")

    stephead(5, "Baseline / normalization to rest")
    sub("5.1", "Vs rest", "each trial feature is expressed relative to that session's own resting "
        "baseline - powers as 10*log10(trial/rest) dB, ratios/indices and physiology by subtraction.")

    stephead(6, "This section's processing - the calibration benchmark")
    sub("6.1", "Block-level vectors", "the trials of each block are averaged into ONE feature vector "
        "per block (block-level decoding is more stable than single 8 s trials); each recording thus "
        "becomes 8 block vectors (4 Easy, 4 High) with their labels.")
    sub("6.2", "The question", "in deployment a load monitor is never cold - it can use the person's "
        "own history. So: starting from a model trained on OTHER data, how much does accuracy improve "
        "when it is given K labeled CALIBRATION blocks (K Easy + K High) from the target itself?")
    sub("6.3", "Two transfer regimes", "CROSS-SESSION - train on the target subject's OTHER session "
        "and test on this one (both directions); CROSS-SUBJECT (LOSO) - train on the other 11 subjects "
        "of the same task and test on the held-out subject (session-a).")
    sub("6.4", "Calibration sweep", "K = 0, 1, 2, 3 blocks per class. For K>=1, K Easy + K High target "
        "blocks are ADDED to the training set and the remaining target blocks are the test set; each K "
        "is averaged over 12 random choices of which blocks are the calibration blocks. K=0 is the cold "
        "start (no target data at all).")
    sub("6.5", "LEAK-FREE normalization (important)", "every normalization statistic comes ONLY from "
        "training-available blocks - each source recording is centred (z-scored) by its OWN blocks; the "
        "target is centred by ONLY its K calibration blocks (so the held-out test blocks never enter "
        "any mean or SD); at K=0 there is no target information, so it is pure pooled transfer. This is "
        "INDUCTIVE (nothing peeks at the test blocks), and the sanity check is that K=0 lands at the "
        "same ~0.55 as every other cold-start estimate in the study.")
    sub("6.6", "Within-subject ceiling", "for reference, each recording is decoded on its own by a "
        "leave-one-Easy-one-High-block-out CV (centred by the training blocks only) - the best a "
        "personalized model could reach with unlimited calibration from that recording.")

    stephead(7, "Decoding, model & metric")
    sub("7.1", "Model", "a linear SVM (C=1) with a StandardScaler fit on the training rows only; score "
        "= balanced accuracy (chance 0.50), reported at the block level.")
    sub("7.2", "Folds", "cross-session = 96 target directions (each subject x task x 2 directions); "
        "LOSO = 48 held-out subjects (12 x 4 tasks); each averaged over the 12 calibration draws.")

    # 63.1 overall
    d.add_heading("63.1  Overall result - accuracy vs calibration blocks (EEG)", level=2)
    o = R["eeg"]["overall"]
    rows = [[str(k), f(o["cross_session"][str(k)]), f(o["loso"][str(k)])] for k in KS]
    rows.append(["within-subject ceiling", f(o["within_ceiling"]), f(o["within_ceiling"])])
    table(["K calibration blocks (per class)", "Cross-session", "Cross-subject (LOSO)"], rows)
    ob = R["both"]["overall"]
    cap(f"Table 63.1: block-level balanced accuracy, leak-free. Cold start (K=0) = {f(o['cross_session']['0'])}"
        f" / {f(o['loso']['0'])} (cross-session / LOSO) - the honest pooled transfer; ~2 calibration "
        f"blocks per class recover near the within-subject ceiling ({f(o['within_ceiling'])}). Adding "
        f"physiology (EEG+physio) gives cross-session {f(ob['cross_session']['3'])} at K=3.")
    img("_calibration_curve.png")
    cap("Figure 63.1: the calibration curve - both regimes start at chance-plus-a-little (~0.55) and "
        "climb to/above the within-subject ceiling by K=2-3. (At K=3, 6 of the 8 target blocks are in "
        "training, so exceeding the pure within-subject line is expected - the model also has the "
        "source data.)")

    # 63.2 per task
    d.add_heading("63.2  Per-task result - which tasks calibrate, and how fast", level=2)
    d.add_paragraph().add_run("Cross-session, by task:").bold = True
    rows = []
    for t in TASKS:
        bt = R["eeg"]["by_task"][t]["cross_session"]
        wc = R["eeg"]["by_task"][t]["within_ceiling"]
        rows.append([TDISP[t]] + [f(bt[str(k)]) for k in KS] + [f(wc)])
    table(["Task", "K=0", "K=1", "K=2", "K=3", "within ceiling"], rows)
    d.add_paragraph().add_run("Cross-subject (LOSO), by task:").bold = True
    rows = []
    for t in TASKS:
        bt = R["eeg"]["by_task"][t]["loso"]
        rows.append([TDISP[t]] + [f(bt[str(k)]) for k in KS])
    table(["Task", "K=0", "K=1", "K=2", "K=3"], rows)
    img("_calibration_by_task.png", w=6.6)
    cap("Table/Figure 63.2: n-back calibrates fastest and highest (cross-session reaches ~0.83 by K=2; "
        "LOSO ~0.87 by K=3), colour also calibrates strongly, switch modestly; ROTATION does not "
        "calibrate at all (near chance at every K, within-ceiling ~0.49) because it carries no "
        "decodable load signal to personalize.")

    # 63.3 interpretation
    d.add_heading("63.3  Interpretation", level=2)
    normal(
        "The result reframes the generalization story. Cold-start transfer to a NEW session or a NEW "
        f"subject is weak - cross-session {f(o['cross_session']['0'])}, cross-subject "
        f"{f(o['loso']['0'])}, barely above chance - which matches every other honest estimate in this "
        "study and confirms the benchmark is leak-free (a leaking normalization would not sit at ~0.55 "
        "when the target contributes nothing). But a SHORT calibration changes the picture: giving the "
        "model about TWO labeled Easy/High blocks from the target lifts both regimes to near the "
        "within-subject ceiling (cross-session "
        f"{f(o['cross_session']['0'])} -> {f(o['cross_session']['2'])}; LOSO {f(o['loso']['0'])} -> "
        f"{f(o['loso']['2'])}), and three blocks reach it. So the honest thesis statement is not 'load "
        "does not generalize' but 'load decoding generalizes to a new session or person WITH a short "
        "per-person calibration' - the standard, deployable brain-computer-interface framing. Three "
        "details matter for a reader. (1) ONE calibration block barely helps (LOSO even dips): a mean "
        "and SD estimated from a single Easy and single High block are too noisy, so the personalization "
        "only pays off from two blocks. (2) The benefit is entirely where a load signal EXISTS: n-back "
        "calibrates fastest and highest, colour strongly, switch modestly, while rotation stays at "
        "chance for every K - you cannot personalize a signal that is not there (its within-subject "
        "ceiling is itself ~0.49). (3) The mechanism of the gain is per-person RE-CENTRING: the "
        "calibration blocks tell the model where this particular subject/session sits in feature space "
        "(the large between-subject and between-session offsets are what block cold-start transfer), and "
        "once that offset is removed the shared Easy-vs-High structure decodes. Adding physiology on top "
        "helps cross-session a little further but not cross-subject. Practically, a wearable load "
        "monitor built on these features would ask a new user for ~2 short labeled blocks and then "
        "decode their load at roughly within-session quality.")

    normal("One comparison caveat, quantified in the control below (63.4): the cross-session and LOSO "
           "curves should NOT be read against each other as 'cross-session vs cross-subject difficulty', "
           "because LOSO trains on far more data (11 source subjects, ~88 blocks) than cross-session "
           "(one other session, ~8 blocks). Each regime's calibration TREND is valid; their absolute "
           "levels are confounded by training-set size.")

    if L is not None:
        d.add_heading("63.4  Control - is the LOSO-vs-cross-session difference domain difficulty or "
                      "training-set size?", level=2)
        normal("To separate DOMAIN from DATA-AMOUNT, cross-subject (LOSO) was re-run pooling only n "
               "source SUBJECTS (n = 1, 2, 3, 5, 8, 11), each averaged over 10 random subject draws, at "
               "the cold start (K=0) and with 2 calibration blocks (K=2). If the LOSO 'advantage' were "
               "training-set size, LOSO with ONE source subject should fall to (or below) the "
               "cross-session level and climb as more subjects are pooled.")
        ns = L["nsrc"]
        rows = [[str(n), f(L["curves"]["overall"]["0"][i]), f(L["curves"]["nback"]["0"][i]),
                 f(L["curves"]["nback"]["2"][i])] for i, n in enumerate(ns)]
        table(["Source subjects pooled", "Overall LOSO K=0", "n-back LOSO K=0", "n-back LOSO K=2"], rows)
        cs = L["cross_session_ref"]
        cap(f"Table 63.4: LOSO cold-start accuracy RISES with the number of source subjects (n-back "
            f"{f(L['curves']['nback']['0'][0])} at 1 subject -> {f(L['curves']['nback']['0'][4])} at 8) "
            f"- so the full-LOSO level is training-set SIZE. At a MATCHED source size of one subject, LOSO "
            f"no longer beats cross-session (overall {f(L['curves']['overall']['0'][0])} vs cross-session "
            f"{cs['overall']['K0']}; n-back {f(L['curves']['nback']['0'][0])} vs {cs['nback']['K0']}, a "
            f"tie). With calibration (K=2) source size barely matters (n-back ~0.81 throughout). "
            f"Cross-session refs: overall K0 {cs['overall']['K0']}/K2 {cs['overall']['K2']}; n-back K0 "
            f"{cs['nback']['K0']}/K2 {cs['nback']['K2']}.")
        img("_loso_source_size.png", w=6.6)
        cap("Figure 63.4: LOSO accuracy vs number of source subjects, against the cross-session "
            "reference lines. When source size is matched (1 subject) the domain ordering is normal "
            "(cross-session >= LOSO); the full-LOSO edge is training-set size, not an easier domain. "
            "Each regime's calibration trend is the unconfounded result.")

    try:
        d.save(str(DOC))
        print("Appended section 63.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
