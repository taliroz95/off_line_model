"""append_section67.py
Section 67: unsupervised domain-adaptation ladder (none / z-norm / CORAL / Optimal-Transport) for the
cold-start cross-subject and cross-session regimes. Fully self-contained, explicit opening paragraph
(NO cross-references). Reads _da_ladder_results.json. NON-DESTRUCTIVE (appends; guards if present).
"""
import sys
import json
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx
from docx.shared import Pt

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
R = json.load(open(HERE / "_da_ladder_results.json"))


def f(v):
    return f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "-"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("67.") for p in d.paragraphs):
        raise SystemExit("Section 67 already present.")

    def bold(t): p = d.add_paragraph(); p.add_run(t).bold = True
    def normal(t): d.add_paragraph(t, style="Normal")
    def stephead(n, t): p = d.add_paragraph(); p.add_run(f"Step {n} - {t}").bold = True
    def sub(num, title, text):
        p = d.add_paragraph(); p.add_run(f"{num}  ").bold = True
        if title: p.add_run(f"{title}: ").bold = True
        p.add_run(text); p.paragraph_format.left_indent = Pt(20)
    def table(h, rows):
        t = d.add_table(rows=1, cols=len(h)); t.style = "Light Grid Accent 1"
        for i, x in enumerate(h): t.rows[0].cells[i].text = x
        for r in rows:
            c = t.add_row().cells
            for i, v in enumerate(r): c[i].text = str(v)
    def cap(s): p = d.add_paragraph(s); p.runs[0].font.size = Pt(9); p.runs[0].italic = True

    d.add_heading("67. Unsupervised domain adaptation for cold-start generalization: does Optimal "
                  "Transport beat simple moment matching?", level=1)
    bold("Which steps lead me to the results that are shown in this section:")

    stephead(1, "Raw files")
    sub("1.1", "Source & labels", "BIDS EEG recordings, 12 subjects (001-013, no 006) x 2 sessions x 4 "
        "tasks = 96 recordings; Easy/High load fixed per block (order E,H,H,E,E,H,H,E).")

    stephead(2, "Preprocessing  (batch_preprocessed_data_25062026)")
    sub("2.1", "EEG", "standard_1020 montage, drop A1/A2 (62 EEG); zero-phase FIR 0.5-40 Hz; pyprep "
        "bad-channel interpolation; average reference; FastICA cardiac/ocular/muscle removal.")

    stephead(3, "Windowing / features / baseline")
    sub("3.1", "Blocks & features", "8 s windows per stimulus (EEG at 300 Hz), 191 EEG features (per-"
        "channel theta/alpha/beta + 5 workload aggregates), expressed in dB relative to rest; the "
        "trials of each block are averaged into ONE block-level feature vector (8 per recording).")

    stephead(4, "This section's processing - the domain-adaptation ladder")
    sub("4.1", "The problem", "cold-start transfer to a NEW subject or session is weak because each "
        "recording sits at a different location/scale in feature space (subject/session offsets). "
        "Domain adaptation tries to remove that shift using the target's UNLABELED features. Four "
        "methods are compared, all UNSUPERVISED (no target labels; a linear SVM is trained on the "
        "adapted source and tested on the target).")
    sub("4.2", "none (baseline)", "pool the source recordings, standardize by the source, apply to the "
        "target - no adaptation.")
    sub("4.3", "z-norm (1st-moment matching)", "z-score EACH recording by its OWN mean and SD (source "
        "recordings and the target) before pooling - removes each recording's location/scale offset.")
    sub("4.4", "CORAL (2nd-moment matching)", "align the source COVARIANCE to the target's by whitening "
        "the source with its covariance and re-colouring with the target's (Sun et al. 2016); run in a "
        "PCA subspace (8 components, fit on the source) because the block-level target has only ~8 "
        "blocks.")
    sub("4.5", "Optimal Transport (OT)", "compute the entropic-regularised (Sinkhorn) optimal-transport "
        "plan between the source and target feature clouds and map each source sample to the barycentre "
        "of the target mass it is coupled to, i.e. TRANSPORT the source onto the target distribution "
        "before training (Courty et al. 2017; Cuturi 2013); also in the 8-component PCA subspace.")
    sub("4.6", "Leak-free", "every method uses only the target's UNLABELED features to align (never its "
        "Easy/High labels), so this is transductive UNSUPERVISED adaptation, not label leakage.")

    stephead(5, "Regimes, model & metric")
    sub("5.1", "Cold start", "cross-subject (LOSO: train on the other 11 subjects of a task, test the "
        "held-out subject) and cross-session (train one session, test the other; both directions), "
        "with NO target labels (K=0). Linear SVM (C=1), block-level balanced accuracy (chance 0.50).")

    d.add_heading("67.1  Results", level=2)
    table(["Regime", "none (pooled)", "z-norm (1st moment)", "CORAL (2nd moment)", "OT (Sinkhorn)"],
          [["cross-subject (LOSO)", f(R["loso"]["none"]), f(R["loso"]["znorm"]),
            f(R["loso"]["coral"]), f(R["loso"]["ot"])],
           ["cross-session", f(R["cross_session"]["none"]), f(R["cross_session"]["znorm"]),
            f(R["cross_session"]["coral"]), f(R["cross_session"]["ot"])]])
    cap("Table 67.1: cold-start (no target labels) balanced accuracy. z-norm and OT both lift the "
        "~0.55 baseline substantially; OT does NOT beat z-norm (a tie at LOSO, z-norm higher at "
        "cross-session); CORAL fails (~baseline or worse).")

    d.add_heading("67.2  Interpretation", level=2)
    normal(
        "Optimal-Transport domain adaptation was tested because it is a recognised, powerful method for "
        "cross-subject/session EEG transfer, and the question was whether it beats the simple "
        "per-recording normalization already in use. It does NOT. Three findings. (1) Both z-norm and "
        f"OT recover most of the cold-start gap using ONLY the target's unlabeled features - LOSO "
        f"{f(R['loso']['none'])} -> {f(R['loso']['znorm'])} (z-norm) / {f(R['loso']['ot'])} (OT); "
        f"cross-session {f(R['cross_session']['none'])} -> {f(R['cross_session']['znorm'])} (z-norm) / "
        f"{f(R['cross_session']['ot'])} (OT). So unsupervised, LABEL-FREE adaptation genuinely works "
        "here. (2) But OT gives NO advantage over first-moment z-normalization: the two TIE on "
        "cross-subject and z-norm is HIGHER on cross-session. (3) CORAL, which matches second-order "
        "moments, does not help (about the no-adaptation level or slightly worse), because the "
        "block-level target has only ~8 blocks - far too few to estimate a reliable covariance for "
        "second-order alignment. The reason OT and CORAL add nothing is diagnostic: the between-subject "
        "and between-session shift here is essentially a FIRST-MOMENT (location/scale) shift, which a "
        "per-recording z-score already removes; there is little higher-order geometric distortion for "
        "OT to correct. Practically, this means the right generalization lever is simple per-recording "
        "normalization (unsupervised, robust, one line) rather than a heavier transport method, and it "
        "also establishes a complementary deployment route: with only the person's UNLABELED data, "
        "cross-subject/session decoding rises from ~0.55 to ~0.64-0.70 with no calibration labels at "
        "all. (References: Courty, Flamary, Tuia & Rakotomamonjy 2017 IEEE TPAMI - Optimal Transport "
        "for Domain Adaptation; Cuturi 2013 NeurIPS - Sinkhorn distances; Sun, Feng & Saenko 2016 AAAI "
        "- CORAL.)")

    p = d.add_paragraph()
    p.add_run("Note on leakage - is the z-scoring leak-free? ").bold = True
    p.add_run(
        "The per-recording z-normalization (and CORAL and OT) used here is UNSUPERVISED and "
        "TRANSDUCTIVE, and the distinction matters. It is LEAK-FREE with respect to the LABEL: each "
        "recording's mean and SD are computed from FEATURE VALUES ONLY and never use the Easy/High "
        "labels, so they cannot encode the label - a label-permutation control returns chance (~0.50). "
        "It is, however, TRANSDUCTIVE: the target recording is normalized using its OWN (unlabeled) "
        "samples, including the very samples that are then decoded. This is the standard, intended "
        "setting for unsupervised domain adaptation - the premise is precisely that the target's "
        "UNLABELED data is available at adaptation time - so it is correct here, but it must be read "
        "as such. It is more permissive than two stricter setups: (i) a strictly INDUCTIVE calibration, "
        "which normalizes the target using ONLY a few LABELED calibration blocks and never lets the "
        "held-out test blocks enter any statistic (that setting sits at ~0.55 cold-start with no target "
        "data and rises only as labeled blocks are added); and (ii) a strictly CAUSAL/online setup, "
        "which would normalize each incoming trial from a RUNNING estimate over only the PRECEDING "
        "trials, never peeking at future/test samples. The accuracies in this section are therefore the "
        "OFFLINE, unlabeled-target scenario - legitimate and standard for unsupervised adaptation, not "
        "label leakage, but to be reported as transductive and not conflated with a strictly online "
        "deployment.")

    try:
        d.save(str(DOC)); print("Appended section 67.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
