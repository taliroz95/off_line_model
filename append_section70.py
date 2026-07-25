"""append_section70.py - Section 70: Transfer Joint Matching (TJM) + Zhou cross-task regime. Reads
_stage2_block_results.json, _stage2_trial_results.json, _stage2_block_masked_results.json. Stand-alone
opening paragraph (no cross-references). NON-DESTRUCTIVE."""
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
B = json.load(open(HERE / "_stage2_block_results.json"))["block"]
T = json.load(open(HERE / "_stage2_trial_results.json"))["trial"]
MOD = [("eeg", "EEG (191)"), ("physio", "physio (22)"), ("both", "EEG+physio (213)")]


def triples(src, m, reg):
    o = src[m][reg]
    return f"{o['none']} / {o['znorm']} / {o['tjm']}"


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("70.") for p in d.paragraphs):
        raise SystemExit("Section 70 already present.")

    d.add_heading("70. Transfer Joint Matching domain adaptation and the cross-task transfer regime: "
                  "does instance re-weighting beat simple per-recording normalization?", level=1)
    prov.opening(d)
    prov.raw(d); prov.preprocessing(d)
    prov.windowing(d, "both the block level and the 8-second trial level")
    prov.features(d); prov.baseline(d)

    prov.stephead(d, 6, "This section's processing - the TJM adaptation and its comparators")
    prov.sub(d, "6.1", "The question", "an earlier test showed that matching second-order moments "
             "(covariance) or transporting the source cloud onto the target (Optimal Transport) does "
             "not beat a simple per-recording z-normalization for cross-subject/session transfer. TJM "
             "adds a DIFFERENT lever - down-weighting source samples that do not transfer - so it is "
             "worth a separate test.")
    prov.sub(d, "6.2", "none (baseline)", "pool the source recordings, standardize by the source, "
             "apply to the target; no adaptation.")
    prov.sub(d, "6.3", "z-norm (incumbent)", "z-score EACH recording (source and target) by its own "
             "mean and SD before pooling - removes each recording's location/scale offset.")
    prov.sub(d, "6.4", "Transfer Joint Matching (TJM)", "an unsupervised domain-adaptation method that "
             "jointly (i) matches the source and target distributions by minimizing their Maximum Mean "
             "Discrepancy in a shared kernel subspace and (ii) applies an L2,1-norm penalty on the "
             "SOURCE-instance rows that down-weights source samples which do not transfer (Long, Wang, "
             "Ding, Sun & Yu 2014). Implemented in kernel form with an RBF kernel (median-heuristic "
             "bandwidth, which keeps the kernel full-rank at the trial level) and solved by an iterated "
             "generalized eigen-decomposition; a linear SVM is then trained on the adapted source and "
             "tested on the target.")
    prov.sub(d, "6.5", "Leak-free", "TJM uses only the target's UNLABELED features to align (never its "
             "Easy/High labels), so it is transductive unsupervised adaptation, not label leakage.")

    prov.stephead(d, 7, "Decoding, splits & folds")
    prov.sub(d, "7.1", "Cross-subject (LOSO, ses-a)", "train the other 11 subjects of a task, test the "
             "held-out subject with no target labels; 48 folds.")
    prov.sub(d, "7.2", "Cross-session", "train one session, test the other session of the same subject "
             "and task, both directions; 96 folds.")
    prov.sub(d, "7.3", "Zhou cross-task regime", "the setup of Zhou et al. 2022 - for each ordered pair "
             "of DIFFERENT tasks A->B, the source domain is ALL recordings of task A (every subject, "
             "both sessions) and the target is each recording of task B, adapted and tested one at a "
             "time (12 ordered task pairs x the task-B recordings).")
    prov.sub(d, "7.4", "Model & metric", "linear SVM (C=1), balanced accuracy (chance 0.50); run for "
             "EEG only, physio only and EEG+physio, at the block and the 8 s trial level.")

    d.add_heading("70.1  Block level - none / z-norm / TJM", level=2)
    prov.table(d, ["Feature set", "cross-subject LOSO", "cross-session", "Zhou cross-task"],
               [[t, triples(B, m, "loso"), triples(B, m, "cross_session"), triples(B, m, "zhou")]
                for m, t in MOD])
    prov.cap(d, "Table 70.1: block-level balanced accuracy, each cell 'none / z-norm / TJM'. z-norm "
             "wins decisively for cross-subject and cross-session (EEG 0.639 and 0.700) with TJM far "
             "below it; TJM's ONLY positive is the Zhou cross-task regime (EEG 0.540, the best of the "
             "three there) - but that is near chance.")

    d.add_heading("70.2  Trial level - none / z-norm / TJM", level=2)
    prov.table(d, ["Feature set", "cross-subject LOSO", "cross-session", "Zhou cross-task"],
               [[t, triples(T, m, "loso"), triples(T, m, "cross_session"), triples(T, m, "zhou")]
                for m, t in MOD])
    prov.cap(d, "Table 70.2: 8 s trial-level. TJM is WORSE still - below the no-adaptation baseline in "
             "most cells - while z-norm remains the best method; the block-level Zhou edge disappears "
             "(EEG 0.503).")

    prov.img(d, "_fig70_tjm.png")
    prov.cap(d, "Figure 70.1: none (grey) / z-norm (blue) / TJM (red), EEG, by regime; block (left) and "
             "8 s (right). z-norm is the tallest bar for cross-subject and cross-session; TJM only "
             "edges the others in the near-chance cross-task (Zhou) regime and falls below baseline at "
             "the trial level.")
    d.add_heading("70.3  Interpretation", level=2)
    d.add_paragraph(
        "Transfer Joint Matching was tested because it attacks a lever that pure moment-matching and "
        "Optimal Transport do not: it re-weights individual SOURCE samples, down-weighting those that "
        "do not transfer, which could in principle help where some source subjects are poor donors. On "
        "this data it does not beat the simple per-recording z-normalization. For cross-subject and "
        "cross-session transfer z-norm wins by a wide margin (block EEG LOSO 0.639 vs TJM 0.538; "
        "cross-session 0.700 vs 0.546) and at the 8 s trial level TJM falls BELOW even the "
        "no-adaptation baseline, because its RBF-kernel alignment overfits the noise of single trials. "
        "The one place TJM is the best of the three methods is the Zhou cross-task regime (block EEG "
        "0.540, above z-norm's 0.510), where the subspace matching helps a little because a task->task "
        "shift is more than a pure location/scale offset - but the absolute level there is near chance, "
        "so cross-task remains the hard wall. The overall message is the same as for Optimal Transport: "
        "the between-subject and between-session shift is essentially a FIRST-MOMENT (location/scale) "
        "shift that a one-line per-recording z-score already removes, and neither covariance alignment, "
        "transport, nor instance re-weighting adds anything on top; instance re-weighting in particular "
        "did not unlock the cross-subject gain one might hope for from down-weighting weak source "
        "subjects. (References: Long, Wang, Ding, Sun & Yu 2014 CVPR - Transfer Joint Matching; Zhou, "
        "Huang, Zhang, Zhang & Xu 2022 - cross-task cognitive-workload recognition with EEG and domain "
        "adaptation; Gretton et al. 2012 JMLR - Maximum Mean Discrepancy.)")

    try:
        d.save(str(DOC)); print("Appended section 70.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
