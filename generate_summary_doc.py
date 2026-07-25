"""generate_summary_doc.py
Builds a Word (.docx) summary of the analysis-pipeline work and findings.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = Path(r"C:\Users\USER\PycharmProjects\off_line_model\analysis_summary.docx")
CHART = Path(r"C:\Users\USER\PycharmProjects\off_line_model\_leakfree_per_task.png")

# Leak-free (block-grouped CV) balanced accuracy per task
PER_TASK = {
    "color":    (0.569, 0.540),
    "nback":    (0.661, 0.674),
    "rotation": (0.430, 0.422),
    "switch":   (0.457, 0.491),
}


def build_chart():
    tasks = list(PER_TASK.keys())
    lin = [PER_TASK[t][0] for t in tasks]
    rbf = [PER_TASK[t][1] for t in tasks]
    x = np.arange(len(tasks)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(x - w/2, lin, w, label="Linear SVM", color="#1F3B73")
    ax.bar(x + w/2, rbf, w, label="RBF SVM", color="#7FA1D6")
    ax.axhline(0.5, color="#B01A1A", linestyle="--", linewidth=1.2, label="chance (0.50)")
    ax.set_xticks(x); ax.set_xticklabels(tasks)
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0.35, 0.75)
    ax.set_title("Leak-free within-subject decoding by task (block-grouped CV)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    for xi, v in zip(x - w/2, lin):
        ax.text(xi, v + 0.005, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    for xi, v in zip(x + w/2, rbf):
        ax.text(xi, v + 0.005, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(str(CHART), dpi=150)
    plt.close(fig)

doc = Document()

# ----- base styles -----
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)

ACCENT = RGBColor(0x1F, 0x3B, 0x73)
RED    = RGBColor(0xB0, 0x1A, 0x1A)


def heading(text, level=1, color=ACCENT):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = color
    return h


def para(text, bold=False, italic=False, color=None, size=11, align=None, space_after=6):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold; r.italic = italic; r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        r = p.add_run(bold_prefix); r.bold = True
    p.add_run(text)
    return p


def table(headers, rows, bold_last_row=False):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]
        c.text = ""
        run = c.paragraphs[0].add_run(h); run.bold = True; run.font.size = Pt(10)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, val in enumerate(row):
            cells[j].text = ""
            run = cells[j].paragraphs[0].add_run(str(val))
            run.font.size = Pt(10)
            if bold_last_row and i == len(rows) - 1:
                run.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


# =============================================================================
# TITLE
# =============================================================================
title = doc.add_heading("Cognitive-Load Cross-Generalization Pipeline", level=0)
for r in title.runs:
    r.font.color.rgb = ACCENT
para("Work summary and key findings", italic=True, size=13, align=WD_ALIGN_PARAGRAPH.LEFT)
para("Dataset: CogLoad multimodal (EEG + ECG + GSR + Respiration), VARICA-preprocessed. "
     "8 subjects (sub-001..005, 007..009), 2 sessions (ses-a / ses-b), 4 tasks "
     "(color, nback, rotation, switch) = 64 recordings.", space_after=10)

# =============================================================================
# 1. EXECUTIVE SUMMARY
# =============================================================================
heading("1. Executive summary", 1)
para("Starting from a single large, hard-to-follow analysis script, the analysis was rebuilt into a "
     "clean, modular, and fast pipeline, and then extended to three generalization analyses "
     "(across sessions, tasks, and subjects). During validation a critical issue was uncovered:")
para("An apparently strong within-recording decoding accuracy (~0.90 balanced accuracy) was almost "
     "entirely an artefact of DATA LEAKAGE caused by block-structured labels and random "
     "cross-validation. With a leak-free, block-aware evaluation the true within-subject accuracy "
     "drops to ~0.53 (near chance), with the notable exception of the n-back task (~0.66).",
     bold=True, color=RED, space_after=10)

# =============================================================================
# 2. PIPELINE REBUILD
# =============================================================================
heading("2. Pipeline rebuild", 1)
heading("2.1 Minimal analysis", 2)
para("The original script mixed feature extraction, SVM training/testing, and a large amount of "
     "plotting and placeholder (always-NaN) features. A minimal copy was produced that keeps only the "
     "code that affects results. The placeholder features were always discarded by the source-NaN "
     "filter, so removing them leaves the SVM results unchanged.")
para("Features actually used:")
bullet("theta / alpha / beta band power per EEG channel.", "EEG: ")
bullet("frontal theta, posterior alpha, low-beta, theta/alpha ratio, engagement index.", "Workload EEG (5): ")
bullet("mean/std RR, mean/std HR, LF, HF, LF/HF.", "ECG: ")
bullet("mean/std SCL, slope SCL, SCR count, mean SCR amplitude/latency, SCR area.", "GSR: ")
bullet("rate per minute, respiration amplitude.", "RESP: ")

heading("2.2 Split into three stages", 2)
para("The pipeline was split into independent, re-runnable stages that exchange CSV files:")
bullet("extract_physio_features.py -> features_physio/<label>_physio.csv", "1. ")
bullet("extract_eeg_features.py -> features_eeg/<label>_eeg.csv", "2. ")
bullet("train_test_model.py (loads both, runs the SVM cross-generalization).", "3. ")

# =============================================================================
# 3. PERFORMANCE
# =============================================================================
heading("3. Performance fix (the 'slow loading')", 1)
para("The perceived slow 'loading' was not disk I/O (under 1 s/file) but the EEG feature extraction "
     "running under the same status message. Cause: the data is 1200 Hz with 62 EEG channels, and the "
     "Welch PSDs were computed twice per channel/trial over very large FFTs.")
table(["Stage", "Before", "After"],
      [["Raw read + preload", "~0.8 s", "~0.8 s"],
       ["EEG feature extraction", "~336 s/file", "~25 s/file"],
       ["Per file (total)", "~347 s", "~27 s"],
       ["Full 64-file batch", "~6 hours", "~29 minutes"]],
      bold_last_row=True)
para("Speedup ~13x, achieved by: downsampling to 300 Hz (features only need <=30 Hz; Nyquist 150 Hz "
     "keeps wide margin and shrinks every FFT ~4x), one vectorized data read instead of 62 per-channel "
     "reads, and a single channel pass. The two Welch configurations themselves are unchanged; only the "
     "sample rate changes, so feature values differ very slightly from a 1200 Hz run (expected with "
     "resampling).", space_after=10)

# =============================================================================
# 4. ROBUSTNESS
# =============================================================================
heading("4. Robustness fix (recurring KeyboardInterrupt)", 1)
para("Scripts intermittently crashed with KeyboardInterrupt at input(). The cause was a blocking "
     "input() prompt in a non-interactive run environment (e.g. the PyCharm Run window), where a SIGINT "
     "surfaces on the blocked call. All scripts were converted to config-driven settings at the top of "
     "the file (RUN_BATCH, FILES, FEATURE_SET, etc.); input() is now only used as a fallback when a real "
     "terminal is attached, so the error class is eliminated.")

# =============================================================================
# 5. GENERALIZATION ANALYSES
# =============================================================================
heading("5. Generalization analyses", 1)
para("Three dimensions were implemented (Linear + RBF SVM, balanced accuracy, macro-averaged across "
     "folds). Training can pool several recordings; the pipeline is drop-NaN-cols -> drop-low-variance "
     "-> z-score on the training set -> SVM.")
bullet("train ses-a, test ses-b, same task; per (subject, task).", "Across sessions: ")
bullet("first sessions only; train 3 tasks, test the held-out task; per subject.", "Across tasks (leave-one-task-out): ")
bullet("first sessions only; per task, train N-1 subjects, test the held-out subject.", "Across subjects (leave-one-subject-out): ")
para("Results (mean balanced accuracy over 32 folds each):")
table(["Analysis", "Linear", "RBF"],
      [["Across sessions", "0.546 +/- 0.073", "0.517 +/- 0.037"],
       ["Across tasks (LOTO)", "0.521 +/- 0.061", "0.516 +/- 0.066"],
       ["Across subjects (LOSO)", "0.504 +/- 0.038", "0.512 +/- 0.046"]])
para("All three are close to chance (0.50).", italic=True, space_after=10)

# =============================================================================
# 6. KEY FINDING: LEAKAGE
# =============================================================================
heading("6. KEY FINDING - data leakage", 1, color=RED)
para("To check whether the near-chance cross-generalization sat on top of an informative within-subject "
     "model, a within-recording baseline was run. Random k-fold CV gave ~0.90 balanced accuracy - "
     "seemingly strong. However, the Easy/High label is assigned PER BLOCK (many consecutive trials "
     "share a label), so random CV places trials from the same block in both train and test. The "
     "classifier then memorizes block-specific 'fingerprints' rather than cognitive load.")
para("A leak-free evaluation (StratifiedGroupKFold grouped by block: whole blocks held out, both classes "
     "kept per fold) collapses the result:")
table(["Evaluation", "Linear", "RBF"],
      [["Within-recording, random CV (LEAKY)", "0.901", "0.855"],
       ["Within-subject, block-grouped CV (leak-free)", "0.529 +/- 0.185", "0.532 +/- 0.178"],
       ["Cross-session / task / subject", "0.50 - 0.55", "0.51 - 0.52"]])
para("The ~0.90 was a leakage artefact. The honest within-subject accuracy (~0.53) is essentially the "
     "same as the cross-generalization results: there is no strong within-subject model to generalize "
     "from in the first place.", bold=True, color=RED, space_after=10)

heading("6.1 Leak-free accuracy by task", 2)
para("Broken down by task, the leak-free within-subject result is driven almost entirely by n-back; "
     "color is weakly above chance, and rotation/switch are at or below chance.")
table(["Task", "Linear", "RBF"],
      [["n-back",   "0.661", "0.674"],
       ["color",    "0.569", "0.540"],
       ["switch",   "0.457", "0.491"],
       ["rotation", "0.430", "0.422"]])
build_chart()
doc.add_picture(str(CHART), width=Inches(5.6))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
para("Balanced accuracy per task (block-grouped CV); dashed line = chance.",
     italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

# =============================================================================
# 7. DIAGNOSIS
# =============================================================================
heading("7. Diagnosis - why the signal is weak", 1)
para("(1) Labels are correct. Block -> condition patterns match the experiment design exactly "
     "([Easy, High, High, Easy, ...] and the 6-block early-color variant), with no mixed-label blocks. "
     "The weak signal is not a labelling error.")
para("(2) Marginal feature separability (trial-level AUC, averaged over recordings; distance from 0.50 "
     "= separation):")
table(["Task", "mean |AUC-0.5|", "Best feature (AUC)"],
      [["n-back", "0.144", "beta_power_CP2 (0.26) - real effect"],
       ["switch", "0.033", "gsr_mean_SCR_amplitude (0.59)"],
       ["color", "0.032", "~ none (best 0.40)"],
       ["rotation", "0.025", "~ none"]])
para("Only n-back carries a clear, repeatable load effect (central/parietal beta and alpha power), "
     "consistent with its ~0.66 leak-free score. In switch/rotation only the physiologically expected "
     "features (GSR level / SCR amplitude, workload theta/alpha ratio) rise weakly above noise; color "
     "shows essentially nothing.")
para("(3) Block vs condition variance (eta^2, fraction of feature variance explained, averaged over "
     "features and recordings):")
table(["Grouping", "Variance explained"],
      [["Condition (Easy / High) - the signal we want", "5.2%"],
       ["Block identity - the nuisance", "22.6%"]])
para("Features vary ~4x more by which block they came from than by condition. This block-to-block drift "
     "(slow EEG/physio state changes, electrode drift, time-on-task) is exactly what a leaky random-CV "
     "classifier exploits, and why it reached ~0.90 while the true load signal is small.", space_after=10)

# =============================================================================
# 8. CONCLUSIONS
# =============================================================================
heading("8. Conclusions and recommendations", 1)
bullet("Report the leak-free, block-aware numbers. The ~0.90 random-CV figure must not be used.", "")
bullet("Cross-session/task/subject results near chance are genuine, not a bug and not the downsampling.", "")
bullet("n-back shows real (if modest) decodable load; the other tasks are weak to absent.", "")
bullet("Always hold out whole blocks (group by block) in any within-recording evaluation.", "")
bullet("Possible next steps: focus on n-back and the physiologically-grounded features, regress out "
       "block/time-on-task drift, or aggregate to block-level decoding.", "")

# =============================================================================
# 9. PREPROCESSING REVIEW
# =============================================================================
heading("9. Is the problem in the preprocessing?", 1)
para("The preprocessing pipeline (preprocessing_autobatch_28052026_final.py) was reviewed in detail and "
     "is methodologically sound: order of operations is correct (filter -> task-block extraction -> "
     "bad-channel interpolation -> average reference -> ICA on a 1 Hz high-pass, 300 Hz copy -> apply); "
     "the 0.5-40 Hz EEG band-pass preserves theta/alpha/beta; and the ICA is conservative - it removes "
     "only ECG, clean EOG, and muscle components (brain components are kept). No bug was found that "
     "would erase or fabricate the Easy/High difference, and the block-vs-condition imbalance is "
     "physiological state/drift, not an artefact the pipeline can remove.")
para("This was then tested empirically. The most signal-relevant ICA step (muscle-IC removal, which "
     "touches the beta band the features use) was disabled, and 3 n-back recordings were re-preprocessed, "
     "re-featured, and re-evaluated with the leak-free block-CV. ICA is seeded (random_state=42), so the "
     "current pipeline reproduces the existing data exactly and serves as the baseline.")
table(["Recording", "Current lin", "Tweak lin", "Current rbf", "Tweak rbf"],
      [["nback_01a", "0.500", "0.469", "0.537", "0.587"],
       ["nback_02a", "0.694", "0.538", "0.712", "0.631"],
       ["nback_03a", "0.863", "0.837", "0.831", "0.850"],
       ["MEAN", "0.685", "0.615", "0.694", "0.690"]],
      bold_last_row=True)
para("Delta (tweak - current): linear -0.071, RBF -0.004. A meaningful preprocessing change did NOT "
     "improve the leak-free signal - it was slightly worse or unchanged. Conclusion: the preprocessing "
     "is not the bottleneck, and improving it will not rescue the accuracies. (Caveat: one perturbation, "
     "one direction, three files - it does not prove no change could ever help, but it strongly "
     "indicates preprocessing is not where the gains are.)", bold=True, space_after=10)

# =============================================================================
# 10. BEHAVIOURAL-LEARNING THEORY
# =============================================================================
heading("10. Does the design label miss the real load? (behavioural learning)", 1)
para("Hypothesis tested: subjects may LEARN over the session, so later 'hard' blocks become easier "
     "(lower load). If so, the per-block Easy/Hard design label would be a poor target, and the EEG "
     "drift would partly reflect changing load - and a behavioural target might decode better. "
     "All 8 first-session behavioural files were analysed.")
para("Manipulation check - the design labels are behaviourally valid (Hard is genuinely harder):")
table(["Task", "Acc easy", "Acc hard", "RT effect"],
      [["colors",   "0.856", "0.740", "+0.135 s"],
       ["nback",    "0.998", "0.923", "(RT sparse)"],
       ["switch",   "0.930", "0.837", "+0.082 s"],
       ["rotation", "0.870", "0.867", "+0.587 s (slower)"]])
para("Learning is present but task-dependent: strong in colors (RT-vs-block Spearman -0.48; hard-block "
     "RT speeds up 0.97 -> 0.84 s), mild in n-back, weak in rotation/switch. The Easy-Hard performance "
     "gap shrinks clearly only in n-back (5/8 subjects). The EEG/physio per-block drift correlates with "
     "block ORDER (time) about as much as with behaviour or condition - i.e. the drift is largely "
     "time/state, only partly load.")
para("Decoding a behavioural target (within-block RT slow-vs-fast, leak-safe) vs the design label:")
table(["Task", "RT-target lin", "RT-target rbf", "Design label (block-CV)"],
      [["colors",   "0.522", "0.542", "0.569"],
       ["rotation", "0.465", "0.506", "0.430"],
       ["switch",   "0.516", "0.530", "0.457"]])
para("Verdict: the theory is partly correct descriptively (subjects do learn, especially in colors; "
     "n-back's Easy-Hard gap does shrink), so the design label is a somewhat noisy load proxy. But it "
     "does NOT explain or fix the near-chance decoding: the labels are behaviourally valid, and cleaner "
     "behavioural targets (within-block RT, and a per-trial error-or-slow label, below) decode just as "
     "poorly leak-free. The bottleneck is the features not encoding single-trial load - not the choice "
     "of label.", bold=True, space_after=8)

heading("10.1 Per-trial performance label (error or slow = high load)", 2)
para("A further proposal: instead of the per-block design label, label EACH TRIAL by its own outcome - "
     "high-load if the subject made a MISTAKE or was CORRECT but SLOWER than the recording's median "
     "correct-trial RT; low-load if correct and fast. This is the most direct behavioural load proxy. "
     "Decoded leak-safe (block-grouped CV) and, for reference, with random 5-fold CV (all four tasks).")
table(["Task", "block-CV (leak-safe)", "random CV (optimistic)", "design label"],
      [["colors",   "0.531 / 0.523", "0.580 / 0.559", "0.569"],
       ["nback",    "0.527 / 0.500", "0.516 / 0.500", "0.661"],
       ["rotation", "0.520 / 0.538", "0.551 / 0.611", "0.430"],
       ["switch",   "0.520 / 0.523", "0.622 / 0.657", "0.457"]])
para("(values are linear / RBF balanced accuracy). Leak-safe it is again near chance (~0.52). The "
     "random-CV column looks higher (switch 0.62-0.66) but that is the SAME leakage already identified - "
     "held-out trials share their block/time neighbourhood with training. n-back is a special case: its "
     "RT is sparse (responses on ~15% of trials) and errors are rare, so only ~12% of trials are "
     "'high-load' - a degenerate, imbalanced target (RBF collapses to the majority class, 0.500). "
     "Importantly, n-back's real signal is on the DESIGN label (2-back vs 0-back working-memory load, "
     "0.66), not on trial-by-trial performance. So a per-trial performance label does not help: across "
     "every labelling scheme tried (design block, within-block RT, per-trial error-or-slow), the "
     "features do not carry decodable single-trial load once leakage is removed.", space_after=8)
para("Method notes: reaction times use CORRECT trials only throughout; per-block accuracy includes "
     "errors (as 0) while per-block RT does not; the per-trial label above folds errors in as high-load. "
     "The colors EASY level differs by subject (n_2 for 001-003, n_1 for 004+; HARD stayed n_4) - both "
     "treated as 'easy'; trial counts match the EEG per subject (120 for 001-003, 128 for 004+).",
     italic=True, size=9, space_after=10)

# =============================================================================
# APPENDIX: FILES
# =============================================================================
heading("Appendix - scripts produced", 1)
files = [
    ("analysis_generalization_minimal.py", "Minimal single-file analysis (original logic, trimmed)."),
    ("extract_physio_features.py", "Stage 1: ECG/GSR/RESP feature extraction -> CSV."),
    ("extract_eeg_features.py", "Stage 2: EEG + workload feature extraction (downsampled, fast) -> CSV."),
    ("train_test_model.py", "Stage 3: SVM cross-generalization on saved features."),
    ("generalization_across_sessions.py", "Dim 1: ses-a -> ses-b, per task."),
    ("generalization_across_tasks_loto.py", "Dim 2: leave-one-task-out, first sessions."),
    ("generalization_across_subjects_loso.py", "Dim 3: leave-one-subject-out per task, first sessions."),
    ("within_recording_baseline.py", "Within-recording random-CV baseline (leaky; sanity check)."),
    ("within_subject_blockcv.py", "Leak-free within-subject block-grouped CV."),
    ("diagnose_load_signal.py", "Diagnostic: label sanity, marginal AUC, block-vs-condition variance."),
    ("test_preproc_sensitivity.py", "Empirical preprocessing-sensitivity test (muscle-IC removal off)."),
    ("behavioral_learning_analysis.py", "Behavioural manipulation check, learning, and feature-drift link."),
    ("decode_behavioral_target.py", "Decodes a within-block RT behavioural target vs the design label."),
    ("decode_trial_performance_label.py", "Decodes a per-trial error-or-slow performance label."),
]
for name, desc in files:
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(name + " - "); r.bold = True
    p.add_run(desc)

doc.save(str(OUT))
print(f"Saved: {OUT}")
