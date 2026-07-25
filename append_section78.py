"""append_section78.py - Section 78: is the later-hard-block neural habituation behavioural
disengagement? Per-block n-back accuracy and RT. Reads _beh_block_stats.json. Stand-alone opening
paragraph (behavioural analysis - no EEG steps). NON-DESTRUCTIVE."""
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
S = json.load(open(HERE / "_beh_block_stats.json"))


def cell(v):
    return "-" if v is None else v


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("78.") for p in d.paragraphs):
        raise SystemExit("Section 78 already present.")

    d.add_heading("78. Is the later-hard-block neural habituation behavioural disengagement? Per-block "
                  "n-back accuracy and reaction time", level=1)
    prov.opening(d)

    prov.stephead(d, 1, "Raw behavioural files")
    prov.sub(d, "1.1", "Source", "the per-trial n-back behavioural logs (Subjects/'results only'/{a,b}/"
             "subj_0XX{a,b}_nback_*.xlsx), one spreadsheet per recording.")
    prov.sub(d, "1.2", "Dataset", "12 subjects (001-013, no 006) x 2 sessions = 24 n-back recordings.")
    prov.sub(d, "1.3", "Columns used", "block_num (1-8); condition (back_0 = Easy 0-back, back_2 = High "
             "2-back); correct_response (keypress = a TARGET/match requiring a response, no_keypress = "
             "non-target); correct (True/False); reaction_time (seconds); phase (TRAIN/TEST).")

    prov.stephead(d, 2, "Trial selection & labels")
    prov.sub(d, "2.1", "Test phase only", "keep phase == TEST (practice/training trials dropped).")
    prov.sub(d, "2.2", "Targets & hits", "a TARGET is a trial with correct_response == keypress "
             "(a match requiring a response); a HIT is a correctly answered target.")
    prov.sub(d, "2.3", "Block design", "the blocks alternate in the fixed order E,H,H,E,E,H,H,E, so "
             "each recording has 4 High blocks and 4 Easy blocks, and 'later' High blocks occur toward "
             "the end of the session.")

    prov.stephead(d, 3, "Per-block metrics")
    prov.sub(d, "3.1", "Four metrics per block", "overall accuracy (fraction of all test trials "
             "correct), target hit-rate (fraction of targets detected), miss-rate (1 - hit-rate), and "
             "mean reaction time on hits (seconds).")

    prov.stephead(d, 4, "This section's processing - the disengagement test")
    prov.sub(d, "4.1", "The hypothesis", "the later High-load blocks show a neural 'habituation' - "
             "fronto-central low-beta and posterior alpha rise across the session, so the High blocks "
             "look progressively LESS loaded. One explanation is DISENGAGEMENT (participants trying less "
             "toward the end), which predicts that on the later High blocks accuracy DROPS and RT RISES "
             "(or misses climb). The alternative is EFFICIENT habituation, where performance is "
             "MAINTAINED while the neural cost falls.")
    prov.sub(d, "4.2", "Early vs late", "within each condition the blocks are ranked by time (1st..4th "
             "High block; 1st..4th Easy block) and the early half (ranks 1-2) is compared with the late "
             "half (ranks 3-4).")
    prov.sub(d, "4.3", "Within-recording trend", "for EACH recording a Spearman correlation between "
             "block-order and each metric is computed, and the distribution of these per-recording "
             "correlations is tested across recordings - a WITHIN-recording test, so a genuine "
             "disengagement trend cannot be hidden by averaging across recordings.")
    prov.sub(d, "4.4", "Heterogeneity flag", "each recording is also classified by whether its late "
             "High blocks show the full disengagement signature: hit-rate down by >0.05 AND RT up by "
             ">0.02 s.")

    prov.stephead(d, 5, "Statistics")
    prov.sub(d, "5.1", "Test", "Wilcoxon signed-rank across recordings on the per-recording Spearman "
             "rho (against 0), alongside the early-vs-late means. The n varies by metric because "
             "ceiling metrics (Easy accuracy is ~1.0) are constant within a recording and drop out.")

    d.add_heading("78.1  Do the later HIGH blocks get worse? (per-recording trend, 24 recordings)",
                  level=2)
    T = S["test"]["High"]
    rows = [["overall accuracy", T["overall_acc"]["early"], T["overall_acc"]["late"],
             f"{T['overall_acc']['delta']:+.3f}", f"{T['overall_acc']['median_rho']:+.2f}",
             T["overall_acc"]["p"], f"{T['overall_acc']['n_neg']}/{T['overall_acc']['n']}"],
            ["target hit-rate", T["target_hit"]["early"], T["target_hit"]["late"],
             f"{T['target_hit']['delta']:+.3f}", f"{T['target_hit']['median_rho']:+.2f}",
             T["target_hit"]["p"], f"{T['target_hit']['n_neg']}/{T['target_hit']['n']}"],
            ["mean RT (hits)", T["mean_rt"]["early"], T["mean_rt"]["late"],
             f"{T['mean_rt']['delta']:+.3f}", f"{T['mean_rt']['median_rho']:+.2f}",
             T["mean_rt"]["p"], f"{T['mean_rt']['n_neg']}/{T['mean_rt']['n']}"],
            ["miss-rate", T["miss_rate"]["early"], T["miss_rate"]["late"],
             f"{T['miss_rate']['delta']:+.3f}", f"{T['miss_rate']['median_rho']:+.2f}",
             T["miss_rate"]["p"], f"{T['miss_rate']['n_neg']}/{T['miss_rate']['n']}"]]
    prov.table(d, ["High-block metric", "early (1-2)", "late (3-4)", "late-early", "median rho",
                   "p", "# neg/n"], rows)
    prov.cap(d, "Table 78.1: on the later High blocks accuracy and hit-rate are essentially flat (all "
             "ns) and RT does not rise - if anything it falls slightly (ns) - the OPPOSITE of the "
             "slow-and-sloppy pattern disengagement would predict. The '# neg' column shows the trend "
             "is split roughly evenly across recordings, not consistent.")

    d.add_heading("78.2  Per-recording heterogeneity and the one significant time effect", level=2)
    HE = S["hetero"]; ER = S["test"]["Easy"]["mean_rt"]
    prov.table(d, ["Observation", "value"],
               [["High blocks with hit-rate DROP late", f"{HE['hit_down_late']}/{HE['n']}"],
                ["High blocks with RT SLOWER late", f"{HE['rt_slower_late']}/{HE['n']}"],
                ["High blocks with full disengagement signature (hit down & RT up)",
                 f"{HE['disengagement_quadrant']}/{HE['n']}"],
                ["Easy-block RT change (early->late)", f"{ER['early']:.3f} -> {ER['late']:.3f} s "
                 f"(delta {ER['delta']:+.3f}, p={cell(ER['p'])})"]])
    prov.cap(d, "Table 78.2: the effect is HETEROGENEOUS, not uniform - about half the recordings show "
             "some late hit drop, but only 5 of 24 show the full disengagement signature. The only "
             "significant time effect is a small RT SLOWING on the trivial Easy (0-back) blocks "
             "(p=0.002), where accuracy stays perfect - ordinary time-on-task, not disengagement.")

    d.add_heading("78.3  Interpretation", level=2)
    d.add_paragraph(
        "The question was whether the neural 'habituation' of the later High-load blocks (fronto-central "
        "low-beta and posterior alpha rising across the session, so the High blocks look progressively "
        "less loaded) reflects participants DISENGAGING - trying less toward the end. The behaviour says "
        "it does not, at the group level. On the later High blocks overall accuracy and target hit-rate "
        "are flat (0.931 -> 0.935 and 0.818 -> 0.789, both non-significant), misses do not climb "
        "(non-significant), and reaction time does not rise - it is, if anything, slightly FASTER "
        "(0.723 -> 0.687 s, non-significant). A disengaged, checked-out participant gets slow and "
        "sloppy; getting a little faster while holding accuracy is the opposite, a mild speed shift, and "
        "there is real head-room to have detected a drop because the High-block hit-rate (~0.80) is not "
        "at ceiling. Importantly this is a WITHIN-recording result - each recording's own block-order "
        "trend was measured and the trends were then tested across recordings - so the flat outcome is "
        "not an artefact of averaging opposing declines and improvements. It is, however, HETEROGENEOUS "
        "rather than uniformly flat: about half the recordings show some late hit-rate slippage, and 5 "
        "of the 24 show the full disengagement signature (hit-rate down and RT up), so a minority of "
        "sessions do look partly disengaged and are worth flagging per subject. The only statistically "
        "reliable time effect anywhere is a small reaction-time slowing on the TRIVIAL Easy (0-back) "
        "blocks (0.508 -> 0.541 s, p=0.002) with accuracy pinned at ceiling - a benign time-on-task "
        "slowing on the easy condition, which is the wrong condition and the wrong sign to explain the "
        "High-block neural drift. The decisive contrast is one of CONSISTENCY: the neural habituation is "
        "seen in almost every subject, whereas the behavioural change is split roughly fifty-fifty and "
        "does not reach significance; if the neural drift were driven by disengagement, behaviour would "
        "have to decline in step and consistently, and it does not. The later-hard-block neural "
        "habituation is therefore best read as EFFICIENT adaptation - the same performance achieved at a "
        "lower neural cost as the task becomes familiar - and not as a withdrawal of effort, with the "
        "caveat that a handful of individual sessions show behavioural slippage that could be partial "
        "disengagement. The clean confirmatory test, left as a next step, is to correlate each "
        "recording's NEURAL drift slope directly against its BEHAVIOURAL slope: if even the five "
        "flagged sessions fail to link the two, the decoupling is complete.")

    try:
        d.save(str(DOC)); print("Appended section 78.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
