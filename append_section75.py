"""append_section75.py - Section 75: online/causal (real-time) deployment simulation. Reads
_online_causal_results.json, embeds _online_causal.png. Stand-alone opening paragraph. NON-DESTRUCTIVE."""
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
R = json.load(open(HERE / "_online_causal_results.json"))
ROWS = [("block", "eeg", "loso", "block", "EEG", "cross-subject"),
        ("block", "eeg", "cross_session", "block", "EEG", "cross-session"),
        ("block", "both", "loso", "block", "EEG+physio", "cross-subject"),
        ("block", "both", "cross_session", "block", "EEG+physio", "cross-session"),
        ("trial", "eeg", "loso", "8 s", "EEG", "cross-subject"),
        ("trial", "eeg", "cross_session", "8 s", "EEG", "cross-session"),
        ("trial", "both", "loso", "8 s", "EEG+physio", "cross-subject"),
        ("trial", "both", "cross_session", "8 s", "EEG+physio", "cross-session")]


def main():
    d = docx.Document(str(DOC))
    if any(p.text.strip().startswith("75.") for p in d.paragraphs):
        raise SystemExit("Section 75 already present.")

    d.add_heading("75. Online/causal deployment: the true real-time accuracy when normalization may "
                  "use only past data", level=1)
    prov.opening(d)
    prov.raw(d); prov.preprocessing(d)
    prov.windowing(d, "both the block level and the 8-second trial level")
    prov.features(d); prov.baseline(d)

    prov.stephead(d, 6, "This section's processing - three normalization scenarios, strictest first")
    prov.sub(d, "6.1", "The question", "the per-recording z-normalization used elsewhere normalizes a "
             "target recording by the mean and SD of ALL its samples, including the very samples being "
             "decoded - correct for OFFLINE analysis but impossible in real time, where a new sample "
             "must be classified before the rest of the session exists. This section measures the "
             "accuracy actually attainable LIVE.")
    prov.sub(d, "6.2", "cold / population", "no target adaptation at all: standardize the target with "
             "the scaler fitted on the SOURCE and classify - the accuracy on the very first sample from "
             "a new subject, with zero setup.")
    prov.sub(d, "6.3", "online / causal", "walk the target recording in TEMPORAL order and normalize "
             "each incoming unit by a RUNNING mean and SD computed over ONLY the PRECEDING units of "
             "that recording (an expanding window; the first two units fall back to the population "
             "scaler until an estimate exists); never uses labels and never uses future samples. This "
             "is the true real-time deployment.")
    prov.sub(d, "6.4", "transductive / offline (reference)", "normalize the target by ALL its own "
             "samples (future included) - the offline-optimistic number reported elsewhere - shown here "
             "only as the ceiling the causal method is approaching.")
    prov.sub(d, "6.5", "Leak status", "all three use FEATURE values only, never the Easy/High labels "
             "(a label-permutation control returns chance); the cold and online scenarios additionally "
             "never touch future samples, so they are valid for real-time use, whereas the transductive "
             "one is offline-only.")

    prov.stephead(d, 7, "Decoding, splits & folds")
    prov.sub(d, "7.1", "Model & metric", "the source recordings (each z-normed by its own stats) are "
             "pooled, standardized and used to train a linear SVM (C=1); balanced accuracy, chance "
             "0.50; EEG only and EEG+physio; block level and 8 s trial level.")
    prov.sub(d, "7.2", "Cross-subject (LOSO, ses-a)", "train the other 11 subjects of a task, stream "
             "the held-out subject; 48 target recordings.")
    prov.sub(d, "7.3", "Cross-session", "train one session, stream the other session of the same "
             "subject and task, both directions; 96 target recordings.")
    prov.sub(d, "7.4", "Warm-up curve", "at the block level the online accuracy is also recorded per "
             "block position, to show how quickly the running estimate becomes useful.")

    d.add_heading("75.1  Real-time vs offline accuracy (balanced accuracy)", level=2)
    prov.table(d, ["Level", "Feature set", "Regime", "cold (population)", "online (causal)",
                   "transductive (offline)"],
               [[lvl, fl, rl, R[a][b][c]["cold"], R[a][b][c]["online"], R[a][b][c]["transductive"]]
                for a, b, c, lvl, fl, rl in ROWS])
    prov.cap(d, "Table 75.1: the causal 'online' number sits BETWEEN the zero-setup 'cold' floor and "
             "the offline 'transductive' ceiling, recovering about 60% of the adaptation gain at the "
             "block level (EEG cross-subject 0.559 -> 0.606 -> 0.639; cross-session 0.586 -> 0.654 -> "
             "0.700). At the 8 s level the online value nearly reaches the offline one (the running "
             "estimate stabilizes quickly over many trials) but the absolute accuracy is low "
             "(single-trial noise).")

    prov.img(d, "_online_causal.png")
    prov.cap(d, "Figure 75.1: block-level online accuracy by block position (cross-subject), EEG (left) "
             "and EEG+physio (right); grey dashed = cold/population, red dashed = transductive/offline. "
             "The first blocks sit near the population floor (the running estimate is still forming) and "
             "the accuracy warms up toward the offline line after a few blocks; the zigzag reflects the "
             "alternating Easy/High block order.")

    d.add_heading("75.2  Interpretation", level=2)
    d.add_paragraph(
        "This section answers the only accuracy question that matters for a real device: what can be "
        "decoded LIVE, when each incoming sample must be normalized from past data alone. The causal "
        "'online' scheme - a running per-recording z-norm over only the preceding samples, no labels, "
        "no future - recovers most of the benefit of the offline normalization. At the block level it "
        "lifts cross-subject accuracy from the 0.559 population floor to 0.606 (the offline ceiling is "
        "0.639) and cross-session from 0.586 to 0.654 (ceiling 0.700), i.e. roughly 60% of the "
        "adaptation gain is available in real time; adding physiology behaves the same way. The "
        "block-position curve shows why the online number is below the offline one: the first two "
        "blocks are decoded with the population scaler because no personal estimate exists yet, and the "
        "running mean/SD only becomes reliable after a few blocks, at which point per-block accuracy "
        "rises to around the offline line. At the 8-second level the online value almost equals the "
        "offline one (0.562 vs 0.570 cross-subject) because a stream of trials stabilizes the running "
        "estimate quickly, but the absolute accuracy stays low because single 8 s windows are noisy - "
        "which again points to the block level as the sensible decoding unit. The practical conclusion "
        "is encouraging and honest: a genuinely deployable, causal, label-free monitor reaches about "
        "0.61 cross-subject and 0.65 cross-session at the block level after a short warm-up of a few "
        "blocks - clearly above chance and close to the offline estimate - without ever using future "
        "data or any labels from the new subject, which is exactly the property that makes the number "
        "defensible as a real-time result rather than an offline one.")

    try:
        d.save(str(DOC)); print("Appended section 75.")
    except PermissionError:
        print("\n*** CANNOT SAVE: analysis_summary.docx is open in Word. Close it and re-run. ***")


if __name__ == "__main__":
    main()
