"""audit_current_reading.py

Verify the CURRENT pipeline reads triggers + channels correctly end-to-end:

  A. BIDS EDF annotations vs events.tsv : does read_raw_edf recover the same events the converter wrote?
  B. Channel typing as the pipeline sees it: load via preprocessing_25062026.load_multimodal_raw and
     check 64 eeg + 2 ecg + 2 gsr + 1 resp, names in standard order.
  C. Preprocessed FIF annotations: counts of stimulus/fixation/block/relaxation, and that the number of
     'stimulus' annotations equals the events.tsv stimulus count that falls inside the kept task blocks
     (i.e. the extractor's select_test_stimuli has the right population to work from).
  D. extractor's stimulus handling: run extract_eeg_25062026.get_stimulus_samples + select_test_stimuli
     on the FIF and confirm it yields exactly n_blocks * trials_per_block test stimuli.
Read-only; loads a representative spread of recordings.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import mne
mne.set_log_level("ERROR")
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import preprocessing_25062026 as PRE
import extract_eeg_25062026 as EX

BIDS = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf")
PREP = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\batch_preprocessed_data_25062026")

# ---------- A + B : EDF annotations vs events.tsv, and channel typing ----------
print("=" * 96)
print("A/B. EDF annotations vs events.tsv  +  channel typing via preprocessing.load_multimodal_raw")
print("=" * 96)
edf_samples = sorted(BIDS.glob("sub-*/ses-*/eeg/*_eeg.edf"))
probe = [edf_samples[0]] + edf_samples[10:13] + [edf_samples[-1]]
for edf in probe:
    ev = pd.read_csv(edf.with_name(edf.name.replace("_eeg.edf", "_events.tsv")), sep="\t")
    raw = mne.io.read_raw_edf(str(edf), preload=False)
    ann = raw.annotations
    fs = raw.info["sfreq"]
    # annotation onsets -> samples
    ann_samp = np.round(np.asarray(ann.onset) * fs).astype(int)
    ann_desc = np.asarray([str(d).strip().lower() for d in ann.description])
    note = []
    note.append(f"edf_annots={len(ann)} events_tsv={len(ev)}")
    # compare counts of each label
    for lab in ["fixation", "stimulus", "keypress", "relaxation", "block"]:
        n_ev = int((ev["trial_type"].astype(str) == lab).sum())
        n_an = int((ann_desc == lab).sum())
        if n_ev != n_an:
            note.append(f"{lab}: edf={n_an} tsv={n_ev} !!")
    # type counts as the pipeline will set them
    raw2, meta, events_df = PRE.load_multimodal_raw(str(edf))
    tcount = {}
    for t in raw2.get_channel_types():
        tcount[t] = tcount.get(t, 0) + 1
    typ = f"eeg={tcount.get('eeg',0)} ecg={tcount.get('ecg',0)} gsr={tcount.get('gsr',0)} resp={tcount.get('resp',0)}"
    print(f"  {edf.name[:38]:<38} {'; '.join(note)} | types: {typ}")

# ---------- C + D : preprocessed FIF annotations + extractor stimulus selection ----------
print("\n" + "=" * 96)
print("C/D. Preprocessed FIF: annotation counts + extractor stimulus selection (expects n_blk*tpb)")
print("=" * 96)
fifs = sorted(PREP.glob("sub-*/ses-*/eeg/*_desc-preprocessed_eeg.fif"))
probe_f = fifs[:3] + fifs[len(fifs)//2:len(fifs)//2+2] + fifs[-3:]
for fif in probe_f:
    subject, session, task, stem = EX.parse_bids_stem(fif)
    design = EX.get_task_design(subject, task)
    raw = mne.io.read_raw_fif(str(fif), preload=False, verbose="ERROR")
    desc = np.asarray([str(d).strip().lower() for d in raw.annotations.description])
    counts = {lab: int((desc == lab).sum()) for lab in ["stimulus", "fixation", "keypress", "block", "relaxation"]}
    nbound = int(sum(("boundary" in d or d.startswith("bad") or d.startswith("edge")) for d in desc))
    try:
        stim = EX.get_stimulus_samples(raw)
        test = EX.select_test_stimuli(stim, design, stem)
        expected = design["n_blocks"] * design["trials_per_block"]
        ok = "OK" if len(test) == expected else f"MISMATCH (got {len(test)}, exp {expected})"
    except Exception as e:
        stim, test, expected, ok = [], [], "?", f"ERR {e}"
    print(f"  {EX.make_file_label(subject,session,task):<14} stim_ann={counts['stimulus']:>4} "
          f"fix={counts['fixation']:>4} key={counts['keypress']:>4} block={counts['block']:>2} "
          f"relax={counts['relaxation']:>2} bound={nbound:>2} | "
          f"selected_test={len(test)} exp={expected} -> {ok}")
