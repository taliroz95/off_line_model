# CogLoad analysis — context handoff for the next chat

## Goal
Decode **cognitive load (Easy vs High)** from multimodal data (EEG + ECG + GSR + Respiration),
and test whether it **generalizes across subjects and across tasks**. CogLoad dataset,
VARICA-preprocessed. Tasks: color, nback, rotation, switch. Easy/High is assigned **per block**
(block order e.g. `[E,H,H,E,E,H,H,E]`). The full writeup lives in **`analysis_summary.docx`**
(25 numbered sections + a navigation first page) — that doc is the single source of truth.

## The one finding that frames everything: BLOCK-LEVEL DATA LEAKAGE
Because labels are per-block, **random-trial cross-validation leaks** (train/test share blocks) and
inflates within-recording accuracy to ~0.90. **Leak-free (whole blocks held out via
StratifiedGroupKFold) it is ~0.53.** ALWAYS hold out whole blocks. Cross-subject/task splits are
leak-free by construction. The `block` column is in the feature CSVs and is in `META_COLS` so it is
NEVER used as a feature.

## Honest results so far (leak-free)
- Within-subject: ~0.53 (n-back ~0.66, the only task with real single-trial signal).
- Cross-subject / cross-task with POOLED normalization: ~0.50 / ~0.52 (chance).
- **BREAKTHROUGH:** with **per-subject normalization** (z-score each recording by its own stats,
  unsupervised) cross-subject reaches **~0.57 trial / ~0.65 block** (doc §14).
- **Resting-baseline correction** (express each trial relative to that session's 30 s rest) is the
  principled version of per-subject normalization (doc §16) — built but the full-batch decode is the
  pending step.
- On the NEW baseline-corrected + Kubios-ECG data (12 subjects), **baseline + per-subject z-norm**:
  cross-subject/task block-level ~0.64–0.65 (all blocks); up to ~0.72 restricting to first matched
  blocks — BUT that extra gain is a **time/position confound** (doc §22, §23).
- Group-level markers are robust but textbook (NOT novel): **posterior alpha ↓** and **GSR SCL ↑**
  with load (doc §13, §15, §17).
- ECG/RESP don't help: 8 s windows too short (doc §15). HR is robust; HRV is not.
- **Behavioural learning** is real but modest/task-dependent; design label is a valid-but-noisy proxy
  (doc §10). The hard-block drift is **mostly time, not learning-driven load** (neural–behavioural
  coupling, doc §23). Cross-session: the within-session drift **resets and re-runs (dampened) each
  session**, not a continuation (doc §24).

## DATA / FOLDER MAP (Desktop\thesis\Anaysis\Data_CogLoad)
- `Subjects\bids_edf\sub-*\ses-*\eeg\*_eeg.edf` — raw input (subjects 001–013, no 006; ses-a + ses-b).
- `Subjects\results only\a\subj_*a_*.xlsx` — first-session BEHAVIOUR (note: colors file uses task
  name **"colors"**; feature metadata uses **"color"**. Colors EASY level differs by subject: `n_2`
  for 001–003, `n_1` for 004+; HARD stayed `n_4`. COND_MAP handles this.)
- `batch_preprocessed_data_varica` — ORIGINAL preprocessed (8 subjects 001–009, both sessions).
- `batch_preprocessed_data_rest_ecgclean_20062026_1` — **NEWEST preprocessing** (rest baseline +
  Kubios ECG). **96 FIFs = 12 subjects (001–013) × 2 sessions × 4 tasks**, each with
  `_desc-preprocessed_eeg.fif`, `_desc-baseline_eeg.fif`, `_desc-rpeaks.json`,
  `_desc-baseline-rpeaks.json`. NOTE the **`_1`** suffix — the never-overwrite logic created it
  because an empty base folder already existed (safe to delete the empty base).
- `cross_generalisation_varica\features_eeg` + `features_physio` — ORIGINAL features (64 = 8 subj ×
  both sessions). Have block via reconstruction (no block column in these older CSVs).
- `cross_generalisation_varica\features_eeg_rest` — baseline-corrected EEG, **ses-a only, 12 subj
  (48 csv)** extracted so far. `features_physio_rest_ecgclean` — baseline-corrected + Kubios ECG
  physio, **ses-a only, 12 subj**. **ses-b NOT yet extracted for the rest pipeline.**

## SCRIPTS (all in PycharmProjects\off_line_model)
Pipeline (config-driven, no input() prompts; RUN_MODE/FILES at top):
- `preprocessing_autobatch_28052026_final.py` — ORIGINAL preprocessing (DO NOT TOUCH).
- `preprocessing_autobatch_19062026.py` — copy: batch / files / batch_from modes + never-overwrite.
- `preprocessing_rest_20062026.py` — copy: also saves 30 s resting-baseline FIF.
- `preprocessing_rest_ecgclean_20062026.py` — copy of the above + **whole-recording R-peak detection
  (MNE qrs_detector) + Kubios RR correction (neurokit2)** saved as JSON sidecars. **This produced the
  newest data.** Output folder constant currently `batch_preprocessed_data_rest_ecgclean_20062026`.
- `extract_eeg_features.py` / `extract_physio_features.py` — original split extractors (300 Hz EEG
  downsample; ECG LF/HF removed; physio has MNE qrs_detector).
- `extract_eeg_features_rest.py` — baseline-corrects EEG (dB for powers). PREPROCESSED_ROOT points at
  `batch_preprocessed_data_rest_20062026` — **override to the `_ecgclean_..._1` folder for the new data.**
- `extract_physio_features_rest_ecgclean.py` — baseline-corrects physio; ECG from Kubios rpeak
  sidecars. PREPROCESSED_ROOT points at the (non-`_1`) ecgclean folder — **override to `..._1`.**
Analysis:
- `within_subject_blockcv.py` — core: load, feature_frame, `_prepare`, leak-free block-CV. Has
  FEATURE_SET ('both'|'eeg'|'physio') and EEG_DIR/PHYSIO_DIR that other scripts override.
- `generalization_across_{sessions,tasks_loto,subjects_loso}.py`, `train_test_model.py`,
  `within_subject_blockcv.py`, `decode_*`, `diagnose_load_signal.py`, `behavioral_learning_analysis.py`,
  `time_on_task_eeg.py`, `load_effect_eeg.py`, `physio_analysis.py`, `block_level_generalization.py`,
  `per_subject_norm_test.py`, `leakage_style_generalization.py`, `generalization_rest_decoding.py`,
  `neural_behavioral_coupling.py`, `cross_session_drift.py`, `generate_summary_doc.py`.
- `analysis_summary.docx` is hand-appended by python-docx; `generate_summary_doc.py` builds §1–§14
  but later sections (15–24) were appended directly — do NOT just re-run the generator or you'll lose
  them; append new sections with python-docx like the recent edits.

## NEW DEPENDENCIES installed this session
`openpyxl`, `python-docx`, `neurokit2` (for Kubios RR correction).

## OPEN THREADS / NEXT STEPS
1. **Extract ses-b rest features** from `..._ecgclean_..._1` (EEG via extract_eeg_features_rest with
   PREPROCESSED_ROOT overridden; physio via extract_physio_features_rest_ecgclean overridden). Then:
   - run `generalization_rest_decoding.py` on the full 12-subject, both-session baseline-corrected set;
   - redo the cross-session drift §24 with REST-REFERENCED features for a clean absolute
     block-1-of-ses-b vs ses-a comparison (the z-scored version can only compare shape).
2. The clean, defensible cross-subject/task number to report is **baseline + per-subject z-norm, ALL
   blocks (~0.64–0.65 block-level)**. The first-matched-block boost to ~0.72 is **confounded by time**
   (§23) — do not over-claim it.
3. If chasing a graded load label, it must be **behaviour-driven**, never block-position (circular).
4. Optional: recompute EDA SCR features correctly (neurokit2 eda_phasic/eda_peaks) — current SCR
   amplitude/count/latency/area deviate from literature (doc §17). SCL (the working one) is correct.

## RULES THE USER HAS SET (respect these)
- NEVER modify originals; make copies. NEVER overwrite existing files/folders on disk (the
  preprocessing copies enforce this via `_unique_path`).
- Config-driven scripts (no interactive input()).
- Add findings to `analysis_summary.docx` (append; keep the nav page in sync).

---

## UPDATE (2026-06-22) — things done SINCE the handoff above was written

### Doc is now 27 sections (not 25), 2 figures, 20 tables
- **§25 "Glossary"** — defines trial-level vs **block-level**, within-subject block-CV,
  cross-subject (LOSO) / cross-task (LOTO), the exact term **"block-level cross-subject"**, block
  leakage/leak-free, balanced accuracy.
- **§26 "Cross-session drift, rest-referenced"** — sharpens §24 (see below); has an embedded plot.
- Reminder still holds: append new sections to `analysis_summary.docx` with python-docx; do NOT
  re-run `generate_summary_doc.py` (it only builds §1–14 and would drop §15–26).

### ses-b rest features ARE NOW EXTRACTED (the #1 open thread is DONE)
- `features_eeg_rest` = **96 csv (both sessions, 12 subjects)**; `features_physio_rest_ecgclean` =
  **96 csv (both sessions, 12 subjects)**. Baseline-corrected EEG (dB) + baseline-corrected, Kubios-ECG
  physio, for ses-a AND ses-b. Extracted from `..._ecgclean_..._1` (process_and_save takes the FIF
  path directly; baseline FIF + rpeak JSON are found alongside; no PREPROCESSED_ROOT override needed
  when calling process_and_save directly).

### §26 result — cross-session drift, REST-REFERENCED (verdict: RESET, not continuation)
- Script: **`cross_session_drift_restref.py`**; plot saved to `_cross_session_restref.png`.
- Each block expressed vs THAT session's own rest (removes per-session electrode offset), so absolute
  levels are comparable across sessions. Group values are MEDIANS (robust).
- All three EEG features (posterior alpha, frontal theta, theta/alpha) show **ses-b block-1 nearer
  ses-a block-1 than ses-a's last block → RESET**. Posterior alpha (strongest drifter) returns to its
  session-start below-rest level and re-drifts upward, like ses-a. Per-subject lean reset (6–7/12 EEG;
  9/12 GSR). Confirms §24 (reproducible, dampened drift shape). Conclusion: the drift is a
  within-session, repeats-each-day process (time-on-task / habituation), not an across-day accumulation.

### DATA-QUALITY finding (act on this)
- **sub-004 ses-b GSR channel is CORRUPTED** (baseline-corrected SCL of thousands of µS — impossible;
  likely disconnection/artifact). An auto QC check in `cross_session_drift_restref.py` flags it; the
  robust median excludes it. **Exclude sub-004 ses-b GSR in any GSR analysis. Its EEG is unaffected.**

### KNOWN ISSUE — baseline window-length mismatch (NOT yet fixed; user paused here)
- The resting baseline is computed over the WHOLE ~30 s rest as ONE window, but trials are 8 s.
  Tested empirically (30 s ÷ mean-of-8 s on a real baseline):
  - **INTENSIVE features are FINE (ratio ≈ 1.0):** all EEG band powers + workload features, ratios,
    `gsr_mean_SCL` (1.02), `ecg_mean_HR` (0.98), rates, mean amplitudes. These drove EVERY headline
    result, so the conclusions (alpha/GSR effects, decoding numbers, cross-session drift) are UNAFFECTED.
  - **EXTENSIVE / variance features are BIASED:** `gsr_SCR_count` (×2.67), `gsr_SCR_area` (×2.74),
    `gsr_std_SCL` (×2.19), and likewise `gsr_slope_SCL`, `ecg_std_RR`, `ecg_std_HR`. Their
    baseline-correction compares an 8 s value to a 30 s value.
  - In decoding the bias is a roughly CONSTANT per-recording offset (baseline = one value per
    recording) that normalization largely absorbs → minimal impact even on those features.
- **FIX — DECIDED 2026-06-22 (implement with these exact settings, then re-extract):** in
  `compute_baseline_eeg_features` (`extract_eeg_features_rest.py`) and `compute_baseline_physio_features`
  (`extract_physio_features_rest_ecgclean.py` and `extract_physio_features_rest.py`), compute the
  baseline at the SAME 8 s window length WITH OVERLAP: **drop the first 3 s** of the rest (noisy onset /
  GSR orienting response), then tile **8 s windows at 4 s step (50% overlap)**, compute the feature
  vector per window, and **AVERAGE** across windows. **Fallback:** if after the 3 s trim fewer than one
  full 8 s window fits, use the whole remaining segment as a single window. Overlap is INTENTIONAL: the
  baseline is one averaged reference (not independent samples), so more windows = more stable, which
  matters because some rests are only ~20 s; overlap does not bias any feature incl. counts. Implement
  by replacing the current one-row trial_df (spanning [0, n_times]) with a multi-row trial_df of these
  windows and averaging the per-window feature rows (this also makes the ECG-from-Kubios-rpeaks path use
  per-window peaks automatically). Then re-extract `_rest` features for BOTH sessions and document as a
  new §27 methods note (headline intensive-feature results expected unchanged). A ready-to-paste prompt
  for this exact task was given to the user.

### New scripts since handoff
- `cross_session_drift_restref.py` (rest-referenced cross-session drift + plot + GSR QC).
- (already existed: `neural_behavioral_coupling.py` for §23, `cross_session_drift.py` for §24.)

### DONE 2026-06-22 — baseline window-length fix IMPLEMENTED (§27)
- Implemented the windowed-overlap baseline in `compute_baseline_eeg_features` (`extract_eeg_features_rest.py`)
  and `compute_baseline_physio_features` (`extract_physio_features_rest_ecgclean.py`,
  `extract_physio_features_rest.py`) via a new `build_baseline_windows()` helper: drop first 3 s, tile 8 s
  windows at 4 s step (50% overlap), AVERAGE per-window feature rows; fallback = whole remaining segment if
  <1 full window fits. Kubios ECG path uses per-window R-peaks automatically.
- Re-extracted BOTH sessions: **96 EEG + 96 physio CSVs, 0 warnings** into the canonical folders
  `features_eeg_rest` / `features_physio_rest_ecgclean`. The pre-fix extraction was preserved as
  `features_eeg_rest_prewindowfix` / `features_physio_rest_ecgclean_prewindowfix`.
- Verified: intensive features unchanged (gsr_mean_SCL, mean HR, band powers); extensive corrected ~2x
  (SCR_count baseline-relative mean −2.3 → −0.3, std_SCL → ~0). Headline results stand. Documented as **§27**
  (doc now 27 sections). Append helper used: `append_section27.py`.

### DONE 2026-06-22 — full generalization decode on windowed-baseline data (§28)
- Fixed COPY `generalization_rest_decoding_ecgclean.py` (PHYSIO_DIR → features_physio_rest_ecgclean;
  original untouched) + reporting driver `generalization_rest_report.py` (3 tables + 3 plots
  `_gen_within.png` / `_gen_loso.png` / `_gen_loto.png`). Documented as **§28 (28A/B/C)**, doc now 28 sections.
- Numbers (baseline-correction ALONE, pooled, no extra z-norm; 96 recs / 12 subj; balanced acc):
  - Within-subject block-CV: 0.53 overall (n-back 0.65, color 0.58, rotation 0.42, switch 0.47).
  - Cross-subject LOSO: trial 0.531/0.555, block 0.551/0.591 (lin/rbf), 48 folds.
  - Cross-task LOTO: trial 0.525/0.538, block 0.536/0.522 (lin/rbf), 48 folds.
- HONEST framing (in doc): baseline correction alone recovers PART of the per-subject-z-norm gain but does
  NOT reach the ~0.65 block from baseline + z-norm (§14); cross-task transfer is the weak point (~0.54).

### Updated OPEN THREADS / NEXT STEPS
1. ~~Baseline window-length fix~~ DONE (§27).
2. ~~Full 12-subject both-session baseline-corrected decode~~ DONE (§28, see above). Optional next: add the
   per-subject z-norm variant on the windowed-baseline data to see if it still reaches ~0.65 here.
   (legacy note) ses-b is extracted → `generalization_rest_decoding.py` (point its EEG_DIR/PHYSIO_DIR at
   `features_eeg_rest` / `features_physio_rest_ecgclean`) for the FULL 12-subject, both-session
   baseline-corrected decode (it currently only saw ses-a in the smoke test).
3. Tidy-up: the empty leftover folder `batch_preprocessed_data_rest_ecgclean_20062026` (NO `_1`) can be
   deleted; real data is in `..._1`.
4. (still open) graded load label must be behaviour-driven not block-position; optional neurokit2
   EDA SCR recompute (doc §17).

### NOT YET IN analysis_summary.docx — add these to the doc (they exist only in this handoff)
- **Baseline window-length mismatch** (the analysis from 2026-06-22, see the "KNOWN ISSUE" section
  above): the 30 s baseline vs 8 s trials issue, the intensive-vs-extensive distinction, the empirical
  30 s ÷ mean-of-8 s ratios (alpha 1.03, mean_SCL 1.02, mean_HR 0.98 = FINE; SCR_count 2.67,
  SCR_area 2.74, std_SCL 2.19 = BIASED), the "headline results unaffected" conclusion, and the
  proposed windowed-baseline fix. Add as a new methods/caveat section (would be §27) — and update it
  with the re-extracted numbers IF the fix is implemented.
- Everything else discussed in this session IS already in the doc (§1–§26): the glossary (§25), the
  rest-referenced cross-session drift + plot (§26), and the sub-004 ses-b GSR data-quality note (in
  §26). The only un-run item is the FULL 12-subject both-session baseline-corrected decode — once run,
  its numbers should be added too (it would refine the §22 generalization numbers, which currently use
  the earlier extraction).

---

# ============================================================================
# BIG UPDATE — full record of the chat 2026-06-23 → 2026-06-26 (READ THIS FIRST ON RESUME)
# ============================================================================

## 0. STANDING RULES (the user enforces these strictly, never violate)
- NEVER modify the user's existing/original scripts. ALWAYS make COPIES with new names.
- NEVER overwrite data/folders on disk; back up before re-extracting (e.g. `*_prewindowfix`).
- Config-driven scripts only (no interactive `input()`), so they never hang.
- Append findings to `analysis_summary.docx` with python-docx. Do NOT re-run `generate_summary_doc.py`
  (it only builds §1-14 and would drop everything after).
- If `analysis_summary.docx` is open in Word the save throws PermissionError; recent append scripts
  catch it and print "CANNOT SAVE: ... Close it and re-run." -> tell the user to close Word and rerun.
- IMPORTANT LESSON I LEARNED THE HARD WAY (twice): do NOT pre-write interpretation paragraphs before
  seeing the actual numbers. In §39 my script claimed posterior-alpha was the top selected feature but
  it was gsr_SCR_count; in §40 I over-claimed posterior alpha. I had to correct both in the doc.
  ALWAYS compute first, read the numbers, THEN write/condition the interpretation.

## 1. DOC STATE
`analysis_summary.docx` now has sections through §41 (plus §32E, §36.3 subsections), ~59 tables,
~33 figures. New-section CONVENTION (from §37 onward, decided with the user):
- Every NEW section STARTS with a bold line "Which steps lead me to the results that are shown in
  this section:" then NUMBERED steps (Step 1..7) each broken into numbered sub-steps (2.1, 2.2 ...)
  with a bold short label. It traces: raw files -> preprocessing (with SPECIFIC decisions: filter
  types/freqs, channel-selection rationale) -> windowing/segmentation -> feature extraction (by TYPE,
  one sentence each) -> baseline correction -> this section's processing -> decoding/splits/folds.
- The exact template lives in `section_opening_paragraph_guide.docx` (a standalone guide doc I
  created: rules + the verbatim §37 paragraph as the worked example). Existing §1-36 were NOT
  retrofitted (user chose "new sections only"); features explained "by type" not all 204.

## 2. EVERYTHING DONE THIS CHAT, SECTION BY SECTION (all already in the doc unless noted)
- §27 baseline window-length fix (confirmed): baseline now computed at the SAME 8 s window as trials:
  drop first 3 s, tile 8 s windows at 4 s step (50% overlap), average. Implemented as
  build_baseline_windows() in extract_eeg_features_rest.py, extract_physio_features_rest_ecgclean.py,
  extract_physio_features_rest.py. Re-extracted BOTH sessions into canonical folders features_eeg_rest /
  features_physio_rest_ecgclean; pre-fix saved as *_prewindowfix. Intensive features unchanged;
  extensive (SCR_count/area, std, slope) corrected ~2x.
- §28 fixed decoder copy generalization_rest_decoding_ecgclean.py (PHYSIO_DIR ->
  features_physio_rest_ecgclean) + generalization_rest_report.py. Baseline-correction ALONE (pooled)
  gives cross-subject block ~0.55, NOT the ~0.65 of baseline+per-subject-z-norm (§14). Corrected an overclaim.
- §29-§30 simulated unit test (64 Hz, subjects 011-014, ses-a): dataset in
  Desktop\thesis\Anaysis\simulated_feature_unit_test_dataset\... . BLIND extraction via
  run_extraction_on_simulated.py (used WHOLE 8 s baseline, BASELINE_TRIM_SEC=0). §29 sanity (easy=0,
  hard exaggerated; gsr_SCR_count flat because the sim changed amplitude not count). §30 ran the
  supplied validate_simulated_feature_outputs.py: 204/204 features match ground truth to machine
  precision (max err 2.2e-11). The extraction CODE is correct. Scripts: report_simulated_features.py,
  append_section30.py.
- Physiological-validity prompt: explained the friend's sim test was CIRCULAR (tested code vs the
  user's own formulas, not whether the methods are physiologically correct). Wrote a full
  independent-audit prompt (+ method-variants/proxy disclosure) for a fresh ChatGPT chat.
- §31 independent 1200 Hz biosignal sim: ChatGPT produced create_biosignal_simulation_package.py; I
  made create_biosignal_simulation_package_local.py (patched Windows paths + real BIDS channels.tsv)
  and ran it -> 9 GB package in Desktop\thesis\Anaysis\simulated_biosignal_methods_package\... (16 FIFs,
  reference_expected_features_{user_proxy_convention,canonical}.csv, audit report). Extracted via
  run_extraction_on_biosignal_sim.py; PHYSIO FAILED first because the sim named channels 'ecg'/'gsr'/
  'resp' (== MNE type strings -> ambiguous picks); fixed by a channel-RENAME monkeypatch. Comparison
  report_biosignal_sim_comparison.py: EEG 182/191 match; the 9 deviations are theta_power at posterior
  channels (~0.82 dB) = spectral LEAKAGE of strong posterior alpha into the 4-8 Hz band, NOT a bug.
  Physio ECG/tonic-GSR match; SCR proxies deviate (canonical), confirming §31's proxy caveats.
- §32 + §32E full generalization on real data: NEW decoder generalization_23062026.py = copy of
  generalization_rest_decoding_ecgclean.py + a 4th regime cross-session (load_index_bysession,
  cross_session: train one session, test the OTHER session of the SAME subject&task, both directions,
  96 folds). Driver generalization_23062026_report.py. Block-level linear: within 0.530, LOSO 0.551,
  LOTO 0.536, cross-session 0.562. §32E = in-depth methods (folds arithmetic + the 3 normalization
  LAYERS table: layer1 baseline-correction, layer2 train-fit StandardScaler before SVM, layer3
  per-subject z-norm = NOT used).
- §33 by feature set: generalization_byfeatureset_23062026.py (+report). EEG-only matches/exceeds BOTH
  in every regime; physio-only ~chance. EEG is the workhorse.
- §34 generalization matrices: generalization_matrices_report.py. Two layouts (per-fold grids +
  pairwise train->test squares: cross-task 4x4, cross-subject 12x12, cross-session 2x2), for eeg/physio/
  both, single-hue Blues. (Pairwise off-diagonal != LOSO/LOTO because pairwise trains on ONE unit.)
- §35 colleague (Sveta) pipeline: MATLAB in Desktop\thesis\Anaysis\Svetas_code\...\colors_009acode_nodata.
  Her EEG >> physio is mainly a FEATURE-COUNT asymmetry: EEG 49 feat x 62 ch = 3038 vs physio ~38; plus
  genuine cortical signal + short physio windows. Her CV is leak-free (block-pair hold-out, nested
  LASSO). append_section35.py.
- §36 PI meeting answers (5 Hebrew questions): meeting_answers_report.py. Q1 EEG vs EEG+physio matrices.
  Q2 per-feature Easy-vs-High across ses-a subjects (paired) -> posterior alpha dz=-1.35, p=0.001 is the
  strongest; 124/191 EEG sig vs 2/13 physio. Q3 3-feature simulated sanity + sim generalization matrix
  (near-perfect by design). Q4 averages per regime. Q5 feature importance -> completed as §36.3
  (meeting_q5_per_regime.py): per-regime linear-SVM weights; within-subject and cross-session columns
  are IDENTICAL (both train on a single recording, so same weights); posterior/parietal alpha+theta
  dominate, no physio. LATER the user said the Q4 answer should be a VERBATIM copy of §31 -> I removed
  the §32/§33 Q4 answer and inserted a deep-copy of all of §31 under the Q4 line (so §31 headings now
  appear twice in the doc - intentional).
- §37 within-session detrending: demo detrend_demo.py (posterior alpha per block, before/after linear
  detrend; within-condition scatter halves, Easy-High unchanged). Tests detrend_generalization_test.py
  + detrend_within_leakfree.py. Per-recording linear detrend vs block position (label-free). LEAK-FREE
  results: within 0.530->0.616 (+0.086; the 0.756 I first got was LEAKAGE from fitting the trend on the
  held-out blocks), LOSO +0.027, LOTO -0.009, cross-session +0.010. Detrend helps within/cross-subject,
  not cross-task. First section with the provenance paragraph. append_section37.py.
- §38 feature selection: feature_selection_test.py. none / workload-5 / mRMR-20 / LASSO, nested
  leak-free, same linear SVM. No method dominates; workload-5 best within (0.561), LASSO best LOSO
  (0.589), none best LOTO. Selection ~neutral for accuracy -> argues for a SIMPLER model, not a boost.
- §39 selection follow-up: feature_selection_followup.py. mRMR K-sweep (K barely matters). STABILITY is
  low (mean Jaccard 0.26 mRMR / 0.19 LASSO); the MOST-selected feature is gsr_SCR_count (physio!) - a
  known mRMR non-redundancy quirk (physio is orthogonal to the redundant EEG block), NOT importance.
  Lesson: selection frequency != importance. (I corrected the auto-written interpretation here.)
- §40 single feature as predictor: feature_individual_test.py. Each of the 5 workload features alone,
  fed to the same SVM. A SINGLE feature rivals/beats the full SVM (low beta within 0.544 > 0.530;
  posterior alpha LOSO 0.570 > 0.551). No single feature wins everywhere. The load signal is
  low-dimensional; the ceiling is signal strength, not model complexity. (Corrected auto-text again.)
- §41 first-4-blocks: feature_first4_test.py. First 4 blocks = E,H,H,E -> Easy{1,4} & Hard{2,3} both
  mean position 2.5, so LINEAR drift cancels (unlike first-2 where Easy=pos1, Hard=pos2, perfectly
  confounded with time). vs all-8: cross-subject +0.001, cross-task +0.005 (reassuring, unchanged),
  cross-session +0.023 (largest -> caution: the reset early-session drift signature is reproducible
  across sessions, §24/§26). Within 0.530->0.616 but via a thin 2-fold (not comparable).

## 3. CONCEPTUAL DISCUSSIONS (no code, but in chat — useful for the thesis writeup)
- WHY first-2-blocks is invalid: Easy=block1, Hard=block2 -> condition perfectly collinear with
  time/drift; any accuracy could be drift not load. First-4 (E,H,H,E) fixes the LINEAR part.
- HMM for drift: a plain HMM models DISCRETE state switching, awkward for a slow CONTINUOUS drift;
  better tools = per-session detrend / Kalman. The interesting angle = Vidaurre/HMM-MAR (or GLHMM)
  brain-state HMM where occupancy shifts capture drift; data-hungry on the label side; watch leakage.
- Baseline alone can't capture drift (single snapshot = offset/level, not a slope/trajectory). Need
  multi-timepoint rest anchors (inter-block 'relaxation' triggers exist!) or within-session detrend.
- SVM explained: linear/RBF, C=1 = moderate regularization (margin), gamma='scale', train-fit
  StandardScaler. Already fairly robust to junk features -> selection gives only small gains. Sveta
  says C-tuning always returns C=1, so C-tuning was skipped.

## 4. THE IN-PROGRESS BIG TASK (STOPPED HERE — RESUME THIS) — neurokit2 physio rebuild + EOG
User asked for 4 COPIES (names exactly): preprocessing_25062026, extract_eeg_25062026,
extract_physio_25062026, generalization_25062026. Source copies were:
  preprocessing_25062026  <- preprocessing_rest_ecgclean_20062026.py
  extract_eeg_25062026    <- extract_eeg_features_rest.py
  extract_physio_25062026 <- extract_physio_features_rest_ecgclean.py
  generalization_25062026 <- generalization_23062026.py
GOAL: EEG preprocessing+features = MNE only (when possible); ALL physiological signals (ECG/GSR/RESP)
preprocessing+features = neurokit2 ONLY. PLUS: still REMOVE eye/blink ICA components from EEG, but ALSO
KEEP them as physiological EOG signals and extract ocular features.
USER'S 4 DECISIONS (already made): physio features = BOTH (same-13 names via nk + extra canonical nk
features); EOG features = INCLUDE NOW; run scope = WRITE + FULL RE-RUN + NEW NUMBERS; channel pick =
REPLACE with a neurokit2 quality metric.

### DONE in this task (and COMPILES):
preprocessing_25062026.py fully modified, py_compile OK:
  - Output folder constant -> batch_preprocessed_data_25062026.
  - filter_continuous_raw() now filters EEG ONLY (MNE 0.5-40 Hz); ECG/GSR/Resp left UNFILTERED so
    neurokit2 does all physio cleaning at extraction.
  - Added _qc_window, _nk_ecg_quality (nk.ecg_clean + nk.ecg_quality mean), _nk_gsr_quality (nk.eda_clean
    + nk.eda_phasic + nk.eda_peaks SCR count, since nk has no eda_quality). Both select_best_ecg_channel /
    select_best_gsr_channel now score with these (no MNE filter).
  - detect_and_correct_rpeaks() now uses nk.ecg_clean + nk.ecg_peaks(correct_artifacts=True) (Kubios).
  - EOG-KEEPING (the delicate part): in run_ica_pipeline, right before ica.apply(raw, exclude=...), pick
    top VEOG & HEOG ICs from eog_scores_summary_per_proxy (keys 'VEOG..'/'HEOG..', top_abs_scores),
    capture their IC SOURCE time courses via ica.get_sources(raw) BEFORE apply, then AFTER apply
    re-attach as channels EOG_vertical/EOG_horizontal (type 'eog'). Stash veog_ic/heog_ic/
    eog_kept_channels in ica_fit_info. In preprocess_file, before ica.apply(raw_baseline), do the SAME
    for the baseline (so baseline EOG exists for baseline-correction). EEG is STILL cleaned of these
    components (they remain in ica.exclude).
extract_physio_25062026.py fully WRITTEN (NOT yet smoke-tested): 100% neurokit2. Processes each signal
  ONCE over the whole recording (nk_process_recording: nk.ecg_clean+ecg_peaks; eda_clean+eda_phasic+
  eda_peaks; rsp_process; eog_clean+eog_findpeaks on EOG_vertical, eog_clean on EOG_horizontal), then
  features_for_window(out, s, e) slices per 8 s window. FEATURE_COLUMNS = the 13 original names (computed
  the nk way) + canonical extras (ecg_HRV_RMSSD/SDNN/pNN50, resp_rate_std, gsr_SCR_amplitude_canonical,
  gsr_SCR_area_AUC) + ocular (eog_blink_count/rate/mean_amplitude, eog_heog_std/range). PREPROCESSED_ROOT
  = batch_preprocessed_data_25062026; PHYSIO_DIR = features_physio_25062026. Baseline windowing/correction
  scaffolding kept (subtraction). NOTE: still needs py_compile check.

### NOT DONE (TODO next session, in order):
1. extract_eeg_25062026.py: change band-power computation from scipy.welch to MNE
   (mne.time_frequency.psd_array_welch) "where possible"; point EEG_DIR -> features_eeg_25062026 and
   PREPROCESSED_ROOT -> batch_preprocessed_data_25062026. (EEG preprocessing already MNE.) Currently it
   is still just an unmodified copy of extract_eeg_features_rest.py.
2. generalization_25062026.py: set W.EEG_DIR -> features_eeg_25062026, W.PHYSIO_DIR ->
   features_physio_25062026. (Otherwise identical to generalization_23062026.py incl. cross-session.)
   Currently still an unmodified copy of generalization_23062026.py (points at the old folders).
3. SMOKE TEST first on ONE recording: run preprocessing_25062026 on a single raw EDF (set RUN_BATCH/FILES
   or call preprocess_file directly) -> confirm EOG_vertical/EOG_horizontal channels appear in the saved
   FIF + baseline FIF; then extract_physio_25062026 on that one FIF -> sanity-check the new physio + EOG
   features (finite, sensible). ONLY THEN launch the full ~96-recording re-run (ICA is slow,
   ~minutes/recording; run in background, monitor). preprocessing run-mode constants live in the
   AUTO_BATCH_* block and process_all_participants / process_file_list functions.
4. Full pipeline: preprocessing_25062026 (all raw) -> extract_eeg_25062026 + extract_physio_25062026 ->
   generalization_25062026 (4 regimes). Compare new numbers (does nk physio + EOG beat the old physio?
   does EOG add anything? EEG should be ~unchanged).
5. Report as §42 with the numbered provenance paragraph, documenting EVERY change (nk channel selection,
   nk cleaning, nk rpeaks, EOG-keeping, dual feature set, EOG features) + the new numbers.

### RAW DATA + DEPS (verified this chat):
- Raw EDFs: Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf\sub-*\ses-*\eeg\*_eeg.edf (12 subjects
  001-013 no 006; ses-a + ses-b; 69 channels: 64 EEG incl A1/A2 + ECG1/ECG2 + GSR1/GSR2 + Respiration;
  1200 Hz). channels.tsv: 64 EEG (-> 62 after dropping A1/A2), 2 ECG, 2 GSR, 1 RESP.
- neurokit2 0.2.13 (has ecg/eda/rsp/eog _clean/_process/_peaks/_findpeaks, hrv, eda_phasic, ecg_quality);
  mne 1.12.1; pyprep; FastICA. All confirmed installed.

## 5. KEY FILES / FOLDERS QUICK MAP
- Real baseline-corrected features (current best, §27 windowed): <Data_CogLoad>\cross_generalisation_varica\
  features_eeg_rest + features_physio_rest_ecgclean (96 csv each = 12 subj x 2 ses x 4 tasks).
- Current preprocessed data: <Data_CogLoad>\batch_preprocessed_data_rest_ecgclean_20062026_1.
- NEW preprocessed data (to be created by preprocessing_25062026): <Data_CogLoad>\batch_preprocessed_data_25062026.
- Decoders (most-updated): generalization_23062026.py (4 regimes) + its report; engine =
  within_subject_blockcv.py (load_recording_by_label, feature_frame, _prepare, within_subject_block_cv;
  imported as W by all decoders, which override W.EEG_DIR/W.PHYSIO_DIR).
- New scripts created THIS chat (all standalone, originals untouched): generalization_rest_decoding_ecgclean.py,
  generalization_rest_report.py, append_section30.py, append_genscripts_reminder.py, append_section27.py,
  run_extraction_on_simulated.py, report_simulated_features.py, create_biosignal_simulation_package_local.py,
  run_extraction_on_biosignal_sim.py, report_biosignal_sim_comparison.py, generalization_23062026.py,
  generalization_23062026_report.py, append_section32_methods.py, generalization_byfeatureset_23062026.py (+report),
  generalization_matrices_report.py, append_section35.py, meeting_answers_report.py, meeting_q5_per_regime.py,
  detrend_demo.py, detrend_generalization_test.py, detrend_within_leakfree.py, append_section37.py,
  section_opening_paragraph_guide.docx, feature_selection_test.py, feature_selection_followup.py,
  feature_individual_test.py, feature_first4_test.py, preprocessing_25062026.py, extract_eeg_25062026.py,
  extract_physio_25062026.py, generalization_25062026.py.

## 6. HEADLINE SCIENTIFIC STORY (for the thesis)
- Leak-free decoding is modest: within ~0.53, cross-subject ~0.55, cross-task ~0.54, cross-session ~0.56
  (block-level balanced acc; baseline-correction only). Per-subject z-norm reaches ~0.65 (§14) but
  baseline-correction alone recovers only part of that.
- EEG carries essentially all the signal; physio is ~chance at 8 s windows. The load signal is
  low-dimensional: ONE interpretable feature (posterior-alpha suppression; dz=-1.35) rivals the full
  204-feature model. Feature selection ~neutral for accuracy.
- Drift is within-session, resets each session (time-on-task, not learning). Within-session linear
  detrend helps within/cross-subject a little, not cross-task. The matched-first-block boost is a
  TIME confound. The ceiling is signal strength, not model/feature count.

## 7. USER COMPLAINT (2026-06-26) — PREPROCESSING MUST BE SLIMMED (HIGH PRIORITY)
The user is (rightly) angry that preprocessing_25062026.py is BIGGER not smaller:
  - preprocessing_rest_ecgclean_20062026.py = 3284 lines; preprocessing_25062026.py = 3365 (+81),
    because I EDITED A COPY (added nk helpers + EOG code) instead of rewriting. Opposite of the goal.
  - GOOD: extract_physio_25062026.py = 416 vs old 589 (neurokit2 DID shorten physio extraction).
  - Where the 3284 preprocessing lines go: ~301 print() + ~283 comment/docstring; ~64 plotting + ~20
    manual-prompt = DEAD in auto-batch (AUTO_BATCH_SKIP_ALL_PLOTS=True); rest = BIDS load, block-
    extraction (keep_intervals/fixation), channel QC + manual confirm, the elaborate VEOG/HEOG virtual-
    proxy ICA detection, before/after comparison plots, batch orchestration + JSON summaries. The actual
    CORE pipeline is only ~300-400 lines. neurokit2 only shrinks PHYSIO (the small part); the bulk is the
    MNE/ICA/QC/plotting/batch side.
  - Dead code now unused after the nk swap: _score_ecg_channel (line ~598), _score_gsr_channel (~653).
TODO (do this, the user wants SHORT + READABLE): write a NEW SLIM preprocessing copy (~500-800 lines)
  that keeps the real auto-batch pipeline + ALL the 25062026 changes (nk channel selection, EEG-only
  MNE filtering, nk rpeaks, EOG-keeping) but STRIPS: all plotting/QC (plt/savefig/property_plots/
  before-after comparison), manual-confirmation paths (manual_confirm_channel_choice, prompt_manual_*,
  _ask_*), dead scorer functions, and the verbose prints/docstrings. Keep it config-driven, no input().
  Confirm the slim version produces the SAME preprocessed FIFs (incl. EOG channels) as the big one on a
  smoke-test recording before the full run. (Original preprocessing_rest_ecgclean_20062026.py stays
  untouched as always.)

### ALSO SLIM THE PHYSIO EXTRACTOR (user added 2026-06-26)
- extract_physio_25062026.py (currently 416 lines) must ALSO be rewritten to be as SHORT and READABLE
  as possible, WITHOUT hurting any logic, function, or goal it serves (still 100% neurokit2; still the
  same-13 names + canonical extras + EOG features; still whole-recording nk processing then 8 s
  windowing; still baseline-correct by subtraction; still reads batch_preprocessed_data_25062026 and
  writes features_physio_25062026). Trim verbose comments/docstrings, consolidate the BIDS/task-design
  scaffolding, but change NO behaviour. Same rule applies to extract_eeg_25062026.py and
  generalization_25062026.py: keep them minimal and readable.
- GENERAL PRINCIPLE the user wants for ALL of the 25062026 scripts: precise, SHORT, readable - neurokit2
  and MNE should do the heavy lifting; the scripts are thin orchestration. Strip dead code, redundant
  prints, and over-long docstrings everywhere.


# ============================================================================
# BIG UPDATE 2026-06-27 — neurokit2/MNE REBUILD IS DONE; doc now through §52
# (ALSO read cogload-handoff.md in the memory dir — it is the most current line-by-line log.)
# Everything here SUPERSEDES the "§4 IN-PROGRESS neurokit2 task" block above (that task is finished).
# ============================================================================

## STATUS
analysis_summary.docx now runs through §52 (~85 tables, ~107 embedded figures). The whole
neurokit2/MNE rebuild + a long series of follow-up analyses (§42–§52) are done and documented.

## THE FINAL 4 PIPELINE SCRIPTS (all run on the real 96 recordings; in PycharmProjects/off_line_model)
- preprocessing_10072026.py  <<< CURRENT preprocessing script (2026-07-10; SUPERSEDES preprocessing_25062026.py).
  Exact copy of preprocessing_25062026.py with the ONE change being the GSR/ECG good-channel SELECTION,
  now using the validated metric-based detector (INLINED so the script is standalone - no import of another
  script): GSR kept by physiological amplitude BAND + onset-trimmed 5 s smoothness (rejects a dead ~1e-9 S
  or oscillatory no-battery channel); ECG lead kept by isoelectric-baseline R-peak SNR with a tie-break
  that defaults to ECG1 unless ECG2 is >10% cleaner. Output folder -> batch_preprocessed_data_10072026
  (NOT yet run; re-preprocessing produces FIFs carrying the CORRECT GSR1/ECG lead). Everything else
  (EEG=MNE only; physiology UNFILTERED; nk.ecg_peaks Kubios R-peaks; KEEP VEOG/HEOG as EOG_vertical/
  EOG_horizontal) is identical. [preprocessing_25062026.py is the previous version - do NOT use it going
  forward; its FIFs carry the WRONG channel: GSR2 in 92/96, ECG2 in 72/96.]
- extract_eeg_10072026.py  <<< CURRENT (2026-07-10; copy of extract_eeg_25062026.py, ONLY folders changed;
  standalone). Reads batch_preprocessed_data_10072026 (MNE psd_array_welch) -> features_eeg_10072026
  (EEG unaffected by the channel fix). [old: extract_eeg_25062026.py -> features_eeg_25062026.]
- extract_physio_10072026.py  <<< CURRENT (2026-07-10; copy of extract_physio_25062026.py; standalone).
  Reads batch_preprocessed_data_10072026 (100% neurokit2, 22 physio features) -> features_physio_10072026,
  and ALSO applies the GSR channel-integrity corrections: multiplies GSR by the sub-004b/sub-012a rescale
  gain at the signal level and blanks the sub-003b corrupt GSR columns (reads _channel_gsr_rescale_v2.json
  + _channel_corrupt_mask_v2.json). [old: extract_physio_25062026.py -> features_physio_25062026.]
- generalization_10072026.py  <<< CURRENT (2026-07-10; copy of generalization_25062026.py; STANDALONE -
  the within_subject_blockcv block-CV engine is INLINED, no cross-script import). Reads
  features_eeg_10072026 + features_physio_10072026; 4 regimes x {eeg,physio,both}.
  [old: generalization_25062026.py imported within_subject_blockcv as W and read features_*_25062026.]
- Engine reference: within_subject_blockcv.py (load_recording_by_label / feature_frame / _prepare /
  within_subject_block_cv) is now INLINED into generalization_10072026 (kept as a standalone file for the
  older decoders that still import it).
- RUN ORDER (corrected pipeline): preprocessing_10072026 (all raw -> batch_preprocessed_data_10072026) ->
  extract_eeg_10072026 + extract_physio_10072026 -> generalization_10072026. All four are standalone.

## FINAL FEATURE DEFINITIONS (after the §46 corrections — IMPORTANT, these are current)
EEG 191 = 186 per-channel (theta/alpha/beta_power x 62 channels, dB vs rest) + 5 workload:
  - workload_frontal_theta_power   = mean theta over Fz/FCz/Cz (dB)
  - workload_posterior_alpha_power = mean alpha over Pz/P3/P4/POz/Oz/O1/O2 (dB)
  - workload_low_beta_power        = mean 13-20 Hz over FRONTO-CENTRAL FC1/FCz/FC2/C1/Cz/C2 (dB)  [§45.6/§46]
  - workload_theta_alpha_ratio     = LINEAR frontal_theta/posterior_alpha (a ratio is not a power)
  - workload_engagement_index      = CANONICAL Pope beta/(alpha+theta) over Cz/Pz/P3/P4/POz, LINEAR  [§46]
  => 189/191 features are log-power (dB vs rest); only the 2 ratio/index are linear, by design.
Physio 22 = 6 ECG (mean/std RR, mean/std HR, HRV_RMSSD, HRV_pNN50) + 3 RESP (rate_per_min,
  respiration_amplitude, rate_std) + 8 GSR (mean/std/slope SCL, SCR_count, mean_SCR_amplitude,
  mean_SCR_latency, SCR_area, SCR_area_AUC) + 5 EOG (blink_count, blink_rate, blink_mean_amplitude,
  heog_std, heog_range).  (2 exact duplicates removed in §43.5: ecg_HRV_SDNN==1000*ecg_std_RR;
  gsr_SCR_amplitude_canonical==gsr_mean_SCR_amplitude.)
Physio computed at FULL FIF rate (NOT downsampled); EEG downsampled 1200->300 Hz for spectra.

## KEY NUMBERS (block-level LINEAR balanced acc; chance 0.50)
- NEW eeg    : within 0.527 / LOSO 0.551 / LOTO 0.530 / x-session 0.556   (after §46 refinement)
- NEW physio : within 0.558 / LOSO 0.539 / LOTO 0.513 / x-session 0.532   (UNMASKED)
- NEW both   : within 0.549 / LOSO 0.576 / LOTO 0.530 / x-session 0.551   (UNMASKED)
- After §50 MASKING corrupted physio: physio LOSO 0.539->0.505 (honest ~chance; the "signal" was
  artifact); both LOSO 0.576->0.584 (improves). _gen42_results.json holds the UNMASKED refined numbers.
- Story stands: EEG carries essentially all the signal; physio ~chance at this window; load is
  low-dimensional (one posterior-alpha feature rivals the full model); cross-task/cross-session are the
  hard walls; refinements were about CORRECTNESS not accuracy (|Δ|<=0.007).

## DOC SECTIONS §42-§52 (each appended via append_sectionNN.py; each opens with the provenance paragraph)
§42 rebuild OLD-vs-NEW x{eeg,physio,both} + EOG-contribution + §42.5 three-way (prev/current/+eye).
§43 feature-by-feature OLD-vs-NEW table + library internals; §43.5 duplicate-removal.
§44 8-panel subjects-average 1/f spectra (task x condition), per-subject common-scale normalized.
§45 FOOOF periodic-vs-aperiodic; §45.5 per-task NEUROPHYSIOLOGY; §45.6 REGIONAL (canonical channels;
   low-beta -> fronto-central decision + the midline-vs-lateral MOTOR-CONFOUND check). KEY RESULT: the
   alpha load effect is GENUINELY PERIODIC (regional nback alpha -0.088, p<0.001), theta UP (switch
   +0.043), fronto-central low-beta DOWN (nback -0.049, rotation -0.018), aperiodic exponent steeper with
   load (nback +0.058, p=0.005).
§46 EEG feature refinement (Pope engagement + linear ratio + fronto-central low-beta; log audit;
   re-extracted + re-decoded; only 2/191 features differ from §42).
§47 per-TASK per-TRIAL drift scatter (ses-a, subject-colored dots, per-subject block-mean lines,
   Easy/High block shading).  §48 per-FEATURE per-BLOCK drift (27 figs, 4 task subplots each).
§49 OUTLIER detection (modified-z|>3.5) + cleaned plots + the feature-dropping-method explanation.
§50 channel-selector AUDIT (it picks the RIGHT channel but has NO absolute quality gate + the GSR metric
   is crude) + per-RECORDING corrupted-channel MASKING -> features_physio_25062026_masked (GSR masked 8
   recs incl. all sub-004 ses-b; ECG masked 6 recs mostly sub-007) + decode effect.
§51 96x96 recording->recording TRANSFER matrices: 6 BIG monochromatic plots (Sveta-style: every
   recording labeled on both axes, dark self-fit diagonal, Blues 0.40-1.00), {eeg,physio,both} x
   {no drift, WITH §37 drift correction}. Near chance; faint same-subject(+0.01)/same-task(+0.01..0.02)
   structure; drift correction made ~ZERO difference (single->single transfer doesn't expose the drift).
§52 FULL CONSOLIDATED METHODS + complete FEATURE CATALOGUE (6 tables: Computation | expected Hard-vs-Easy
   per literature | mechanism, for EVERY feature) + exact folds (within block-CV StratGroupKFold
   n_splits=min(4,#E,#H); LOSO 48; LOTO 48; cross-session 96).

## OPEN THREADS / OFFERS I MADE BUT DID NOT DO (likely the next requests)
1) WINDOW-SIZE (the LAST live discussion, unfinished): blocks are ~60-95 s (colors 95 / nback 87 /
   rotation 65 / switch 62). 8 s is fine for EEG band power + GSR SCL; the SLOW features (time-domain HRV
   RMSSD/SDNN/pNN50, respiration rate+variability, GSR SCR count/amp/area, blink rate) need ~30-120 s and
   are only marginally captured even at block level. LF/HF frequency-domain HRV needs ~2-5 min ->
   STRUCTURALLY INFEASIBLE here (blocks ~1-1.5 min and Easy/High blocks ALTERNATE so you cannot
   concatenate a single condition). I OFFERED: implement slow-feature extraction over the WHOLE
   CONTINUOUS BLOCK (HRV time-domain + respiration + GSR-SCR per block; EEG/fast stays at 8 s) + re-decode
   to see if better-estimated physiology helps. NOT done — this is the natural next step if the user wants
   to push physiology.
2) Make the masked physio CANONICAL and re-run §42-49 with it (currently masked is a separate
   non-destructive folder; §42-49 used the unmasked set). NOT done.
3) Improved channel SELECTOR for a future preprocessing pass: add an absolute quality gate (e.g. ECG
   nk.ecg_quality < ~0.85 -> reject) + a better GSR metric (penalize implausible SCR rate + transient
   excursions). Needs ~1 h ICA re-preprocess; per the §50 evidence it WON'T recover sub-001/007 (their
   kept channel is already the better one). NOT done.
4) Robust-scaled GSR drift figures (per-panel z-score / percentile-clip so the tiny Siemens features show
   structure instead of collapsing to ~0).
5) Tighter color range (0.45-0.65) or train-on-all-of-a-subject's-recordings versions of the §51 transfer
   matrices (mono + 0.40-1.00 range makes the off-diagonal faint).
6) A full reference list for §52.

## STANDING RULES (the user enforces these strictly — never violate)
- NEVER modify originals; make COPIES. NEVER overwrite data/folders (everything non-destructive).
- Config-driven scripts (no input()). Append findings to analysis_summary.docx via python-docx; do NOT
  re-run generate_summary_doc.py.
- Every NEW doc section OPENS with the numbered "Which steps lead me to the results that are shown in this
  section:" provenance paragraph (Step 1..N with numbered sub-steps; template
  section_opening_paragraph_guide.docx).
- COMPUTE NUMBERS FIRST, read them, THEN write interpretation (I burned this twice very early on).
- To revise the LAST doc section: truncate at its heading (remove its block elements up to the trailing
  sectPr) then re-append (pattern used for §42, §46, §51). New sections: each append_sectionNN.py guards
  with "already present".
- python: use PYTHONIOENCODING=utf-8 for any docx readback (the Windows console is cp1252 and chokes on Δ).
- fooof 1.1.1 installed (deprecation warning is fine). neurokit2 0.2.13, mne 1.12.1, pyprep.

## FILE MAP (this session, all in PycharmProjects/off_line_model)
Scripts: preprocessing_25062026.py, extract_eeg_25062026.py, extract_physio_25062026.py,
generalization_25062026.py, generalization_25062026_report.py, aperiodic_1f_plot.py,
fooof_decomposition.py, fooof_regional.py, lowbeta_region_scan.py, drift_dots_plot.py,
drift_blocks_plot.py, drift_blocks_clean_plot.py, mask_bad_physio.py, build_transfer_matrices.py,
append_section42.py ... append_section52.py (+ 42_5, 45_5, 45_6).
Result artifacts: _gen42_results.json, _fooof_results.json, _fooof_regional_results.json,
_outlier_map.json, _transfer_matrices.npz, _transfer_<set>_<drift>.png, _drift_*.png,
_drift_blocks_clean_*.png, _aperiodic_1f.png, _fooof_periodic_4panel.png, _fooof_regional_12panel.png.
Data (Desktop\thesis\Anaysis\Data_CogLoad): batch_preprocessed_data_25062026;
cross_generalisation_varica\features_eeg_25062026 / features_physio_25062026 / features_physio_25062026_masked.

# ============================================================================
# UPDATE 2026-06-27 (later) — §53 BLOCK-LEVEL SLOW PHYSIOLOGY (window-size thread RESOLVED)
# ============================================================================
The "WINDOW-SIZE / slow-physiology" open thread is DONE and written up as §53.

WHAT WAS DONE
- extract_physio_block_25062026.py -> features_physio_block_25062026 (96 csv): the SAME 22 neurokit2
  physio features, but computed ONCE over the whole continuous block (span = first stimulus -> last
  trial's window-end, capped at the next block's first stimulus; median ~48-85 s by task) then
  BROADCAST to every trial of the block. EEG stays 8 s; baseline = whole resting segment (one long
  window). Imports all helpers from extract_physio_25062026 (original untouched).
- mask_block_physio.py -> features_physio_block_25062026_masked: applies the SAME §50 corrupted-channel
  flags (8 GSR, 6 ECG recordings; detected on the 8 s set, a property of the channel not the window).
- decode_physio_block.py + decode_physio_block_masked.py -> _gen_physio_block(_masked)_results.json:
  all 4 regimes (within block-CV, LOSO, LOTO, cross-session) for eeg / physio_8s / physio_block /
  both_8s / both_block, unmasked + masked. plot_physio_block.py -> _physio_block_compare.png.
- append_section53.py -> §53 in analysis_summary.docx (2 tables + figure + interpretation).

KEY NUMBERS (block-level LINEAR balanced acc; MASKED = the honest set; chance 0.50)
  within-subject : physio 0.554->0.602 (+0.048)   both 0.549->0.596 (+0.047)   [physio now > EEG 0.527]
  cross-task     : physio 0.508->0.536 (+0.029)   both 0.533->0.549 (+0.016)
  cross-subject  : physio 0.505->0.515             both 0.584->0.566 (DOWN)    [see caveat]
  cross-session  : physio 0.534->0.546             both 0.548->0.550           [neutral]
- UNMASKED both_block LOSO = 0.587 is the best single number in the study, BUT masking collapses it
  (0.584->0.566): the apparent cross-subject gain was riding the §50 corrupted channels. Honest best
  LOSO stays masked-8s both = 0.584.
- STORY: block-level slow physiology robustly helps WITHIN-SUBJECT and CROSS-TASK (well-estimated
  autonomic load response), is NEUTRAL cross-session, and does NOT help cross-subject (subject-specific
  scale of the slow response doesn't pool). Mechanism + caveat in §53.3.

CAVEAT / next robustness check (OFFERED, NOT done): each block contributes one constant vector, so the
within-subject gain could be partly slow within-session drift; a §37-style per-recording detrend of the
block features is the clean control (leak-free block-CV + alternating Easy/High already mitigate it, and
the cross-task gain has no such confound).

OTHER OPEN OFFERS unchanged: make masked physio canonical + re-run §42-49; improved channel selector;
robust-scaled GSR drift figures; tighter-range/train-on-all §51 matrices; §52 reference list.

# ============================================================================
# UPDATE 2026-06-28 — §54 MECULOUS PIPELINE AUDIT (verdict: NO BUG; drift-masking confound)
# ============================================================================
User was alarmed that physio appeared to OUTPERFORM EEG within-subject and that accuracies were
near chance even within subject, and demanded a line-by-line audit of every script + report in the doc.

WHAT WAS DONE
- Read every pipeline script line by line (preprocessing_25062026, extract_eeg_25062026,
  extract_physio_25062026, extract_physio_block_25062026, within_subject_blockcv, generalization_25062026,
  mask_*/decode_*/plot_* ). Then ran controls: audit_controls.py + audit_controls2.py ->
  _audit_results.json; plot_audit.py -> _audit_drift_controls.png; append_section54.py -> doc §54.

VERDICT: NO code / labelling / windowing / leakage bug.
- DATA INTEGRITY clean: 0 EEG-vs-physio (block,y) mismatches across 96 recs; 0 all-NaN EEG cols;
  block-broadcast physio correctly constant within block; classes balanced.
- PERMUTATION NULL (shuffle block->label within recording, same CV) = ~0.50 in EVERY condition
  (raw, leak-free-detrend, global-detrend) -> no label leak, no metric bias. Block-position-only = 0.000.

ROOT CAUSE of both worries = WITHIN-SESSION DRIFT MASKING. Slow drift across the ~8 blocks is large
label-irrelevant variance that MASKS the load signal, and masks EEG MORE than physio.
Within-subject block-CV, linear, balanced acc (mean over 96):
                 EEG     physio_8s   physio_block
  RAW            0.527    0.558       0.594
  LEAK-FREE det  0.611    0.634       0.633     <- HONEST (slope fit on TRAIN blocks only)
  GLOBAL det     0.755    0.638       0.810     <- transductively OPTIMISTIC (slope uses test blocks)
  perm null      ~0.50    ~0.50       ~0.50     (every row)
- Leak-free detrend lifts EEG +0.084 but physio block only +0.039 -> EEG (0.611) ~ physio (0.633):
  the "physio>EEG" ordering COLLAPSES to a tie. The raw gap was differential drift contamination.
- Honest within-subject = ~0.61-0.63 (NOT the drift-masked ~0.53).

METHODOLOGICAL CATCH: the GLOBAL whole-recording §37 detrend (used in §37 and the §51 transfer
matrices) is transductively optimistic (fits the slope using the test-fold blocks' OWN feature values;
not a label leak - perm null ~0.50 - but it inflates). USE the LEAK-FREE per-fold detrend as the
standard within-subject (and pooled cross-subject) preprocessing and report it as the headline;
raw = pessimistic bound, global-detrend = optimistic bound.
NOTE: cross-subject "physio>EEG" (LOSO both_block 0.587) is the SEPARATE §50 corrupted-channel story
(masking drops it to 0.566); §54 is specifically the WITHIN-SUBJECT drift story.

OPEN FOLLOW-UPS now: re-run the headline regimes (within / LOSO / LOTO / x-session) with the LEAK-FREE
per-fold detrend baked in as the standard, and consider re-stating §37/§51 with the leak-free version.

# ============================================================================
# BIG UPDATE 2026-07-07 — §60 (complexity/Hilbert) + §61 (load-vs-fatigue dissociation)
# ============================================================================
Doc now through §61 (105 tables, 119 images). All work this chat is CSV/feature-based (NO
re-preprocessing); every result recomputed from saved per-trial CSVs. GUIDE UPDATE:
section_opening_paragraph_guide.docx now has an explicit "Fully stand-alone - no cross-references"
rule (section 1 + intro) and its §37 worked example had "(section 27)"/"see section 31" stripped.

§60 — COMPLEXITY & HILBERT vs posterior alpha (tests colleague Sveta's "complexity+Hilbert are my
strongest" claim on THIS data). svetatest_complexity_hilbert.py (SampEn, Higuchi FD, Hilbert-alpha
mean + within-trial slope on posterior & frontal region-mean signals; reuses extract_eeg_25062026
windows; posterior_alpha/frontal_theta as refs) -> _svetatest_features.csv + _svetatest_results.json;
append_section60.py. RESULT (within-subject block-CV, leak-free detrend): NONE beat posterior alpha
(nback 0.686 / all 0.578). Hilbert-alpha-MEAN ≈ alpha (median within-rec r=0.78) = alpha in disguise;
SampEn/FD weak ~0.51-0.54; COMBO 5 new feats L1-SVM 0.652 nback / 0.566 all = BELOW single alpha.
Hilbert-alpha-SLOPE at chance (0.509) => load effect is TONIC not phasic => "real per-trial windows"
won't boost band-power decoding (answered the per-trial-window question).

§61 — SEPARATING LOAD ALPHA FROM TIME-ON-TASK/FATIGUE (posterior alpha, frontal-midline theta,
fronto-central low-beta). Scripts: fatigue_parallel_drift.py (_fatigue_parallel_drift.png);
fatigue_iaf.py (FIF pass -> _fatigue_iaf_trials.csv, _fatigue_iaf.png); fatigue_subband_residual.py
(FIF pass -> _fatigue_subband_trials.csv, _fatigue_subband.png); fatigue_theta_beta.py
(_fatigue_theta_beta.png); fatigue_summarize.py (consolidates ALL from saved per-trial CSVs + the
theta-switch check -> _fatigue_all_results.json); append_section61.py (embeds 4 figures; opening
paragraph FULLY stand-alone). Stats = per-subject High-Easy diff, Wilcoxon across 12 subjects.
- Design E,H,H,E,E,H,H,E => Easy & High both mean block-pos 4.5 => a linear drift can't fake Easy/High.
- Posterior alpha: both conds drift UP (+0.09 dB/block); gap -0.45 dB (11/12, p=0.001); detrend leaves
  it identical (-0.449->-0.452); IAF FLAT (+0.01 Hz/block -> NOT drowsiness); load mildly UPPER-alpha
  (10-13 Hz) specific; gap narrows late (partial habituation).
- Fronto-central low-beta: CLEANEST -0.44 dB, ALL 12/12 subjects, p<0.001, drift-independent.
- Frontal-midline theta: weak/ns pooled (+0.12, p=0.13; load & fatigue BOTH raise it = confounded); but
  SWITCH-only SIGNIFICANT (+0.175, p=0.034, drift-flat) yet decodes ~chance (0.51) alone => useful for
  group inference in switch, NOT single-trial decoding. §61.4 = the switch-theta check.
- §61.1 = literature-basis table (marker directions under load vs fatigue + citations: Pfurtscheller &
  Lopes da Silva 1999, Klimesch 1999, Gevins 1997, Jensen & Tesche 2002, Cavanagh & Frank 2014, Wascher
  2014, Craig 2012, Oken 2006, Engel & Fries 2010, Pope 1995, Angelakis 2004).

PRE-COMPACTION LOG CHECKED (poster-revision saga): everything substantive is ALREADY documented — the
"why n-back best for alpha" per-task single-feature LOSO (alpha ~0.75, low-beta ~0.71 nback, chance
others) is in the §56 poster provenance; spectrogram absolute/density scaling in §57; electrode lists +
frontal-midline vs fronto-central in §52/§61. Nothing major missing. Optional tiny add: a one-line
methods note that the absolute spectrograms use scipy DENSITY scaling (µV²/Hz) so dB reads negative (a
units offset, not negative power; scaling="spectrum" lands in Sveta's +33..57 dB range).

New memory file: cogload-fatigue-dissociation.md (in the memory dir).

# ============================================================================
# BIG UPDATE 2026-07-08 — §60-§65 (Sveta replication, calibration, ERP, PAC) + reframes
# READ THIS: several new analyses; some doc sections auto-finalize via a watcher (see MECHANISM).
# ============================================================================

## DOC STATE
analysis_summary.docx runs through §63 in the doc NOW; §64 (ERP) + §65 (PAC) appenders are WRITTEN and
wired into the auto-regen. §62 is PRELIMINARY until the features-vs-windows run finishes -> then a
watcher truncates §62-to-end and re-appends §62(final)+§63+§64+§65 in order. Guide rule still holds:
every new section opens with the numbered "Which steps lead me..." provenance paragraph, FULLY
self-contained, NO cross-references (PI reads them). section_opening_paragraph_guide.docx was UPDATED
this chat with an explicit "Fully stand-alone - no cross-references" rule.

## §60 — COMPLEXITY & HILBERT vs posterior alpha (svetatest_complexity_hilbert.py -> _svetatest_*.json;
append_section60.py). Tests a colleague's "complexity+Hilbert are my strongest" claim. Within-subject
block-CV leak-free: NONE beat posterior alpha (nback 0.686/all 0.578). Hilbert-alpha-MEAN ~= alpha
(median within-rec r=0.78); SampEn/FD weak; COMBO L1-SVM 0.652 nback/0.566 all < single alpha.
Hilbert-alpha-SLOPE at chance (0.509) => load effect is TONIC not phasic => per-trial re-windowing won't
help band-power decoding.

## §61 — LOAD vs TIME-ON-TASK/FATIGUE dissociation (fatigue_*.py; fatigue_summarize.py ->
_fatigue_all_results.json; append_section61.py; 4 figs). Design E,H,H,E,E,H,H,E => condition orthogonal
to linear time. Posterior alpha: both conds drift UP over session, High<Easy gap -0.45 (11/12,p=0.001),
detrend leaves it identical, IAF FLAT (not drowsiness), load mildly upper-alpha. Fronto-central low-beta:
CLEANEST -0.44 dB all 12/12 p<0.001 drift-independent. Frontal theta: weak/ns pooled but SWITCH-only sig
(+0.175,p=0.034) yet decodes ~chance. §61.1 = literature table (Pfurtscheller&LopesdaSilva 1999, Klimesch
1999, Gevins 1997, Jensen&Tesche 2002, Cavanagh&Frank 2014, Wascher 2014, Craig 2012, Oken 2006,
Engel&Fries 2010, Pope 1995, Angelakis 2004).

## §62 — SVETA'S 3038-FEATURE PIPELINE, replicated FAITHFULLY. sveta_eeg_features.py = her
get_eeg_features_full (49 feats/ch: 6 morphology, 6 band powers, 2 ratios, 3 complexity [ApEn/SampEn m2
r0.2SD on 4Hz-downsample + box-count FD], db4 L10 wavelet detail 5-10 mean/var/energy/entropy, 7 Hilbert;
her VARIABLE inter-trial windows [stim-0.5s -> next stim], native 1200Hz, common-avg-ref). sveta_cv.py =
her block-pair holdout + nested LASSO [prescreen ~500 by zscore|Welch t|+|corr|, LASSO minMSE cap60] +
C-tuned linear SVM, balanced acc. sveta_compare.py -> _sveta_compare_rows.csv/_results.json. RESULT
(within-recording, her CV): OVERALL her 3038 (0.605) ~= user 191 EEG (0.607) TIE; n-back user 0.702 > her
0.651 (p=0.003, 19/24) BUT windows differed (confound). user_herwin_compare.py = user's 191 features on
HER windows (leak-free) => SAME-WINDOWS comparison isolates features: n-back user@her 0.668 ~= her 0.655
(TIE); user@8s 0.716 > user@herwin 0.668 => the user's edge was WINDOWING (8s > her short ~2-4s windows),
NOT features. STABILITY (stability_analysis.py, Nogueira+Jaccard, n-back): BOTH selectors near-random
(Nogueira user 0.145 / sveta 0.214, both <<1 = untrustworthy feature lists); what reproduces in both =
band-power-type (hers via Hilbert-beta ~= beta power). VERDICT: rich 3038-feature pipeline neither
out-decodes nor more-stably-selects than 191 band powers; NOT leaving signal on the table; lever is window
length not feature count. Cached her matrices in _sveta_mats/. append_section62.py + regen_section62.py.

## §63 — CALIBRATION / PERSONALIZED DECODER (calibration_benchmark.py -> _calibration_results.json +
_calibration_curve.png + _calibration_by_task.png; loso_source_size.py -> _loso_source_size.*;
append_section63.py has 63.1-63.4). LEAK-FREE reframe of generalization: block-level, per-recording z-norm
from ONLY train-available blocks (source = own stats; target = only its K calibration blocks; K=0 = pooled
cold start; test blocks NEVER in any stat -> INDUCTIVE; K=0 sanity = ~0.55 matches all other cold-start
estimates). CURVE (EEG, bal-acc): cross-session 0.55->0.59->0.68->0.69 (K=0..3); LOSO 0.55->0.54->0.64->
0.69; within-subject ceiling 0.67. => "load generalizes to new session/person WITH ~2 calibration blocks"
(K=1 too noisy, benefit from K=2). PER-TASK: n-back calibrates fastest/highest (cross-sess ->0.83 by K2,
LOSO ->0.87 K3), color strong, switch modest, ROTATION null (ceiling 0.49, no signal to personalize).
§63.4 CONTROL: LOSO>cross-session was TRAINING-SET SIZE (LOSO pools 11 subj ~88 blocks vs cross-session 1
session ~8 blocks); LOSO accuracy rises with n source subjects (n-back 0.62@1 -> 0.70@8); at matched
1-source LOSO ~= or < cross-session. LEAKAGE LESSON: the FIRST version z-scored each recording by ALL its
blocks (transductive) -> inflated (cross-session 0.70 > within-ceiling 0.668, impossible); fixed to
train-only-block normalization. (This is the standard leak trap - watch it in any per-recording norm.)

## §64 — ERP (stimulus-locked P300), erp_stim.py -> _erp_parietal.png / _erp_frontal.png + _erp_data.npz;
append_section64.py (computes windowed-amplitude Wilcoxon stats from the npz). Epoch -200 -> +800ms,
baseline -200 -> 0, per subject avg Easy vs High, group + BETWEEN-SUBJECT SEM. Regions: centro-parietal
Pz/CPz/CP1/CP2/P1/P2 (P300), frontal-midline Fz/FCz/Cz. RESULT: classic "High -> smaller P300" NOT seen;
n-back shows a LARGER SUSTAINED centro-parietal positivity for High (~200-800ms), a sustained shift not a
discrete P300 -> consistent with TONIC finding; other tasks weak/overlapping, frontal noisy. Caveats:
0.5Hz highpass attenuates slow comps (0.1Hz needed for CNV/LPP); averages ALL stimuli not target-P3b.
Lit: Polich 2007, Kok 2001, Donchin&Coles 1988.

## §65 — PAC (phase-amplitude coupling), pac_block.py -> _pac_block_{lowbeta,highbeta,lowgamma}_*;
append_section65.py. Frontal-midline theta (4-8, Fz/FCz/Cz) PHASE -> parietal (Pz/P3/P4/POz/Oz/O1/O2)
AMPLITUDE. Tort Modulation Index + SURROGATE z (circular-shift amp N=200, z=(MI-mean)/sd) PER BLOCK (block
~48-95s = hundreds of theta cycles = stable MI; leak-free: label-blind within-block feature). Easy vs High
per-subject Wilcoxon. RESULT: ALL THREE bands NULL - low-beta(13-20), high-beta(20-30), low-gamma(30-40)
all weak (z~0) and no sig Easy/High (all p>=0.11); n-back/rotation even trend NEGATIVE for gamma (opposite
to theta-gamma WM prediction). Full gamma (>40) UNTESTED (0.5-40 low-pass filters it; needs wideband
re-preprocess+ICA - DECIDED probably NOT worth it given low-gamma null). Lit: Canolty 2006, Tort 2010,
Lisman&Jensen 2013, Axmacher 2010, Aru 2015 (surrogate pitfalls).

## BIG-PICTURE NARRATIVE (thesis): the decodable load signal is a TONIC BAND-POWER LEVEL (posterior alpha
suppression, fronto-central low-beta), NOT phasic/evoked/coupling. Confirmed from every angle this chat:
Hilbert-slope chance (§60), ERP = sustained not phasic (§64), PAC null all bands (§65), fatigue
dissociation clean (§61). Low-dimensional (one alpha feature ~= full model; Sveta's 3038 don't beat 191,
§62). Generalization weak cold-start (~0.55) but recovers to ~within-subject (~0.65-0.87 n-back) with ~2
calibration blocks (§63) = the deployable "personalized monitor" result. Also discussed (no code):
calibration vs domain adaptation vs Optimal-Transport DA (OTDA); transformers need ~50-100+ subjects or a
pretrained EEG foundation model, not viable at n=12; per-trial windowing won't help (tonic).

## AUTO-REGEN MECHANISM (IMPORTANT): a background watcher waits for _user_herwin_results.json (written when
the features-vs-windows run finishes, ~89/96 at handoff) then runs regen_section62.py, which truncates the
doc from the §62 heading to the end and re-appends §62(final)+§63+§64+§65 via their append_sectionNN.main().
So ALL of §62-65 finalize automatically when that run completes. IF the watcher died OR the doc still shows
preliminary §62 / missing §64-65: run `python regen_section62.py` manually (needs _user_herwin_results.json
to exist; if not, wait for the run). Verify: docx headings 62-65 present, no cross-references, §62.2 no
longer says PRELIMINARY.

## KEY SCRIPTS THIS CHAT (all new, originals untouched): sveta_eeg_features.py, sveta_cv.py,
sveta_compare.py, user_herwin_compare.py, stability_analysis.py, calibration_benchmark.py,
loso_source_size.py, erp_stim.py, pac_block.py, fatigue_parallel_drift.py, fatigue_iaf.py,
fatigue_subband_residual.py, fatigue_theta_beta.py, fatigue_summarize.py, svetatest_complexity_hilbert.py,
append_section60.py .. append_section65.py, regen_section62.py.

## STILL OPEN / OFFERED: (1) full-gamma theta-PAC needs wideband (0.5-80) re-preprocess+ICA (~hours) -
probably skip given low-gamma null. (2) documenting the DA/OTDA-vs-calibration discussion (conceptual, no
results) - optional. New memory file: cogload-fatigue-dissociation.md.

## NEXT-SESSION TODO — TARGET-LOCKED n-back ERP (feasibility CONFIRMED 2026-07-08):
Behaviour files Subjects/results only/{a,b}/subj_*_nback_*.xlsx (BOTH sessions exist) have per-trial:
col correct_response == keypress => TARGET (match, response required), == no_keypress => NON-target;
condition back_0=Easy / back_2=High; phase TRAIN/TEST (use TEST); also stim_time, trial_stimuli, reaction_time, correct.
TEST-phase behaviour trials align 1:1 in order with EEG test stimuli (select_test_stimuli).
BUILD: target-locked n-back ERP = epoch match(target) vs non-match x Easy vs High, centro-parietal P3b window 300-500ms + late 500-800, between-subject SEM + windowed Wilcoxon. Tests whether a PHASIC target-P3b load effect (classic reduced/delayed P300) exists that the current all-stimulus average (section 64) washes out. Only n-back has a clean target; rotation/switch do not.

UPDATE 2026-07-08 (later): the target-ERP TODO above is DONE = section 66 (erp_target_nback.py -> _erp_target_nback.png; append_section66.py, added to regen chain). KEY FINDING - DOUBLE DISSOCIATION in n-back: TARGET(match) P3b is REDUCED under High (Easy +3.60 -> High +2.64 uV, d -0.96, p=0.016, 10/12 subjects) = the CLASSIC phasic P300 load effect that the all-stimulus average (sec 64) MASKS; NON-target trials are MORE positive under High in both windows (+1.07/+1.10 uV, p<0.001, 12/12) = the tonic positivity. Non-targets ~4x targets so the grand average is tonic-dominated and hides the P3b reduction. REVISES the pure-tonic narrative: load has BOTH a PHASIC target-P3b marker (n-back only) AND a tonic component; single-trial band-power DECODING is still carried by the tonic level. NEXT IDEAS: single-trial target-P3b amplitude decoding; 0.1 Hz re-preprocess to render the slow/sustained component; targets undefined for rotation/switch.

UPDATE 2026-07-08: OT domain adaptation TRIED = section 67 (da_ladder.py -> _da_ladder_results.json; append_section67.py, in regen chain; manual Sinkhorn OT + CORAL, NO POT dependency). Cold-start (no target labels) EEG block-level: none ~0.55; z-norm LOSO 0.641 / xsess 0.700; CORAL fails (~0.55, thin 8-block target); OT LOSO 0.641 / xsess 0.667. OT does NOT beat z-norm (tie on LOSO, z-norm higher xsess) => the shift is FIRST-MOMENT (location/scale), so simple per-recording z-norm is the right lever; OT/CORAL add nothing. Confirms sec 63. Bonus deployment point: unsupervised TRANSDUCTIVE DA (z-norm or OT) recovers the cross-subject/session gain with ZERO labels (complementary to sec 63 labeled calibration). Lit: Courty 2017 TPAMI, Cuturi 2013, Sun 2016 CORAL. DOC NOW THROUGH section 67.

IN-PROGRESS 2026-07-08: per-trial + feature-set DA ladder = da_ladder_trial.py (trial-level, reuses da_ladder.agg/da_one; EEG/both/physio x LOSO+cross-session x none/znorm/CORAL/OT) -> _da_ladder_trial_results.json. Was RUNNING at chat end (slow: linear SVC over ~1300 trials x 48 LOSO folds x 3 sets). WHEN DONE: read _da_ladder_trial_results.json and ADD to section 67 as a per-trial+feature-set table (regime x method, for eeg/both/physio). Expected: per-trial baselines ~0.52-0.53 (< block ~0.55); z-norm lifts EEG/both; physio-only ~chance (physio null at 8s); OT ties/below z-norm again. If the run died, just re-run: python da_ladder_trial.py (few min).

DONE 2026-07-08: per-trial + multimodal DA ladder FINISHED = da_ladder_trial.py -> _da_ladder_trial_results.json (NOTE: da_ladder.score switched SVC->LinearSVC for speed; block-level sec 67 numbers were SVC but ~same). PER-TRIAL cold-start bal-acc none/znorm/CORAL/OT: EEG loso .533/.574/.548/.575 xsess .554/.583/.555/.589; BOTH loso .535/.579/.542/.574 xsess .554/.607/.548/.594; PHYSIO loso .516/.542/.519/.549 xsess .532/.576/.532/.540. FINDINGS: per-trial gains SMALLER than block (trial noise); z-norm ~= OT everywhere (OT never beats z-norm); CORAL weak; EEG+physio marginally > EEG at cross-session (znorm .607); physio-only weakest (~chance..0.576). CONFIRMS block conclusion. TODO NEXT CHAT: add as section 67.3 (per-trial x {eeg,both,physio} table) by extending append_section67.py to also read _da_ladder_trial_results.json then truncate+reappend sec 67 via regen_section62.py.

# ============================================================================
# USER TODO IDEAS (saved 2026-07-09) - REMIND THE USER; run these next.
# Run ALL of them for BOTH block-wise and trial-wise, and for EEG-only / physio-only / BOTH
# (exception: idea 3 is EEG-band-only by definition).
# ============================================================================

IDEA 1 - Extra-Trees weighted voting: a forest of 100 EXTREMELY randomized trees
(sklearn ExtraTreesClassifier, n_estimators=100), with a weighted voting scheme. Ref: Appel et al.
2018 "Cross-subject workload classification using pupil-related measures". [My take: LOW expected
value - this study established the load signal is LOW-DIMENSIONAL and LINEAR (one alpha feature ~=
the full model; linear SVM ~= everything; Sveta's 3038 features did not beat 191), so a
high-capacity nonlinear tree ensemble is unlikely to beat the linear SVM and may overfit at n=12.
But it is CHEAP to run - do it for completeness. Note Appel used PUPIL (eye-tracking), which we do
NOT have; we only have EOG blink features.]

IDEA 2 - Transfer Joint Matching (TJM, Long et al. 2014): an unsupervised DA method = MMD-based
subspace/feature alignment PLUS L2,1 INSTANCE RE-WEIGHTING (down-weights source samples irrelevant
to the target). Ref: Zhou et al. 2022 "Cross-Task Cognitive Workload Recognition Based on EEG and
Domain Adaptation". ALSO try that paper's CROSS-TASK regime verbatim: "the source domain is the data
of task A of ALL the subjects, and the target domain is the data of task B of EACH subject" (a
leave-one-task-out-with-DA regime). [My take: the MOST promising of the three. The DA ladder (sec 67)
showed OT/CORAL do NOT beat simple z-norm because the shift is first-MOMENT; but TJM adds a DIFFERENT
axis - INSTANCE REWEIGHTING, i.e. deciding WHICH source samples/subjects to trust. The source-size
control (sec 63.4) showed some subjects are BAD sources, so reweighting them down could genuinely
help where moment-matching cannot. Moderate build ~60-80 lines, no library needed (MMD + projection +
L2,1). This is the real shot at beating z-norm.]

IDEA 3 - MAXIMAL-SOURCE single-feature: for each target SUBJECT, train on LITERALLY EVERYTHING ELSE
(all OTHER subjects x all tasks x all sessions) and test on this subject, using ONLY alpha OR ONLY
beta (a single feature). [My take: HIGHEST value + CHEAPEST + most aligned with the findings - it is
the single tonic band-power feature with the maximum possible training data, extending the source-size
control (sec 63.4) to its extreme. EEG-only by definition (alpha/beta are EEG bands; physio/both do
NOT apply to this idea). Watch-outs: pooling across TASKS as source may DILUTE (posterior alpha is
strong in n-back but ~chance in rotation), so report per-target and maybe per-target-task; use
per-recording z-norm; compare to same-task-only LOSO. Cheap: single column from features_eeg CSVs.]

PRIORITY: idea 3 first (clean maximal-data number, ~minutes), then TJM (idea 2 - the DA method that
could beat z-norm + the Zhou cross-task regime), then Extra-Trees (idea 1 - quick completeness check).
Reuse calibration_benchmark.load() (block) / da_ladder_trial.load_trial() (trial) for the feature
matrices; block-pair or LOSO/LOTO/cross-session folds as in secs 62-67. HONEST PRIOR: given the
low-dimensional, linear, TONIC signal and the first-moment shift established this chat, none is likely
to smash the ceiling - but idea 3 gives a clean max-data cross-subject number and TJM instance-
reweighting is the genuine chance to exceed simple z-normalization.

# ============================================================================
# BIG UPDATE 2026-07-09 - the 3 USER TODO IDEAS + Appel + masking + drift asymmetry
# DONE and DOCUMENTED. Doc now through section 73 (132 tables, 128 images).
# ============================================================================

## WHAT WAS RUN (all block AND 8-s trial, x EEG/physio/both, per the user's explicit grid)
Shared loader: stage_harness.py (H.load(windowing, modality, return_blocks=?); H.znorm; masking via
env STAGE_MASK=1 -> features_physio_25062026_masked). Provenance helper: prov.py (emits the stand-alone
opening paragraph Steps 1-5 per section_opening_paragraph_guide; each section adds Step 6-7).

- IDEA 1 plain = stage1_extratrees.py -> _stage1_results.json (+ _stage1_masked): ExtraTrees(100) vs
  LinearSVC, per-recording z-norm fixed, 4 regimes. FINDING: within SVM>ET (0.664 vs 0.624, trees
  overfit ~8 blocks); LOSO/x-session TIE (~0.64); **CROSS-TASK LOTO: ET rescues 0.516->0.620 (both
  0.522->0.625), permutation p=0.02 (perm_loto.py, 49 shuffles, z~3.6-3.9) = the one REAL positive of
  the chat**. Block>trial. Story: load->band-power is task-invariant but NONLINEAR across tasks (shared
  monotone threshold trees capture, one linear boundary can't). -> section 68.
- IDEA 1 faithful (Appel) = appel_voting.py -> _appel_results.json. Per-subject ExtraTrees + baseline-
  similarity NN vote (Appel 2018 Eq.1: s=1/sum_i w_i|f_new,i-f_old,i|, w=ET importances, f=ABSOLUTE rest
  vector). Rest vectors cached by baseline_vectors.py (FIF pass -> _baseline_eeg_vectors.csv /
  _baseline_physio_vectors.csv, via extract_eeg/physio_25062026.compute_baseline_*_features on the 96
  _desc-baseline_eeg.fif). HONEST NULL: n=all ~= pooled ExtraTrees (EEG block 0.652 vs 0.643); n=1
  (single most-similar) WORST (0.549); accuracy monotone UP with more neighbours => similarity selection
  is counterproductive; per-recording z-norm already removes the offset the fingerprint would exploit.
  -> section 69.
- IDEA 2 (TJM) = tjm.py (kernel TJM: RBF median-gamma + iterated L2,1 source-instance reweighting, no
  library) + stage2_tjm.py -> _stage2_block_results.json / _stage2_trial_results.json (+ block_masked).
  Methods none/znorm/tjm x LOSO(48)/cross_session(96)/ZHOU cross-task (source=taskA all subj, target=
  taskB each rec). FINDING: TJM NEVER beats z-norm (block EEG LOSO 0.639 vs 0.538; xsess 0.700 vs 0.546);
  WORSE than baseline at trial level; only positive = block-level Zhou cross-task (EEG 0.540 > znorm
  0.510, but ~chance). Confirms first-moment shift. -> section 70.
- IDEA 3 (maximal-source single feature) = stage3_maxsource.py -> _stage3_results.json (+ _masked).
  For each target subject train on EVERYTHING ELSE, test on target, ONE feature. EEG alpha/low-beta;
  physio SCL/HR; both alpha+SCL. all_tasks vs same_task source. FINDING: block>8s always; low-beta best
  single (0.638 block) > alpha (0.602); lives in n-back (0.77-0.79); physio single ~chance; both~=alpha;
  **all_tasks == same_task (0.602=0.602, 0.638=0.638) => a single tonic feature SATURATES on same-task
  data, extra cross-task source is redundant**. Permutation -> 0.51 (clean). -> section 71.
- MASKING (user: "YEAH DO THIS") = STAGE_MASK re-runs. physio-ALONE drops (SCL single 0.520->0.474 below
  chance; z-norm physio LOSO 0.615->0.592) = part was §50 artifact; EEG+physio IMPROVES (LOSO 0.641->
  0.657 SVM, 0.644->0.667 ET; xsess 0.692->0.705) = de-noising. Honest best cross-subject block =
  both-masked 0.657. -> section 72.
- DRIFT ASYMMETRY (user asked: is hard-condition habituation asymmetric, hurting even cross-subject?) =
  drift_symmetry.py -> _drift_symmetry.json. First/second session-half x condition, absolute dB. FINDING:
  both conds' suppression RELAXES (drift up); in n-back High drifts ~2x Easy (alpha +0.778 vs +0.360;
  low-beta +0.514 vs +0.192) => gap NARROWS (nback alpha -1.20 -> -0.78) but only MARGINAL (Wilcoxon
  p~0.06 nback, 0.83 pooled), mostly n-back (rotation/switch symmetric, no gap). Caps but does NOT inflate
  (design orthogonality + perm nulls chance); a common LINEAR detrend can't fix a condition-by-time
  interaction. Consistent with the already-documented section 23 (hard-block neural drift is TIME not
  learning; rho -0.25..-0.63) and section 12/13.2 (early-vs-late not decodable across subjects=drift is
  subject-specific). -> section 73.

## PER-TRIAL DA (was pending) -> section 67.3 (da_ladder_trial.py results, _da_ladder_trial_results.json):
per-trial none/znorm/CORAL/OT x eeg/both/physio x LOSO/xsess. Confirms block: OT never beats z-norm;
gains smaller at trial; both edges eeg only at xsess (znorm 0.607); physio weakest.

## DOC MECHANICS
- prov.py = shared STAND-ALONE opening-paragraph builder (guide fully applied; NO cross-references
  verified programmatically in 68-73). Each append_section67_3/68/69/70/71/72/73.py opens with
  prov.opening+raw+preprocessing+windowing+features+baseline (Steps 1-5), then its own Step 6-7.
- ORDERING BUG FIXED: append_section70 first failed (KeyError 'eeg' - forgot the top-level windowing key
  B["block"][m][reg]); 71-73 appended out of order; fixed via truncate_from70.py (truncate at "71. " ->
  reappend 70,71,72,73). To revise a NON-last new section again: truncate at its heading then re-append
  the tail in order (same pattern).
- Result JSONs on disk: _stage1(_masked)_results.json, _stage2_block(_masked)_results.json,
  _stage2_trial_results.json, _stage3(_masked)_results.json, _appel_results.json, _perm_loto.json,
  _drift_symmetry.json, _da_ladder_trial_results.json, _baseline_eeg/physio_vectors.csv.

## DRIFT / DETREND STATUS (important for any re-run)
These stages used per-recording z-norm ONLY (removes offset/scale, NOT the within-session slope). No
explicit detrend. Design E,H,H,E,E,H,H,E + permutation nulls => drift does NOT inflate (only masks =>
numbers are a conservative floor). OFFERED but NOT run: a leak-free per-recording linear-detrend
robustness column for the 3 stages (would nudge numbers up, conclusions hold). The asymmetric-habituation
part (section 73) is a condition-by-time interaction a common detrend cannot remove.

## STILL OPEN / OFFERED (next chat)
1. Symmetric-detrend robustness column for sections 68/70/71 (per-recording linear detrend vs block
   position, then z-norm) - optional, conclusions already method-invariant.
2. Figures for 68-73 (currently table-only): e.g. block-vs-8s bar, Appel n-sweep curve, drift Easy/High
   lines. pip installed pypdf this chat (to read the Appel PDF).
3. The big-picture story is UNCHANGED by all of the above: tonic, low-dimensional, linear-within/
   nonlinear-across-tasks band-power signal; cross-subject ceiling ~0.64-0.66 block set by SIGNAL not
   method; z-norm is the one effective transfer lever (OT/CORAL/TJM/Appel-similarity add nothing);
   physio adds ~nothing (and only after masking, on top of EEG); n-back is the workhorse task.

# ============================================================================
# UPDATE 2026-07-09 (later) - detrend robustness + figures + block-8 check. Doc -> section 74.
# ============================================================================
Doc now through section 74 (134 tables, 135 images). Added since the last block:

- FIGURES for 68-73 (stage_figures.py -> _fig68_extratrees / _fig69_appel / _fig70_tjm /
  _fig71_maxsource / _fig72_masking / _fig73_drift .png), embedded via truncate_from68.py (truncate at
  "68. " -> reappend 68,69,70,71,72,73,73_3,74 with prov.img() added before each Interpretation).
- SECTION 73.3 (block-8 reversion) = block8_reversion.py -> _block8_reversion.json/.png;
  append_section73_3.py. USER'S CATCH: does the last Easy block (pos 8) revert toward block 1 and fake
  the section-73 asymmetry? ANSWER: the block-8 PLATEAU is REAL per-recording (alpha 62% of recs below
  the extrapolated Easy trend p=0.033; low-beta 66% p=0.002; theta none) - NOT just the group average -
  BUT it does NOT create the asymmetry: removing block 8 leaves it unchanged/larger (alpha +0.169->
  +0.192). So section 73 stands. It is a plateau (block8~=block5), not a full return to block 1.
- SECTION 74 (detrend robustness) = stage_harness now has STAGE_DETREND=1 (per-recording linear detrend
  vs block position, label-free, applied before z-norm; suffix() combines _masked/_detrend). Re-ran
  stage1/stage2-block/stage3 with detrend -> _stage1_detrend / _stage2_block_detrend / _stage3_detrend
  _results.json; append_section74.py. RESULT: leak-free detrend LIFTS cross-subject/session by
  +0.02..+0.04 (single alpha 0.602->0.633, nback alpha 0.771->0.844; z-norm EEG LOSO 0.639->0.676,
  xsess 0.700->0.731; ExtraTrees LOSO 0.643->0.684, LOTO 0.620->0.667), cross-task Zhou/TJM flat.
  EVERY ordering/conclusion preserved => the no-detrend numbers are a CONSERVATIVE floor. Within-subject
  detrend is transductively optimistic (global) - report cross-regime numbers as the clean ones.

NEW SCRIPTS: block8_reversion.py, stage_figures.py, append_section73_3.py, append_section74.py,
truncate_from68.py; stage_harness.py gained detrended()/suffix()/_detrend_recording() + STAGE_DETREND.
RESULT FILES: _block8_reversion.json/.png, _fig68..73*.png, _stage{1,3}_detrend_results.json,
_stage2_block_detrend_results.json.

BIG PICTURE UNCHANGED, now with robustness: tonic/low-dim/linear-within-nonlinear-across-tasks signal;
detrend confirms drift was masking (numbers a floor); block-8 plateau real but doesn't drive the
condition asymmetry; z-norm the one transfer lever; Extra-Trees the one nonlinear win (cross-task, now
0.62 raw / 0.67 detrended, permutation p=0.02). ALL of sections 67.3, 68-74 done + figured + verified
(no cross-references; stand-alone provenance via prov.py).

# ============================================================================
# UPDATE 2026-07-09 (later 2) - ONLINE/CAUSAL deployment sim = section 75. Doc -> section 75.
# ============================================================================
online_causal.py -> _online_causal_results.json/.png; append_section75.py. TRUE real-time sim: stream
each target recording in temporal order, normalize each incoming unit by a RUNNING mean/SD over ONLY
preceding units (expanding window, label-free, no future); first 2 units fall back to population scaler.
3 schemes: cold(population) / online(causal) / transductive(offline reference). block+trial, eeg+both,
LOSO+cross-session. RESULT: online sits BETWEEN cold and transductive, recovers ~60% of the adaptation
gain: block EEG LOSO cold .559->online .606->trans .639; xsess .586->.654->.700; trial online ~= trans
(.562 vs .570) but low abs (single-trial noise). Warm-up curve: first ~2-3 blocks near population floor
(no personal estimate yet), then rises to ~offline line. DEPLOYABLE HEADLINE: causal label-free monitor
~0.61 cross-subject / ~0.65 cross-session block-level after a few-block warm-up. This is the PI-proof
real-time number (vs the offline transductive one). Confirmed the block level = MEAN of the 8-s window
features per block (np.nanmean(X[m],axis=0)), NOT whole-block windows. Doc now section 75 (135 tables,
136 images). Reminder still open/offered earlier: none outstanding beyond this.

# ============================================================================
# UPDATE 2026-07-09 (later 3) - DIFFICULTY-CHANGE DETECTOR = section 76. Doc -> section 76.
# ============================================================================
User's idea: reframe online decoding as "detect WHEN difficulty changes, then read DIRECTION from
low-beta". Built (NEW files only, originals untouched): workload_trace.py (FIF pass, 24 n-back recs ->
_workload_traces.pkl: 3s/1s sliding fronto-central low-beta 13-20Hz + posterior alpha 8-13Hz Hilbert
power in dB vs rest, ~1Hz trace + block-boundary times w/ is_change flag). change_detect.py -> 
_change_detect_results.json/.png; append_section76.py. Detectors on L=-lowbeta (+combined -z(beta)-z(alpha)):
STEP (offline: Delta=mean_after20s - mean_before20s, peaks>theta; drift cancels) + CUSUM (online causal,
EWMA ref absorbs drift, ~3-4s latency). Ground truth per rec: 4 real E<->H changes (should fire) + 3
same-difficulty boundaries (specificity control).
RESULTS (pooled 24 recs): STEP hit 0.62(beta)/0.71(beta+alpha) vs SHUFFLED null 0.33 (~2x chance);
DIRECTION acc 0.91-0.93 (the strong result - low-beta sign reliably says harder/easier); CUSUM online
hit 0.39/0.52, dir 0.82-0.84, latency 3-4s; FA ~0.57/min; same-difficulty boundaries trigger ~0.35
(=chance null 0.33 -> detector responds to DIFFICULTY changes not block boundaries per se). SNR floor:
per-3s-window low-beta SD 1.07 dB vs 0.44 dB step -> detection capped, needs tens of s averaging; works
for n-back, would fail on chance-level tasks. Deployable design: hold label, watch low-beta+alpha stream
for an abrupt step, flag change within ~3-4s + state direction with high confidence. Doc now section 76
(136 tables, 137 images). CONFIRMED to user: no existing/original scripts touched all session - only NEW
files created; originals only imported/read; docx appended per standing workflow.

# ============================================================================
# UPDATE 2026-07-09 (later 4) - REST-DRIFT negative control = section 77. Doc -> section 77.
# ============================================================================
User asked: can we take the within-task drift from the REST baseline (causally) instead of peeking at
future? rest_drift.py (NEW) -> _rest_drift.json/.png; append_section77.py. Per task, 3s/1s sliding
fronto-central low-beta + posterior alpha power during the ~30s rest, centred on each rest's own mean,
per-recording linear slope (dB/s), Wilcoxon vs 0. RESULT: LOW-BETA (the detector's signal) does NOT
drift reliably at rest in ANY task (all p>=0.23; sign flips - rotation negative). ALPHA nominal-sig only
in color (p=0.031) but fails 8-comparison correction (~0.25) and is a rest relaxation effect, not the
task drift. CONCLUSION: drift can't be taken from rest (it's TASK-INDUCED habituation, absent at rest;
rest too short/early to characterise the 11-min task trajectory). The causal handle IS the CUSUM's
slowly-adapting reference estimated from the task stream itself (no future, no rest model) - so section
75/76's causal design is justified. AUDIT DONE: sections 67.3 + 68-77 cover every computed-this-session
analysis; all other result files on disk belong to already-documented earlier sections. Doc now section
77 (137 tables, 138 images). NEW files this sub-task: rest_drift.py, append_section77.py (originals
untouched, as always).

# UPDATE 2026-07-09 (later 5) - section 76 figure remade + DECODING timeline added.
Fig 76.1 was uninterpretable (raw noisy 1Hz low-beta). Rebuilt to 4 panels: (1) low-beta level with
Easy/High block SHADING + 15s moving-average + detections; (2) detector statistic D(t)=mean(next20s)-
mean(prev20s) with threshold; (3) THE DECODING - running difficulty label reconstructed from detections
(anchor at known first block, High on 'harder'/Easy on 'easier', hold between) vs true step, shaded=wrong;
(4) ROC. NEW metric timeline %-time-correct (change_detect.py: true_state/decode_timeline/timeline_acc):
beta+alpha step 0.64 / CUSUM 0.79 vs always-Easy baseline 0.50. KEY: online CUSUM decodes timeline BEST
(0.79 > step 0.64) - persistence rewards reliable (few false-flip) detections over raw sensitivity.
Numbers/detector unchanged; only viz + the timeline output added. Also fixed section 77 fig (nback panel
was clipped to the shortest ~20.6s rest -> nan-aware mean extends to where >=half recordings have data).
Doc still section 77 (137 tables, 138 images). Files: change_detect.py, append_section76.py, rest_drift.py
edited (all mine); originals untouched.

# ============================================================================
# UPDATE 2026-07-10 - section 78 BEHAVIOURAL disengagement test. Doc -> section 78.
# ============================================================================
Q: is the later-HARD-block neural habituation (low-beta/alpha rising = load looking lower, section 73)
due to DISENGAGEMENT (trying less at the end)? beh_block_analysis.py (NEW, reads n-back .xlsx behaviour
logs) -> _beh_block.csv + _beh_block_stats.json; append_section78.py. Per-recording per-block overall
acc / target hit-rate / mean RT(hits) / miss-rate; disengagement test = per-recording Spearman(hard-block
order vs metric) + Wilcoxon across recs (WITHIN-recording, not averaged out) + early(1-2) vs late(3-4).
RESULT (High blocks): acc 0.931->0.935 (ns), hit 0.818->0.789 (ns), RT 0.723->0.687 s (ns, FASTER not
slower), miss ns => NO group-level disengagement (RT wrong direction; head-room exists, hit~0.80 not
ceiling). HETEROGENEOUS not flat: hit drops late 12/24, RT slower late 8/24, FULL disengagement signature
(hit down & RT up) only 5/24 (007b,008b,012a,013a,013b). Only sig time effect = Easy(0-back) RT slowing
0.508->0.541 s p=0.002 with perfect acc = benign time-on-task on trivial cond. KEY: neural drift is
CONSISTENT across ~all subjects while behaviour is split ~50/50 & ns => neural habituation DECOUPLED from
behaviour = EFFICIENT adaptation (same performance, lower neural cost), NOT effort withdrawal; a minority
(5) show slippage. Extends sections 23/73. NEXT (offered, not run): correlate per-rec NEURAL drift slope
vs BEHAVIOURAL slope. Doc now section 78 (139 tables, 138 images).

OPEN CAVEAT (section 76, NOT yet edited): user realized the change-detector timeline/direction results
(64/79% timeline, 91% direction) are CONFOUNDED by the design - decoded label is anchored at the TRUE
first block (leakage) and directions strictly ALTERNATE (E,H,H,E,E,H,H,E), so those two numbers lean on
structure not neural decoding. The only clean metric is the change-detection ROC (real 0.71 vs shuffled
null 0.33). Discussed combining with the SVM level + a sticky 2-state HMM to fix it (level gives class,
persistence smooths, no anchor/alternation) BUT concluded it's inherently a BLOCK-design method - would
fail on random per-trial difficulty (tonic signal too slow; single-trial ~chance; sticky prior invalid).
NOT built. DECISION PENDING: whether to add the confound caveat/retraction to section 76 or leave it.

# RESOLVED 2026-07-10: the section-76 confound caveat was ADDED as subsection 76.3 (anchor +
# alternating-design inflate the timeline/direction; ROC 0.71 vs 0.33 null is the only clean metric;
# timeline/direction demoted to illustrative). Doc through section 78 (139 tables, 138 images).

# ============================================================================
# UPDATE 2026-07-10 (2) - section 79 NEURAL-vs-BEHAVIOUR per-recording correlation. Doc -> section 79.
# ============================================================================
The confirmatory test section 78 named. neural_beh_corr.py (NEW, reads frozen nback EEG feature CSVs +
_beh_block.csv) -> _neural_beh_corr.json/.csv; append_section79.py (super-detailed opening paragraph:
both data sources, EEG preprocessing, the 2 features low-beta FC1/FCz/FC2/C1/Cz/C2 13-20Hz + posterior
alpha Pz/P3/P4/POz/Oz/O1/O2 8-13Hz dB-vs-rest, block-averaged, the deltas, all stats). Per recording:
neural habituation dBeta/dAlpha = low-beta/alpha(late hard) - (early hard) [+=habituation, power rose];
behaviour dHit/dRT. Early hard = blocks 2,3; last-two = 6,7; last-one = 7. Bad behaviour = ACCURACY DROP
(RT-agnostic; user's refinement: slow+inaccurate also bad, not only fast+careless); RT used to type it.
RESULT (n=24 Spearman): ONLY hint = alpha habituation vs accuracy r=-0.34(last2,p=0.10)/-0.38(last1,
p=0.07) - weak, NS, alpha-specific; low-beta weaker NS; NEURAL vs RT ~0 (signed AND |dRT|) = no
fast-careless signature. Accuracy-drop 12/24 (7 fast/careless, 5 slow/disengaged); their alpha
habituation median +0.69 vs +0.21 (p=0.14 NS). HETEROGENEOUS: nback_012a (dAlpha+2.58, hit-0.31, slower)
& 008b look genuinely disengaged, but 003a (dAlpha+2.05, hit-0.06, faster) habituates with performance
intact -> keeps r weak. VERDICT: neural habituation mostly DECOUPLED = efficient adaptation; weak NS
alpha-accuracy hint; a flagged minority (~2-5 recs) genuinely disengaged, inspect per-subject. Concern
valid for a few subjects not the group, and it's alpha-linked ACCURACY not the fast RT pattern. Extends
sections 23/73/78. Doc now section 79 (142 tables, 138 images).

# ============================================================================
# BIG UPDATE 2026-07-10 - WINDOW-SIZE SWEEP (in progress) + MAJOR GSR CHANNEL BUG. READ FIRST.
# Doc is through section 79 (142 tables, 138 images). Sections 76.3/77/78/79 added this session.
# ============================================================================

## SESSION SUMMARY (documented in the doc THIS session, all DONE):
- 76.3 CAVEAT: the change-detector timeline(64/79%)/direction(91%) numbers are DESIGN-INFLATED (true-
  first-block anchor = leakage + strictly-alternating E,H,H,E,E,H,H,E directions). Only clean metric =
  change-detection ROC 0.71 vs shuffled null 0.33. (change_detect.py, append_section76.py)
- 77 REST-DRIFT control (rest_drift.py): low-beta/alpha do NOT drift reliably at rest (all p>=0.23); the
  drift is task-induced habituation, cannot be taken from rest; causal handle = CUSUM adaptive reference.
- 78 BEHAVIOURAL DISENGAGEMENT (beh_block_analysis.py -> _beh_block.csv/_beh_block_stats.json): per nback
  block accuracy+RT; later HIGH blocks NOT worse (acc 0.931->0.935 ns, RT 0.723->0.687 ns FASTER); within-
  recording (not averaged out); heterogeneous, 5/24 full disengagement signature. Neural drift consistent
  but behaviour split ~50/50 ns => decoupled = efficient adaptation, not disengagement.
- 79 NEURAL-vs-BEHAVIOUR per-recording (neural_beh_corr.py -> _neural_beh_corr.json/.csv): dNeural(late
  hard minus early hard) vs dHit/dRT. Only hint = alpha-habituation vs accuracy r=-0.34/-0.38 (p=0.10/0.07)
  NS; no RT link (fast OR slow, absdRT~0). 12/24 acc drop (7 fast-careless, 5 slow). Mostly decoupled;
  flagged minority (012a,008b disengaged; 003a habituates but performs). Super-detailed opening paragraph.

## ========== WINDOW-SIZE SWEEP EXPERIMENT (IN PROGRESS - RESUME HERE) ==========
GOAL: optimal feature-extraction WINDOW SIZE under a strict REAL-TIME/CAUSAL rule (NO future peeking).
User-confirmed spec:
- 7 sizes: 2,4,8,15,30,60 s, whole-block. GENUINE single-window extraction (NOT averaging of 8s windows;
  Welch internal sub-segmenting is fine, that is not "averaging samples").
- 4 feature sets: eeg(191) / eog(5) / physio-no-eog(17) / full(213).
- NORMALIZATION = causal running z-norm on the TEST recording only (running mean/SD over PRECEDING windows,
  cold-start=raw; the section-75 online scheme). TRAIN recs = full offline per-recording z-norm. Fixed
  linear SVM. NO drift-detrend (peeks), NO transductive z-norm (peeks) - both BANNED. Balanced acc.
- 7 REGIMES (each many aggregation levels; user exact spec):
  a within-recording CAUSAL SPLIT (train first-half-time blocks -> test later blocks). per-rec/task/overall.
  2 cross-session (both directions avg). per-subject/per-task/overall.
  3 pairwise 1-rec->1-rec: FULL 96x96 matrix; avg-as-train; avg-as-test; per-task where BOTH recs same task;
    per-task both-ses-a; per-task both-ses-b; overall diff-subject.
  4 LOSO (SAME-task, cross-subject) x3 regimes {ses-a only / ses-b only / all-both-sessions-omitting-the-
    left-out-subject other session}. per-regime; per-left-out-rec; per-task; overall (each regime).
  5 LOTO-cross (test=1 rec of task T; train=all recs of OTHER tasks) x3 regimes {ses-a/ses-b/all-omit-task-T}.
    per-regime; per-left-out-task; overall.
  6 LOTO-within-subject-same-session (train=same subj other tasks same session). per-task x session;
    per-subject x session; per-session; overall.
  7 cross-subject AND cross-task (train = NOT same task AND NOT same subject). per-rec/subj/task/session/overall.
- ALSO agreed: offline-reference row (transductive z-norm) + permutation spot-check + chance 0.50 + n-per-
  cell/low-n flags + headline accuracy-vs-window curves + Excel workbook + doc heatmaps. NOT built yet.

STATUS:
- PHASE 1 EXTRACTION = DONE. window_sweep_extract.py -> _winsweep/{label}_{size}.csv (672 files = 96 x 7).
  219 cols = 6 meta(subject,session,task,block,y,t_start) + 191 EEG + 22 physio. Reuses extract_eeg_25062026
  .extract_eeg_features_for_trials + extract_physio_25062026 (nk once + slice), dB vs rest, blocks tiled with
  non-overlapping windows, whole-block=1 win/block. RESUMABLE. Values sane (HRV_RMSSD 3->16 dB as W grows).
- PHASE 2 DECODE HARNESS = BUILT + VALIDATED, NOT RUN on full data. window_sweep_decode.py: all 7 regimes,
  causal norm (zfull train / zcausal test), LinearSVC, balanced acc. Loads _winsweep_physio_mask.json and
  blanks masked physio cols. Validated (within/xsession clean, sensible per-rec). _winsweep_results/ CLEARED.
  Saves per (size,subset).json, resumable.
- PHASE 4 FULL DECODE = PENDING. Run: python window_sweep_decode.py. Est ~1-2h (pairwise 96x96 is the big
  one). BUT resolve the GSR-channel decision FIRST (below).
- PHASE 5 REPORT = PENDING. Excel workbook (matrices/heatmaps) + doc summary curves + tables.

## ========== MAJOR DATA-QUALITY DISCOVERY - GSR CHANNEL SELECTION BUG (RESOLVE BEFORE PHYSIO DECODE) ==========
gsr_ecg_channel_audit.py -> _gsr_ecg_audit.json + _audit_sub-*.png. Audited BOTH raw EDF channels
(GSR1/GSR2, ECG1/ECG2); a metric is CORRUPT only if BOTH channels bad:
- ONLY sub-003 ses-b is genuinely GSR-corrupt (BOTH channels dead = no-battery, matches the user hardware
  log). The section-50 automated mask MISSED it.
- EVERY OTHER section-50 "GSR-corrupt" rec (004b,001a,002b,007a...) is SALVAGEABLE: GSR1 is a CLEAN textbook
  GSR (smooth tonic + SCRs), GSR2 is noise - but the preprocessing SELECTOR PICKED GSR2 (noise) and threw
  away GSR1. Confirmed by eye (_audit_sub-004_ses-b.png: GSR1 beautiful, GSR2 noise).
- NO genuine ECG corruption anywhere: ECG1 AND ECG2 both give plausible HR (51-94 bpm) in every checked rec,
  incl. the "reversed" sub-008 (polarity-invariant for HR/HRV = benign) and section-50-flagged sub-007.
- SYSTEMATIC SELECTOR BUG: GSR2 (noise) preferred over GSR1 (signal) in all 10 checked recs (nk-SCR-count
  metric likely rewards noise false peaks). => features_physio_25062026 GSR is largely from the WRONG
  channel -> quietly affects sections 50/53/72 and ALL physio results.
- CORRECTED MASK = ONLY sub-003 ses-b GSR (colors_03b,nback_03b,rotation_03b,switch_03b); NO ECG masking.
  _winsweep_physio_mask.json ALREADY OVERWRITTEN with this corrected minimal mask (was the wrong section-50 map).

PENDING USER DECISION (asked, not answered) - scope of the GSR fix:
  (1) FIX PROPERLY for the sweep: re-select GSR by smoothness (use GSR1), re-extract physio GSR from the raw
      EDF, mask only 003b. RECOMMENDED. The physio window-sweep currently used the FIF GSR2; must switch to
      GSR1. EEG extraction unaffected/reusable.
  (2) proceed as-is (GSR2 noise) + note limitation.
  (3) study-wide selector fix (re-do physio channel selection; re-examine sections 50/53/72).
  Recommended 1+3. Also asked whether to write the GSR1/GSR2 discovery as its OWN doc section (YES, a data-
  integrity finding) - NOT yet written. Next chat: write it (numbers in _gsr_ecg_audit.json + the two
  _audit_sub-003_ses-b.png / _audit_sub-004_ses-b.png plots).

## NEW SCRIPTS THIS SESSION (all NEW, originals untouched): change_detect.py, cusum_per_recording.py,
rest_drift.py, beh_block_analysis.py, neural_beh_corr.py, workload_trace.py, window_sweep_extract.py,
window_sweep_decode.py, gsr_ecg_channel_audit.py, append_section76/77/78/79.py, prov.py.

## IMMEDIATE NEXT STEPS (in order):
1. Decide GSR scope (1/2/3). If (1): make the physio sweep use GSR1 (re-extract physio from raw EDF GSR1,
   or splice GSR1 into the FIF before extract).
2. Write the GSR-channel-bug discovery as a new doc section (provenance paragraph; embed
   _audit_sub-003_ses-b.png + _audit_sub-004_ses-b.png; numbers in _gsr_ecg_audit.json).
3. Run PHASE 4 full decode (window_sweep_decode.py) + add offline-reference + permutation.
4. PHASE 5 report: Excel workbook + doc curves/heatmaps/tables; document as a big new section.

# UPDATE 2026-07-10 (final) - FIXED per-recording GSR/ECG channel detector (COPY, originals untouched).
# The per-session audit was WRONG (subjects moved between tasks -> sensors can disconnect mid-session);
# redone PER RECORDING with a FIXED detector.
- preprocessing_chanfix_25062026.py = COPY of preprocessing_25062026.py with the DETECTOR FIXED (do NOT
  touch the original). THE OLD BUG: _nk_gsr_quality scored n_SCR_peaks + tanh(std) -> a NOISY channel makes
  MORE spurious SCR peaks -> beat the clean channel -> noisy GSR2 wrongly kept over clean GSR1. FIXED
  _nk_gsr_quality = SMOOTHNESS: autocorrelation at 5 s lag minus 2*clip_fraction (real GSR ac5s ~0.85-0.95;
  railing/dead noise ~-0.2..0.34). GSR_USABLE_THRESH=0.60. FIXED _nk_ecg_quality = plausible/regular HR
  (>=5 beats, median HR 40-180 bpm, score=1-RR_CV; POLARITY-INVARIANT so a reversed ECG with good HR is
  FINE). ECG_USABLE_THRESH=0.0. Validated: sub-003b BOTH GSR bad (ac5s -0.20/-0.18) -> corrupt; sub-004b
  GSR1 0.953 kept over GSR2 0.229.
- channel_audit_allrec.py = per-recording audit of ALL 96 raw EDFs using the fixed detector -> 
  _channel_audit_allrec.json (per rec: gsr1/gsr2/ecg1/ecg2 scores, gsr_best/ecg_best channel, gsr_corrupt/
  ecg_corrupt = both-channels-bad) + _channel_corrupt_mask.json (the CORRECT physio mask = only truly-
  corrupt recordings). RUNNING in background at handoff (task b115bc2jh, ~16 min, 96 raw EDFs); prints
  per-rec + a summary (# truly corrupt, # where GSR1 chosen - old pipeline mostly chose GSR2).
- NEXT CHAT USE THESE: (1) mask = _channel_corrupt_mask.json (replaces the section-50 map AND my earlier
  hand-made 003b-only mask). (2) per-recording CORRECT channel = _channel_audit_allrec.json gsr_best/
  ecg_best -> re-extract the window-sweep physio (and ideally the whole physio pipeline) from the CORRECT
  channel, not the FIF's wrongly-selected one. window_sweep_decode.py currently loads _winsweep_physio_mask
  .json; point it at _channel_corrupt_mask.json (or copy over) once the audit finishes.
- Raw EDF path: Desktop\thesis\Anaysis\Data_CogLoad\Subjects\bids_edf\sub-*\ses-*\eeg\*task-*_eeg.edf
  (ECG1,ECG2,GSR1,GSR2,Respiration @1200Hz). label() maps color->'colors', 2-digit subj.

# CAVEAT 2026-07-10: channel_audit_allrec.py RAN (100 raw recs, incl subj006+extras beyond the 96).
# ROBUST: GSR1 is the correct channel (chosen 99/100; old pipeline chose GSR2=wrong) -> USE GSR1. ECG
# 0/100 corrupt -> NO ECG masking. BUT the GSR-corrupt COUNT (38/100 in _channel_corrupt_mask.json) is
# OVER-FLAGGED / NOT trustworthy: the 5s-lag-autocorr threshold 0.60 penalizes genuinely-good PHASIC-
# active GSR (frequent SCRs -> lower long-lag autocorr than a purely tonic channel). sub-003b (both dead)
# is genuinely corrupt; many of the other 37 are likely FALSE POSITIVES. NEXT CHAT: eyeball the flagged
# GSR1 traces + tune the threshold (or add a low-freq-power / SCR-structure test) BEFORE using the mask.
# The channel SELECTION (gsr_best in _channel_audit_allrec.json) is fine to use now; the corrupt MASK is not.


# ============================================================================
# BIG UPDATE 2026-07-10 - GSR/ECG CHANNEL-SELECTION FIX (read this for channel integrity)
# ============================================================================

## What was wrong
The channel selector in preprocessing_25062026.py picked the WRONG physio channel:
- `_nk_gsr_quality` scored by SCR-peak COUNT + tanh(std) -> rewarded NOISE, so it kept the dead/noisy
  GSR2 over the real GSR1. Confirmed in the preprocessed FIFs: GSR2 in 92/96, GSR1 only 4/96.
- `_nk_ecg_quality` scored by nk.ecg_quality (mean) which SATURATES (both leads detect the same beats)
  -> essentially a coin-flip between ECG1/ECG2 (ECG2 in 72/96).
Because the FIFs keep only ONE physio channel (the other is dropped), the window-sweep physio + the
features_physio_25062026 set were extracted from the WRONG channel for most recordings.

## The validated metric-based detector (channel_quality_v2.py; also INLINED into preprocessing_10072026)
- GSR: score = onset-trimmed (drop first 45 s) 5 s-lag AUTOCORRELATION, GATED by a physiological
  amplitude BAND. Real SCL ~1-20 microsiemens (1e-6..2e-5 S). Status per channel:
    ok          = in band [1e-7,1e-3] S AND smooth (autocorr >= 0.20)
    rescale     = smooth but OUT of band = recoverable multiplicative GAIN error (keep + rescale)
    dead        = below 5e-9 S (ADC floor / disconnected)
    oscillatory = not smooth (e.g. sub-003b no-battery oscillation)
  A dead/oscillatory channel scores -inf and is never selected. gsr_quality() returns the autocorr for
  ok/rescale else -inf; select keeps the higher-scoring channel (-> GSR1 in 96/96).
- ECG: score = ISOELECTRIC-baseline R-peak SNR = median|R| / median(std of the mid-diastole segment
  [35-60% of each RR] BETWEEN beats). (A whole-signal MAD noise is contaminated by T/R-wave size and
  mis-ranked one session; the between-beats noise is bias-free.) choose_ecg() keeps ECG1 unless ECG2 is
  >10% cleaner (dead-even ties -> ECG1). -> ECG1 in 92/96 (ECG2 only sub-002 ses-a, genuinely cleaner).

## Per-recording audit result (channel_audit_v2.py -> _channel_audit_v2.json, 96-rec analysis set)
- GSR1 selected 96/96 (switch_01a fixed: old kept the 1e-9 S noise GSR2). ECG1 selected 92/96.
- GSR CORRUPT (mask, both channels unusable) = 4: colors_03b, nback_03b, rotation_03b, switch_03b
  (sub-003 ses-b, "no battery" -> oscillatory). -> _channel_corrupt_mask_v2.json.
- GSR RESCALE (salvage a gain error) = 7 -> _channel_gsr_rescale_v2.json:
    sub-004b x4 (colors/nback/rotation/switch_04b): real SCR shape at ~2e-2 S -> DOWN-scale x~1.1e-4.
    sub-012a x3 (colors/nback/rotation_12a): real low-amplitude GSR ~1e-8 S (thousands of distinct
       levels, autocorr 0.79-0.95 = NOT quantization noise) -> UP-scale x3.06/x16.96/x6.26.
    Gain = (subject-own median 'ok' range) / (this range). Apply at the SIGNAL level in re-extraction.
- ECG CORRUPT = 0 (every recording yields a plausible HR on at least one lead).
- 100 raw EDFs = 96 analysis set + sub-006 (ses-a only, 4 recs, excluded). Audit tags in_analysis_set.

## New files (all in PycharmProjects/off_line_model)
- preprocessing_10072026.py  = the CURRENT preprocessing (copy of 25062026; ONLY selection changed;
  standalone/inlined; output -> batch_preprocessed_data_10072026; NOT yet run).
- channel_quality_v2.py = the detector module (used by the diagnostic scripts below; NOT by the main
  pipeline scripts, which inline it). channel_audit_v2.py = per-rec audit -> the 3 JSONs above.
- Diagnostic plots (per raw recording unless noted):
    _channel_plots/ (v1 before) and _channel_plots_v2/ (v2 after) - GSR1/GSR2/ECG1/ECG2 + chosen.
    _ecg_compare/ - ECG1 vs ECG2, 10% edges trimmed, shared y, + 8 s zoom.
    _chosen_vs_discarded/ - chosen vs discarded: GSR 2-min window + ECG 2-s neurokit-cleaned window,
       y-axis IDENTICAL within modality (GSR1=GSR2, ECG1=ECG2). (chosen_vs_discarded_plots.py, standalone)
    _gsr012_upscale.png (gsr012a_upscale.py) - sub-012a is real low-amp GSR.
    _ecg_lead_recheck.png (ecg_lead_recheck.py) - isoelectric-SNR ECG re-examination.

## NEXT STEPS (physio from the CORRECT channel, then decode)  [all four 10072026 scripts EXIST + are standalone]
1. RUN preprocessing_10072026.py (RUN_MODE='batch') on all raw EDFs -> batch_preprocessed_data_10072026
   (ICA is slow, ~minutes/recording; run in background). FIFs then carry GSR1 + the correct ECG lead.
   [STATUS 2026-07-10: launched in background; smoke-tested OK - switch_01a FIF carries GSR1 + ECG1 + EOG.]
2. RUN extract_eeg_10072026.py -> features_eeg_10072026 and extract_physio_10072026.py ->
   features_physio_10072026. extract_physio_10072026 ALREADY applies the 7 rescale gains (multiplies the
   GSR signal) and blanks the 4 corrupt recordings' gsr_* columns (reads _channel_gsr_rescale_v2.json +
   _channel_corrupt_mask_v2.json) - nothing extra to wire.
3. RUN generalization_10072026.py (standalone; reads features_*_10072026) for the 4 regimes; compare to
   the pre-fix numbers (KEY NUMBERS block above). Optionally re-run the window-sweep physio
   (window_sweep_extract.py) + causal decode (window_sweep_decode.py) on the corrected mask too.
4. Document: analysis_summary.docx section 80 (channel-integrity/selection) is written; extend with the
   post-re-extraction decode numbers once available.


# ============================================================================
# OVERNIGHT AUTONOMOUS RUN launched 2026-07-10 ~21:00 (read this first on resume)
# ============================================================================
Three background processes were running when the user went to sleep:
  1. extract_eeg_10072026.py    -> features_eeg_10072026   (8s EEG features)
  2. window_sweep_extract_10072026.py -> _winsweep_10072026 (672 CSVs; corrected channels + GSR
     rescale/mask; the rescale scales BOTH task and rest-baseline GSR - baseline-scaling bug is FIXED
     in extract_physio_10072026 AND window_sweep_extract_10072026).
  3. run_overnight_10072026.py  (ORCHESTRATOR) -> logs in _overnight_10072026/.

Orchestrator chain (each stage is a subprocess; robust to individual failures):
  Stage 1: wait until features_eeg_10072026 + features_physio_10072026 have 96 CSVs each ->
           run generalization_10072026.py  (4-regime headline; stdout -> _overnight_10072026/generalization.out)
  Stage 2: wait until _winsweep_10072026 has 672 CSVs ->
           run window_sweep_decode_10072026.py  (7 sizes x 4 feature sets x 7 regimes, CAUSAL/no-peeking;
           resumable; results -> _winsweep_results_10072026/{size}_{subset}.json)
  Stage 3: run window_sweep_report_10072026.py -> _winsweep_report_10072026.xlsx (overall acc vs window
           x feature set per regime, per-task, loso/loto sub-regimes, 96x96 pairwise summary) +
           _winsweep_report_10072026/ PNGs (accuracy_vs_window.png, pairwise_*.png) + doc SECTION 81.
  Then writes _overnight_10072026/DONE.marker and logs "ALL DONE".

ON RESUME (morning): read _overnight_10072026/log.txt and check for DONE.marker.
  - If DONE: review _overnight_10072026/generalization.out (headline), _winsweep_report_10072026.xlsx,
    and doc section 81. Report the corrected-channel numbers vs the pre-fix baseline (physio LOSO
    ~0.505 masked / EEG ~0.551 / both ~0.576 pre-fix).
  - If NOT done: check log.txt for which stage; the decode is resumable (re-run window_sweep_decode_10072026.py);
    the report can be re-run any time (window_sweep_report_10072026.py) from whatever results exist.
  - Feature sets = {eeg, physio(no eog), eog, full}; sizes = {w2,w4,w8,w15,w30,w60,wblock}.
Pipeline scripts current list is at the top of analysis_summary.docx and in the FINAL 4 PIPELINE SCRIPTS block above.


# ############################################################################
# SESSION 2026-07-10 -> 12  (channel fix + 10072026 pipeline + window-sweep report + PI deck)
# READ THIS BLOCK FIRST ON RESUME - it is the most current state and supersedes earlier blocks.
# ############################################################################

## 0. WHERE THINGS STAND (one paragraph)
The GSR/ECG channel-selection bug is FIXED and the WHOLE pipeline was re-run end-to-end on the corrected
channels. There are now four STANDALONE "10072026" main scripts, corrected preprocessed data + features,
a completed 7-regime causal window-size sweep with an Excel report + doc sections 80-88, pairwise
sub-matrix figures in two colour conventions, and a finished PowerPoint for the PI. Nothing is mid-flight.

## 1. THE CHANNEL-INTEGRITY FIX (data quality)
Problem found: the old channel selector scored GSR by SCR-peak COUNT (rewards noise) and ECG by a
saturating quality index, so it kept the NOISE sensor: preprocessed FIFs had GSR2 in 92/96 and ECG2 in
72/96. GSR2 is a dead ~1e-9 S channel; GSR1 is the real ~1e-6 S signal.
NEW detector = channel_quality_v2.py (a diagnostic module; the main scripts INLINE it, see rule below):
  - GSR: usable iff amplitude range in a physiological BAND [1e-7, 1e-3] S AND onset-trimmed (drop first
    45 s) 5 s-lag autocorrelation >= 0.20. Below 5e-9 S = 'dead'. Smooth but out-of-band (either too big
    OR too small) = 'rescale' (a recoverable GAIN error). Not smooth = 'oscillatory'. Pick the higher score.
  - ECG: isoelectric-baseline R-peak SNR (R height / std of the mid-diastole segment BETWEEN beats).
    choose_ecg() keeps ECG1 unless ECG2 is >10% cleaner (ECG_TIE_MARGIN=0.10) so dead-even ties -> ECG1.
Audit = channel_audit_v2.py -> _channel_audit_v2.json + _channel_corrupt_mask_v2.json (4 CORRUPT: the
sub-003 ses-b family = no-battery oscillation) + _channel_gsr_rescale_v2.json (7 RESCALE: sub-004b x4
DOWN ~x1.1e-4 = impossible 2e-2 S railing but real shape; sub-012a x3 UP x3.06/x16.96/x6.26 = real
low-amplitude GSR, thousands of distinct levels). RESULT: GSR1 kept 96/96; ECG1 92/96 (ECG2 only sub-002
ses-a, genuinely cleaner). ONLY sub-006 (ses-a only, 4 recs) is excluded from the 96-rec analysis set.
Diagnostic plots: _channel_plots/ (v1 before) + _channel_plots_v2/ (after) + _ecg_compare/ (ECG1 vs ECG2)
+ _chosen_vs_discarded/ (2-min GSR + 2-s cleaned ECG, identical y within modality) + _gsr012_upscale.png
+ _ecg_lead_recheck.png. Generators: channel_plots_v2.py, ecg_compare_plots.py, chosen_vs_discarded_plots.py.

## 2. THE FOUR STANDALONE MAIN SCRIPTS (**USER RULE: the 4 main scripts must import NO other project
##    script - inline what they need. Diagnostics may import channel_quality_v2.**)
- preprocessing_10072026.py  = copy of preprocessing_25062026.py, the ONLY change is GSR/ECG channel
  selection (the v2 metrics are INLINED so it is standalone). Output -> batch_preprocessed_data_10072026.
- extract_eeg_10072026.py    = reads batch_preprocessed_data_10072026 -> features_eeg_10072026 (191 EEG).
- extract_physio_10072026.py = reads batch_preprocessed_data_10072026 -> features_physio_10072026 (22).
  Applies the 7 GSR rescale gains AT THE SIGNAL LEVEL and blanks the 4 corrupt gsr_* columns (reads the
  two v2 JSONs). **BASELINE-SCALING FIX (important): the GSR gain error is per-SESSION, so the rescale
  multiplies BOTH the task GSR and the rest-baseline GSR (compute_baseline_physio_features takes a
  gsr_gain arg) - otherwise baseline-correction is inconsistent.** The same fix is in window_sweep_extract_10072026.py.
- generalization_10072026.py = STANDALONE (the within_subject_blockcv block-CV engine is INLINED); reads
  features_eeg_10072026 + features_physio_10072026; 4 regimes x {eeg,physio,both}.
These four are now listed at the TOP of analysis_summary.docx and in the FINAL 4 PIPELINE SCRIPTS block.
Run order: preprocessing_10072026 -> extract_eeg_10072026 + extract_physio_10072026 -> generalization_10072026.
STATUS: all RUN. batch_preprocessed_data_10072026 = 96 FIFs (GSR1 96/96, ECG1 92/ECG2 4, 0 errors);
features_eeg_10072026 + features_physio_10072026 = 96 csv each (rescale/mask applied, baseline-scaled).

## 3. CORRECTED-CHANNEL DECODE HEADLINE (generalization_10072026, 8 s, full set, block level)
within 0.552 (n-back 0.672, colour 0.591, switch 0.501, rotation 0.444); LOSO 0.587/0.581 (lin/rbf);
LOTO 0.532/0.527; cross-session 0.567/0.510. ~Steady-to-slightly-up vs the pre-fix numbers - the win is
that physiology is now the REAL channel, not a noise artifact.

## 4. THE 7-REGIME CAUSAL WINDOW-SIZE SWEEP (the big report) - DONE
- window_sweep_extract_10072026.py -> _winsweep_10072026 (672 CSVs = 96 recs x 7 sizes; corrected
  channels + rescale/mask + baseline-scaling). Sizes: w2 w4 w8 w15 w30 w60 wblock.
- window_sweep_decode_10072026.py (WIN=_winsweep_10072026, OUTD=_winsweep_results_10072026, mask =
  _channel_corrupt_mask_v2.json): 7 sizes x 4 feature sets {eeg,physio,eog,full} x 7 regimes {within,
  xsession, pairwise(96x96), loso(3 subregimes a/b/all), loto_cross(3), loto_within, xsubj_xtask}. CAUSAL
  (running z-score over PRECEDING windows only; WARM=2; train recs = full offline z). 28/28 result JSONs DONE.
- run_overnight_10072026.py (orchestrator) ran generalization -> decode -> report unattended; logs in
  _overnight_10072026/ (log.txt, *.out, DONE.marker). It waits on file counts then runs each stage.
- window_sweep_report_10072026.py -> _winsweep_report_10072026.xlsx + _winsweep_report_10072026/ PNGs
  (accuracy_vs_window.png, pairwise_w8_full[/eeg][_redhigh].png) + doc SECTION 81.
- winsweep_excel_10072026.py -> the RICHER workbook: fixed per-task sheets, the FULL 96x96 pairwise
  matrices with real numbers (pw_matrix_w2..wblock_full + pw_matrix_w8_eeg), pairwise_avg_as_TRAIN/TEST,
  and pairwise_vs_loso.
KEY NUMBERS (overall balanced acc, FULL set): best window per regime = within w30 0.631, xsession w60
0.663, loso wblock 0.585, loto_cross ~chance (best w4 0.538), loto_within w60 0.544, xsubj_xtask ~chance,
pairwise w60 0.529. 8 s is NOT the optimum. Physiology only helps at >=30 s. Cross-task is at chance at
EVERY window. Pairwise vs LOSO (cross-subject, 8 s, full): n-back pairwise 0.603 vs LOSO 0.654; colour
0.511/0.535; rotation 0.522/0.543; switch 0.515/0.504. n-back transfers best everywhere.

## 5. PAIRWISE SUB-MATRICES + COLOUR CONVENTIONS
pairwise_submatrices_10072026.py carves the w8-full 96x96 matrix (NO averaging, individual recordings,
subject+session ticks) into 11 figures: cross-session (24x24 per task, only the a->b & b->a quadrants);
cross-subject ses-a/ses-b/both (diff-subject cells); cross-task by TRAIN task and by TEST task, each for
ses-a/ses-b/both (all subject pairs); and within-recording BARS. Slice means per task (w8 full): within
0.62/0.66/0.49/0.60 (colour/nback/rotation/switch), cross-session/cross-subject ~0.60 for n-back and
~chance for the rest, cross-task ~chance for all.
COLOUR RULE (decided with the user): the scale COVERS THE FULL DATA RANGE so nothing is clipped
(pairwise cells span 0.16-0.86) -> TwoSlopeNorm(vmin=0.15, vcenter=0.50, vmax=0.90), DIVERGING, WHITE =
0.50 chance. TWO conventions: decoding = BLUE high (default, folder _pairwise_submatrices_10072026 and
un-suffixed big-matrix PNGs); fMRI = RED high (the user's lab convention; folder
_pairwise_submatrices_10072026_redhigh and *_redhigh PNGs). Toggle with env var PW_REDHIGH=1 (works on
pairwise_submatrices_10072026.py AND regenerate_pairwise_heatmaps_10072026.py). The big matrix generator
(window_sweep_report_10072026.py) and regenerate_pairwise_heatmaps_10072026.py both use the no-clip scale;
the big matrix is labelled (task blocks + subject+session ticks). The Word doc embeds the fMRI RED-HIGH
versions (switch_doc_to_fmri.py did the swap + flipped the colour wording).

## 6. WORD DOC (analysis_summary.docx) - now through SECTION 88
- Top of doc: a maintainable "Current pipeline scripts" list (the 4 x 10072026). §80 = channel-selection
  correction. §81 = window sweep (auto). §82 method / §83 the 7 regimes / §84 optimal window / §85
  feature sets / §86 pairwise (+86.1 pairwise-vs-LOSO, +86.2 same-session) / §87 Excel-workbook guide /
  §88 pairwise dissected (sub-matrices). Every new section opens with the numbered "Which steps lead me
  to the results..." stand-alone provenance paragraph. All pairwise figures in the doc are fMRI red-high,
  no-clip diverging. Append scripts: append_channelfix_section.py, append_winsweep_sections_10072026.py,
  insert_section_86_2.py, append_section88.py, update_doc_scripts_list.py, insert_top_scripts.py.

## 7. THE PI PRESENTATION - cogload_PI_presentation.pptx (build_pi_presentation.py)
41 slides (35 main + 6 hidden appendix), 16:9. Structure demanded by the PI: (1) whole pipeline first
(dataset -> data handling -> preprocessing -> FULL feature catalogue with exact channels + mne/neurokit
functions -> decoding -> regimes); (2) every RESULT is IMMEDIATELY PRECEDED by an amber "PIPELINE" slide
that traces the full path "How this result is produced" (Steps 1-5 shared pipeline + 6-8 result-specific,
provenance depth); (3) reasoned FUTURE DIRECTIONS + a References slide. Hidden appendix = simulated
validation, feature selection, domain-adaptation nulls, detrend, the low-beta per-block figure. Clean
PI-facing text (no meta / no 'your PI asked'). Leakage is NOT mentioned (she knows, we moved on). Figures
are the LATEST: corrected-channel, causal window-sweep curves, fMRI RED-HIGH pairwise. Per-block
band-power figures included (posterior alpha + frontal theta visible, low-beta in appendix). NOTE: could
not render here (no LibreOffice) - a couple of dense slides (7,8 and the methods slides) may want a font
nudge; open in PowerPoint to check overflow.

## 8. FEATURE DEFINITIONS (VERIFIED from the 10072026 scripts this session)
EEG 191 (extract_eeg_10072026.py; mne.time_frequency.psd_array_welch; EEG downsampled 1200->300 Hz; dB vs
the session 30 s rest): 62 channels x {theta_power 4-8, alpha_power 8-13, beta_power 13-30} (=186; Welch
n_per_seg=0.5*fs) + 5 workload (Welch n_per_seg=2*fs, 50% overlap, n_fft=8*fs): frontal_theta over
Fz/FCz/Cz; posterior_alpha over Pz/P3/P4/POz/Oz/O1/O2; low_beta 13-20 over FC1/FCz/FC2/C1/Cz/C2;
theta/alpha ratio (linear); Pope engagement beta/(alpha+theta) over Cz/Pz/P3/P4/POz.
Physio 22 (extract_physio_10072026.py; 100% neurokit2): ECG (nk.ecg_clean -> nk.ecg_peaks
correct_artifacts=True): mean/std RR, mean/std HR, HRV_RMSSD, HRV_pNN50. RESP (nk.rsp_process):
rate_per_min, rate_std, respiration_amplitude. GSR (nk.eda_clean -> nk.eda_phasic -> nk.eda_peaks):
mean/std/slope SCL, SCR_count, mean_SCR_amplitude, SCR_area, mean_SCR_latency, SCR_area_AUC. EOG (kept
eye ICs; nk.eog_clean -> nk.eog_findpeaks on EOG_vertical): blink_count/rate/mean_amplitude; from
EOG_horizontal: heog_std, heog_range.
FILTERING (verified): preprocessing filters EEG ONLY (0.5-40 Hz, picks=eeg); ECG/GSR/respiration are left
UNFILTERED in preprocessing and cleaned (their band-pass/low-pass) by neurokit2 AT extraction.

## 9. STANDING RULES reinforced THIS session (keep obeying)
- The 4 MAIN scripts (preprocessing/eeg-extract/physio-extract/generalization) must be STANDALONE - inline,
  never import another project script. Diagnostics/plot/append scripts may import helpers.
- Never modify originals; copies only. Config-driven, no input().
- GSR rescale must scale BOTH task and rest baseline (per-session gain error).
- Colour: no-clip diverging, WHITE = chance; fMRI RED-HIGH is the lab convention (PW_REDHIGH=1); a mono
  no-clip variant is available if ever wanted.
- Doc: every new section opens with the detailed stand-alone "Which steps..." provenance paragraph.
- PI reporting: pipeline first, then a full methods/steps slide BEFORE each result; clean PI-facing text;
  do NOT mention the leakage (old, moved on).

## 10. OPEN ITEMS / natural next steps
- (optional) offline-reference (transductive) + PERMUTATION controls on the window-sweep results (were in
  the spec; not run). The saved _winsweep_results_10072026/*.json + the causal harness make this easy.
- (optional) deeper per-recording Excel sheets; add the sub-matrix figures into a doc section if wanted.
- The graded, behaviour/pupil-driven load label and the cross-task task-invariant representation are the
  big scientific next steps (see the PI deck future-directions).


# ############################################################################
# SESSION 2026-07-16 -> 21  (15072026 CLEAN-SIGNAL PIPELINE + calibration/behaviour/physio audits)
# READ THIS BLOCK FIRST ON RESUME - most current state; supersedes earlier blocks.
# ############################################################################

## 0. WHERE THINGS STAND
The pipeline was rebuilt as "15072026": preprocessing now outputs ALREADY-CLEAN multimodal FIFs (physiology
cleaned by neurokit2 IN preprocessing, cleaned channels stored, raw kept), verified NUMERICALLY IDENTICAL to
the 10072026 pipeline. analysis_summary.docx is now through SECTION 95 and its top "current pipeline scripts"
list points to the four 15072026 scripts. A rest-anchored "20072026" re-architecture was PROPOSED (by a
ChatGPT prompt) but NOT built - the user is auditing it; DO NOT create/edit any 20072026 script without
explicit approval.

## 1. THE 15072026 CLEAN-SIGNAL PIPELINE (the current 4 MAIN scripts) - doc SECTION 92
- preprocessing_15072026.py -> batch_preprocessed_data_15072026: identical to 10072026 EXCEPT physiology is
  CLEANED IN PREPROCESSING (new fn add_cleaned_physio): adds FIF channels ECG_clean, EDA_clean, EDA_tonic,
  EDA_phasic, RSP_clean, RSP_rate, RSP_amplitude, EOG_vertical_clean, EOG_horizontal_clean; RAW physio kept
  alongside. Per-session GSR gain rescale applied to raw GSR BEFORE cleaning (task + baseline). Neurokit2
  v0.2.13 filters: ECG 0.5Hz HP Butter5 + 50Hz powerline comb; EDA 3Hz LP Butter4 then eda_phasic 0.05Hz
  split; RSP 0.05-3Hz bandpass Butter2 (khodadad2018) -> RSP_clean/rate/amplitude; EOG 0.25-7.5Hz bandpass
  Butter6. FIF saved fmt='single'.
- extract_eeg_15072026.py -> features_eeg_15072026 (folders only; EEG unchanged).
- extract_physio_15072026.py -> features_physio_15072026: nk_process_recording now READS the stored clean
  channels (NO re-clean = NO double-filter), still detects R-peaks/SCR/blinks over the WHOLE recording and
  slices per window; rescale REMOVED (done in preprocessing). Fallback re-cleans only if clean chans absent.
- generalization_15072026.py -> reads features_*_15072026 (baseline-corrected, pooled linear/RBF SVM,
  train-only scaler; PRINTS only, writes no files).
- VERIFICATION (run_full_15072026.py orchestrator, full 96 re-run ~3.9h, DONE.marker ok): EEG features
  BIT-IDENTICAL (max diff 0.000); physio identical to single-precision (median per-rec max-rel 7e-7; worst
  2e-3 = 1-sample SCR-latency shift); generalization headline UNCHANGED (within 0.552; block LOSO 0.587/0.581,
  LOTO 0.532/0.527, x-session 0.567/0.510).
- RUN ORDER: preprocessing_15072026 -> extract_eeg_15072026 + extract_physio_15072026 -> generalization_15072026.
- 10072026 data (batch_preprocessed_data_10072026, features_*_10072026) UNTOUCHED. _winsweep_10072026
  (window-sweep per-window features) stays 10072026 (features identical between versions).

## 2. CALIBRATION EXPERIMENTS (15s windows) - doc SECTIONS 89-90
- calib4 (window_sweep_decode_calib4_10072026.py): target's first 4 blocks (WITH labels) appended to training
  AND used to seed the target's causal z-norm; test on target blocks 5-8. 7 regimes x 5 feature sets
  (eeg/physio/eog/eeg_physio/full). -> _winsweep_calib4_report_10072026.xlsx (every sheet = the 5 sets),
  big matrices + sub-matrices (red-high, FULL 0-1 no-clip). KEY: calibration lifts cross regimes; pairwise
  +0.088 biggest gain; overall within 0.629 / xsession 0.651 / pairwise 0.603 / loso 0.572 / xsubj_xtask 0.524.
- calibz4 (window_sweep_decode_calibz4_10072026.py): Z-NORM-ONLY calibration - first 4 blocks seed z-norm
  ONLY, labels NOT used, train source-only. -> _winsweep_calibz4_report_10072026.xlsx. KEY: z-norm alone
  adds ~0 (xsession 0.637, pairwise 0.516); the LABELS did almost all the calib4 gain. Mono-colour matrix
  copies also exist. CALIB MATRIX COLOUR RULE: FULL [0,1] TwoSlopeNorm (cells reach 0 and 1 because tested
  on only blocks 5-8), NOT [0.15,0.9]; red-high is the DEFAULT for these.

## 3. BEHAVIOUR - doc SECTION 91
- beh_success_rates.py -> _beh_success_rates.csv: BALANCED success = (sensitivity+specificity)/2 per Easy/High
  per recording, all 96. n-back is go/no-go so plain accuracy overstated High (01a High 75.6%->53.1% balanced);
  2-AFC tasks unchanged. Condition->Easy/High: colour n_1/n_2=Easy n_4=High; nback back_0/back_2; rotation
  30deg/120deg; switch predictable/unpredictable (all match E,H,H,E block order). Success = mean(correct), TEST.
- beh_eeg_correlation.py -> _beh_eeg_corr.png/.csv: EEG within-acc vs behavioural load cost (Easy-High
  balanced) across recordings. Only SWITCH significant (r=0.43 p=0.035, would NOT survive correction); others
  null; pooled weak (Spearman p=0.03).

## 4. PHYSIO METHOD AUDITS - doc SECTIONS 93-94
- WHOLE-vs-ISOLATED physio (physio_isolated_vs_whole.py -> _physio_isolated_vs_whole/): the "detect inside
  each 8s window" idea is a REGRESSION. Isolated 8s: respiration 99.6% NaN (rsp_process fails on 8s); SCR ~15x
  spurious (r=-0.23); ECG/HRV survives (HR r=0.996). Within-recording physio-only decode 0.555->0.537 (worst
  n-back 0.611->0.565). Before/after event figs: _physio_events_before_vs_after/.
- SCR RELATIVE-THRESHOLD INSIGHT (important): nk.eda_peaks amplitude_min=0.1 is RELATIVE (keeps peaks >=10% of
  the MAX phasic peak IN SCOPE). Whole-recording scope anchors to real SCRs (quiet stretches correctly give 0
  SCRs); per-window scope anchors to each window's noise floor -> flags noise. So a quiet 40s n-back stretch
  shows 0 real SCRs even though the recording has 27 genuine SCRs (~2.4/min). Current pipeline detects over
  the whole recording then slices = CORRECT; do NOT switch to per-8s physio.
- WINDOW CONSTRUCTION FACTS (audited in the four main scripts): extract_eeg/physio_15072026 make ONE 8s window
  per test stimulus, end=min(stim+8s, next block-boundary annotation, recording end), valid if >=1s
  (MIN_FEATURE_WINDOW_SEC=1.0) -> stimulus-locked, OVERLAPPING, partials accepted; "next boundary" = block join
  (MNE BAD boundary/EDGE boundary), NOT the next stimulus. Non-overlapping fixed-grid tiling is ONLY in
  window_sweep_extract_10072026.py (separate experiment). preprocessing makes block INTERVALS not 8s windows;
  generalization makes NO windows (reads feature CSVs).
- EXACT-8s VALIDITY AUDIT (window_validity_audit.py -> _window_validity_audit_20072026/): switching validity
  ">=1s" -> "==8s" removes 2026/20688 (9.8%), all BLOCK TAILS (86% block boundary, 14% end of recording),
  TASK-DEPENDENT (rotation 13.2%/switch 12.4% vs colour 6.3%/nback 7.5%, p=5e-38), small Easy/Hard imbalance
  (10.4 vs 9.2% p=0.003, removes more Easy), balanced across block position (p=0.97) and session (p=0.29).

## 5. P3b vs TONIC (single-feature n-back) - doc SECTION 95
- p3b_vs_tonic_nback.py -> _p3b_vs_tonic_nback.csv: block-level within-recording single-feature decode.
  low_beta 0.776 (AUC 0.888, dz -2.18) > posterior_alpha 0.740 > engagement 0.729 > theta_alpha 0.714 >
  P3b_all 0.667 > P3b_target 0.594 > frontal_theta 0.521. Tonic markers beat the P3b; the all-trial
  centro-parietal amplitude beats the target-only P3b. P3b = target-locked centro-parietal 300-500ms.

## 6. CAUSAL Z-NORM VISUALS (exploratory, not in doc)
- causal_znorm_beta_viz.py -> _causal_znorm_lowbeta/ (expanding causal window) and
  causal_znorm_beta_viz_win30.py -> _causal_znorm_lowbeta_win30/ (sliding last-30). Per block-first-window
  low-beta distribution + z-score, 3 subjects x 4 tasks ses-a. High-block first windows sit BELOW the running
  distribution (load drops low-beta).

## 7. PROPOSED 20072026 REST-ANCHORED PIPELINE (NOT BUILT - user auditing)
- A ChatGPT prompt proposes a "20072026" rebuild: preprocessing does ALL cleaning/decomposition/event
  detection + coordinate remapping + window manifests + event sidecars + analysis-ready multimodal FIFs;
  extractors only slice; REST-ANCHORED generalization (each recording's OWN baseline, NO per-recording task
  z-norm, train-only scaler); stimulus-locked overlapping 8s windows but DROP partials (exact 8s).
- VERDICT (v2): scientifically SOUND (v1 wanted per-8s physio = fatal; fixed in v2), but a HUGE re-architecture
  for ~equivalent features and likely ~baseline-corrected numbers (NOT the 0.65 headline, which came from
  per-subject z-norm that v2 declines to use); much of it re-prescribes already-correct behaviour; main risk =
  the triple-coordinate event sidecars + concatenated multimodal FIF alignment. Exact-8s windows drop 9.8%
  task-dependently (S94). USER HAS NOT APPROVED building it -> do NOT create/edit preprocessing_20072026 /
  extract_eeg_20072026 / extract_physio_20072026 / generalization_20072026 without an explicit go-ahead.

## 8. STANDING RULES (unchanged)
- The 4 MAIN scripts must be STANDALONE (no cross-imports); COPIES only, never edit originals. Config-driven.
- GSR rescale scales BOTH task and rest baseline (per-session gain) - now applied BEFORE cleaning in preprocessing.
- Every new doc section opens with the guide-compliant "Which steps lead me to the results that are shown in
  this section:" stand-alone provenance paragraph - numbered Steps 1-7 with N.1/N.2 sub-steps, NO
  cross-references - per section_opening_paragraph_guide.docx. Append via python-docx; keep the top "current
  pipeline scripts" list current (now 15072026).
- Colour: no-clip diverging, white=chance, fMRI RED-HIGH is the lab default; calibration matrices use FULL
  [0,1] scale.
- No-overwrite discipline: write only to fresh versioned folders; never touch previous data. NEXT_CHAT_CONTEXT.md
  is APPEND-ONLY.

## 9. OPEN ITEMS
- Decide whether to build the 20072026 rest-anchored pipeline (user auditing; awaiting approval).
- Optional: regenerate the behaviour / P3b analyses on features_*_15072026 (currently 10072026-based; features
  identical so results won't change).
- Optional: permutation / offline-reference controls on the window-sweep + calibration results (still not run).
- Big science directions: a graded behaviour/pupil-driven load label, and a task-invariant cross-task
  representation (see PI deck future-directions).


# ############################################################################
# SESSION 2026-07-22  (20072026 CONTINUOUS-MULTIMODAL PIPELINE + PRE-BATCH AUDITS + extract_features_20072026)
# READ THIS BLOCK FIRST ON RESUME - most current state; supersedes earlier blocks.
# ############################################################################

## 0. WHERE THINGS STAND (one paragraph)
This session built and smoke-tested a NEW preprocessing deliverable, preprocessing_20072026.py, that outputs
ONE continuous multimodal clean FIF per recording on the ORIGINAL full 1200 Hz timeline; ran two read-only
whole-dataset pre-batch audits (GSR usability -> READY FOR BATCH; trigger/relaxation/acquisition-skip ->
exception list confirmed complete); and DESIGNED + IMPLEMENTED the replacement feature extractor
extract_features_20072026.py through ~7 GPT design iterations. The extractor compiles, passes 24/24 synthetic
unit tests, and all 13 GPT static-review blockers are fixed - but it has NOT been run on a real recording and
the batch has NOT started. The frozen 15072026 pipeline + its results are UNTOUCHED (still the results of
record); 20072026 is a new clean-data deliverable, not a replacement of the 15072026 numbers.

## 1. preprocessing_20072026.py  (the new clean-signal deliverable; the PI request)
- Input: raw BIDS EDF (Subjects/bids_edf/sub-*/ses-*/eeg/*_eeg.edf, 1200 Hz, 64 EEG + 2 ECG + 2 GSR + 1 Resp).
- Output: ONE file per recording -> batch_preprocessed_data_20072026/sub-*/ses-*/eeg/<stem>_desc-clean_multimodal.fif
  * FULL continuous original 1200 Hz timeline (baseline + all task blocks + inter-block + training + breaks);
    NOT cropped, NOT concatenated (contrast: 15072026 was the concatenated 8-block task FIF ~665 s).
  * Channels (fixed order): 62 cleaned EEG (eeg) + ECG_clean(ecg) + EDA_clean(gsr) + RSP_clean(resp)
    + EOG_vertical(eog) + EOG_horizontal(eog). RAW physio channels REMOVED (user chose "only cleaned"; EDFs
    remain the permanent raw source). NO tonic/phasic/rate/amplitude, NO *_clean-suffixed EOG, NO event detection.
  * Physiology cleaned ON THE CONTINUOUS timeline (before crop/concat): nk.ecg_clean; GSR gain (from
    _channel_gsr_rescale_v2.json, STRICT load) applied BEFORE nk.eda_clean; nk.rsp_clean(method=khodadad2018,
    == rsp_process cleaning stage, bit-identical); ocular sources cleaned with nk.eog_clean.
  * ICA fitted on the temporary 300 Hz / 1 Hz-HP task-concatenated copy (unchanged from 15072026), APPLIED to
    the FULL continuous 1200 Hz EEG; ocular ICA sources captured on the continuous EEG.
  * GRACEFUL DEGRADATION: cleaned EEG REQUIRED; ECG/EDA/RSP and exploratory EOG_vertical/EOG_horizontal each
    INDEPENDENTLY OPTIONAL - a failed/absent modality is OMITTED + documented (never zero/NaN/placeholder,
    never all-or-nothing). select_best_ecg/gsr do NOT raise -> return None + reason when unusable; ICA ECG-based
    detection skipped when retained_ecg is None; nk.eog_clean failure fails loudly (no uncleaned source saved).
  * sub-006 GLOBALLY EXCLUDED (below-chance behaviour); RUN_MODE single/batch; OVERWRITE=False (startup guard);
    early per-file existence-validation (skip valid / fail invalid); one stem-keyed row in batch_20072026_summary.csv
    (resumable, provenance-preserving; single-mode also writes/updates it).
- VERIFIED via smoke tests (single-mode path, NOT batch): sub-002a nback (all 5 optional channels), sub-001a
  nback (SPECIAL fixation reconstruction fires, full 1200 Hz continuous, 3 baseline windows), sub-004b nback
  (non-1.0 GSR gain 0.00012957 applied before eda_clean), sub-003b nback (no-battery GSR -> EDA_clean ABSENT,
  eda_available=False, EEG/ECG/RSP/EOG still extracted, recording SUCCEEDS). Only 4 completed 20072026 FIFs exist.
- Storage: ~365-450 MB per continuous 1200 Hz FIF -> ~35 GB for 96. Acq-skip: every FIF has a benign trailing
  BAD_ACQ_SKIP (EOF zero-pad, ~0.3-0.9 s, 11-33 s AFTER the last task event; no window reaches it).

## 2. GSR PRE-BATCH AUDIT  (read-only; gsr_prebatch_audit_20072026.csv in OUTPUT_ROOT) -> READY FOR BATCH
- 96 recordings (sub-006 excluded), 0 audit errors. select GSR1 x92, GSR2 x0, no-usable-GSR x4, non-1.0 gain x7.
- Group A both-unusable (4) = sub-003 ses-b (all 4 tasks): no-battery (GSR1 range ~2e-5 but autocorr ~0 =
  floating noise; GSR2 ~4e-9 floor) -> both quality -inf -> retained_gsr=None -> EDA omitted, recording OK.
- Group B smooth-but-out-of-nominal-raw-but-corrected (7, all from the JSON) = sub-004 ses-b x4 (raw ~0.02 > MAX
  1e-3, gain ~1e-4 -> post 2.24e-6, in nominal) + sub-012 ses-a x3 (color/nback/rotation; raw ~1e-8 < MIN 1e-7,
  gain 3-17 -> post 2.86e-7, in nominal). Group C (smooth OOR, no correction) = 0. Group D (still OOR after
  correction) = 0. Group E (missing/nonfinite/constant/all-zero) = 0. The 7 non-1.0 gains == exactly the 7 JSON
  keys. sub-012a SWITCH is NOT in the JSON (gain 1.0, raw 1.22e-7 already in nominal). CONCLUSION: every unusual
  scale is either known-unusable (correctly omits EDA) or known gain-error (corrected by the JSON) -> READY.

## 3. TRIGGER / RELAXATION / ACQ-SKIP AUDIT  (read-only; scratchpad CSV) -> exception list CONFIRMED COMPLETE
- 96 recordings: block reconstruction 92 ordinary block_to_block + 4 special_fixation (ALL four sub-001 ses-a
  tasks: color/nback/rotation/switch), 0 failures.
- Relaxation: 92 have exactly 2 triggers (25-35 s pair). EXACTLY 4 anomalies (== the known list):
  sub-001a nback (1 trigger, fallback 30 s, truncated at first stimulus, usable 17.6 s -> 3 baseline windows);
  sub-003b nback (4 triggers, two ~30 s pairs, uses FIRST pair 90.6-120.6 s, usable 27 s);
  sub-004a rotation (3 triggers, uses pair idx1,2 = 144.3-174.3 s, 27 s);
  sub-007a switch (3 triggers, uses pair idx1,2 = 1138.2-1168.2 s, 27 s).
- Protocol: color 6x20 for subjects 001-003 (6 recordings), color 8x16 for subjects 004+ (18). No new exceptions.
- ACQ-SKIP audit (from the 4 completed FIFs directly + all 96 EDF annotations): ALL benign_trailing (0 internal,
  0 uncertain). No task/baseline window overlaps any skip. Guard durations therefore INERT for current data.
- FACTS for the extractor block validation (cited from preprocessing _get_task_spec + extract_eeg_15072026
  get_task_design): expected_block_markers = 2*n_blocks; DEFAULT_8 order [E,H,H,E,E,H,H,E]; EARLY_COLOR_6
  [E,H,H,E,E,H]. Per task (n_blocks, stimuli=fix per block, total_fix, sub001a training_fix):
  nback(8,40,342,22) switch(8,40,344,24) rotation(8,12,97,1) color<=3(6,20,128,8) color>=4(8,16,136,8).
  R1 RESOLVED: rotation training_fix=1 (fixation markers) vs training_trials=12 (task trials) count DIFFERENT
  event types (not a discrepancy); sub-001a reconstruction uses training_fix=1.

## 4. extract_features_20072026.py  (DESIGNED + IMPLEMENTED; compiles; 24/24 synthetic tests; NOT yet run)
- STANDALONE (imports libs only). Reads batch_preprocessed_data_20072026/**/*_desc-clean_multimodal.fif +
  batch_20072026_summary.csv (provenance). Writes ONE <stem>_features.csv per recording into a
  CONFIGURATION-HASHED folder features_20072026/<window_mode>_w<size>_step<step>_<tag>__cfg-<short10>/ plus
  extraction_configuration.json + feature_definitions.csv (full reconstructable 425-row manifest) +
  feature_extraction_audit.csv. NO decoder code (no StandardScaler/SVM/CV/imputation); NO re-clean (only
  nk.ecg_peaks / eda_phasic / eda_peaks / rsp_peaks / eog_findpeaks = detection/decomposition).
- FIXED 504-COLUMN SCHEMA (same for every recording): 35 recording-metadata + 24 modality-status
  (<mod>_requested/input_available/extraction_status/extraction_reason) + 20 window-metadata + 425 feature
  columns. Feature columns: EEG 62ch x {theta,alpha,beta} raw+bc_db (372) + 5 regional raw+bc (10) +
  theta/alpha ratio and engagement raw+bc_diff (4); ECG mean_hr/mean_rr/rr_sd/hr_sd/rmssd/pnn50 raw+bc (12) +
  rpeak_count/rr_interval_count QC (2); EDA tonic mean/sd/slope + scr count/mean_amp/summed_amp + pos_phasic_auc
  raw+bc (14); RSP mean_rate/mean_amp/rate_sd/amp_sd raw+bc (8) + cycle_count QC (1); ICA-ocular blink_count +
  heog sd/range raw+bc (6). LF/HF REMOVED (30 s baseline + 8 s windows cannot support LF).
- ROW TYPES: baseline_window / baseline_summary(exactly one; raw cols = per-feature references) / task_window;
  is_task_window True only on task rows. WINDOW MODES: block_tiling (default w8 step8; tile within validated
  blocks, never cross block end, omit <window remainder) and stimulus_locked (one window per validated test
  stimulus, kept only if fully inside its block). window_id deterministic+unique.
- BLOCK VALIDATION reads FIF annotations: ordinary = paired 'block' markers, validate count + per-block fixation
  AND stimulus counts + non-overlap, condition from block_order AFTER validation (never trial//tpb, never
  last-N). sub-001a = fixation reconstruction (drop training_fix, group real fixations, end = last task event
  before next 'block' marker; last block = last task event), NOW ALSO validates per-block stimulus count +
  non-overlap + block count. Any mismatch -> failed_block_validation.
- BASELINE: relaxation pair (25-35 s, else fallback 30 s, truncate at intervening stimulus), 3 s start-trim,
  MATCHED-DURATION windows (BASELINE_WINDOW_SIZE_SEC = WINDOW_SIZE_SEC; step = size/2 -> 8 s/4 s), complete
  windows only, NO whole-segment fallback. Baseline unavailable -> raw task features still saved, all _bc NaN,
  baseline_corrected_analysis_eligible=False, status success_raw_only_baseline_unavailable (excluded from
  primary models; NO population-baseline substitution). Correction: EEG power dB(task/mean_baseline_linear);
  EEG ratios/indices + all physio = task - mean_baseline; SCR/blink no-event = 0 (valid), insufficient = NaN,
  decomposition/detection FAILURE = NaN (never a fabricated zero).
- ACQ-SKIP POLICY: benign trailing -> excluded from the signal segment (split ends at gap_start), extraction
  continues; internal/uncertain -> FAIL LOUDLY (failed_internal_acquisition_gap_policy_unresolved). NO guessed
  guard durations in the config/hash. Extractor classifies each FIF skips at extraction time.
- RESPIRATION (corrected): window-local COMPLETE cycles only (consecutive troughs with EXACTLY ONE peak between);
  rate = 60/trough-interval, amplitude = RSP_clean[peak]-RSP_clean[preceding_trough], rate and amplitude share the
  same eligible cycles; rsp_cycle_count = #eligible; 0 -> NaN. Uses nk.rsp_peaks for DETECTION only (rsp_peaks/
  rate/amplitude confirmed NOT to re-clean; rsp_process/rsp_clean avoided).
- FEATURE ROLES: ONLY ICA-EOG = exploratory_feature; ALL EEG/ECG/EDA/RSP scientific = primary_model_candidate
  (short-window instability captured as metadata window_length_sensitivity/conventional_validity_note, NOT a
  role exclusion); counts (rpeak/rr_interval/cycle) = qc_support_feature. Beta band 13<=f<=30 INCLUSIVE upper;
  theta[4,8) alpha[8,13) low_beta[13,20) half-open. Unified Welch estimator (2 s / 50% / 8 s / hamming /
  density on the 300 Hz EEG copy) for BOTH channel and regional powers (changes 15072026 per-channel values -
  approved). Config hash includes ALL scientific constants (methods, eda_amplitude_min, cycle-pairing rule,
  valid-zero rules, task specs, band edges, sd ddof). Folder tag from EXPANDED modalities ({physio}=={ecg,eda,rsp},
  {all}==explicit-6 collide). Existing-output validation reads the FULL CSV; writes ATOMICally (tmp->validate->
  os.replace). Batch exits nonzero on any failed_*.
- 13 GPT STATIC-REVIEW FIXES all applied: (1) no silent except-pass in detection -> DetectionError -> modality
  failed/features NaN; (2) correct respiration complete-cycle pairing; (3) benign-trailing pad excluded from
  signal; (4) sub-001a stimulus validation; (5) exact 62-EEG-channel input contract; (6) full scientific hash +
  expanded-modality folder determinism; (7) full feature_definitions manifest; (8) provenance preserved + robust
  _parse_avail (no bool('False')==True); (9) feature-specific baseline audit; (10) full-CSV existing-output
  validation + atomic write; (11) local warning capture + rich audit (no global filterwarnings); (12) batch
  nonzero exit; (13) beta 30 Hz inclusive edge.
- STATUS: py_compile OK; 24/24 synthetic tests pass (respiration 0/1/2 cycles + exactly-one-peak; EDA valid-zero
  vs decomposition-failure; blink valid-zero vs failure; feature-specific baseline partial NaN; benign-trailing
  excluded; internal-skip classified; sub-001a + ordinary stimulus-mismatch fail; truncated CSV rejected; beta
  edge; no broad silent handlers). NOT run on a real FIF; batch NOT started.

## 5. STANDING RULES (unchanged)
- 4 MAIN pipeline scripts + extract_features_20072026 are STANDALONE (verified: none import another project .py);
  COPIES only, never edit originals. GSR rescale scales task AND baseline, applied BEFORE cleaning.
- Every new doc section opens with the guide-compliant "Which steps lead me to the results that are shown in this
  section:" stand-alone Steps 1-7 paragraph (section_opening_paragraph_guide.docx). Keep the top pipeline list current.
- Matrix colour: no-clip diverging, white=chance, fMRI RED-HIGH default; calibration matrices full [0,1].
- No-overwrite discipline: fresh versioned folders only; never touch previous data. NEXT_CHAT_CONTEXT.md APPEND-ONLY.

## 6. OPEN ITEMS / NEXT STEPS (in order)
1. Run the FOUR real single-recording smoke tests of extract_features_20072026 (sub-002a all / sub-003b EDA-absent
   / sub-002a physio-only / sub-001a special+skip+resume) via a harness; fix any logic bugs surfaced.
2. Then run preprocessing_20072026 batch (all 96, ~3.9 h, ~35 GB) -> full batch_preprocessed_data_20072026.
3. Then run extract_features_20072026 batch (choose config: block_tiling w8/step8, modalities); verify audit.
4. DECISION pending: whether window_validity_audit.py (in project dir; imports extract_eeg_15072026) should be
   inlined to avoid a project-script import (user asked; low priority - it is an audit tool, not a pipeline script).
5. Later (decoder, OUT OF SCOPE for the extractor): causal target-running normalization, StandardScaler,
   LOWVAR filtering, training-only imputation, model-specific complete-case selection, SVM, CV/generalization.
6. Residual approved-design notes: acq-skip guard durations (inert now; add only if a real internal gap appears);
   EDA-SCR features are primary_model_candidate (window_length_sensitivity=high).
