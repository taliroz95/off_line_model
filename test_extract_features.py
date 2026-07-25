"""Synthetic unit tests for extract_features_20072026.py — NO real FIF, NO batch. Tests the corrected
scientific/structural behavior that a smoke test could otherwise mask."""
import sys, types
from pathlib import Path
import numpy as np, pandas as pd, mne
mne.set_log_level("ERROR")
sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import extract_features_20072026 as X
import neurokit2 as nk

FS = 1200.0
P = 0; F = 0
def ok(name, cond):
    global P, F
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"); P += cond; F += (not cond)


def raw_with_ann(anns, n_sec=1200, ch=("EEG001",)):
    data = np.zeros((len(ch), int(n_sec * FS)))
    raw = mne.io.RawArray(data, mne.create_info(list(ch), FS, ["eeg"] * len(ch)), verbose="ERROR")
    raw.set_annotations(mne.Annotations([a[0] for a in anns], [a[1] for a in anns], [a[2] for a in anns]))
    return raw


def win(s, e):
    return dict(row_type="task_window", window_start_sample_original=int(s), window_end_sample_original=int(e))


print("== T1 respiration complete-cycle pairing (0/1/2 cycles; exactly-one-peak rule) ==")
sig = np.zeros(20000)
# troughs at 100,1300,2500,3700 (1200 apart -> 60 bpm); peaks midway
troughs = np.array([100, 1300, 2500, 3700]); peaks = np.array([700, 1900, 3100])
for i, t in enumerate(troughs):
    sig[t] = 0.0
for pk in peaks:
    sig[pk] = 1.0
X._detect_rsp = lambda raw, segments: (sig, peaks, troughs)
raw = raw_with_ann([])
# window covering all 4 troughs -> 3 complete cycles (each trough pair has exactly one peak)
r3 = X.extract_rsp_features(raw, [win(0, 4000)], [(0, 20000)])[0]
ok("3 troughs-pairs w/ one peak each -> cycle_count=3", r3["rsp_cycle_count"] == 3)
ok("mean rate ~60 bpm", abs(r3["rsp_mean_rate_raw_bpm"] - 60.0) < 1.0)
ok("mean amplitude ~1.0", abs(r3["rsp_mean_amplitude_raw"] - 1.0) < 1e-6)
# one cycle: window with 2 troughs + 1 peak
r1 = X.extract_rsp_features(raw, [win(0, 1400)], [(0, 20000)])[0]
ok("1 cycle -> count=1, rate finite, SD NaN", r1["rsp_cycle_count"] == 1 and np.isfinite(r1["rsp_mean_rate_raw_bpm"])
   and np.isnan(r1["rsp_rate_sd_raw_bpm"]))
# zero cycles: window with a single trough
r0 = X.extract_rsp_features(raw, [win(0, 200)], [(0, 20000)])[0]
ok("0 cycles -> count=0, rate NaN", r0["rsp_cycle_count"] == 0 and np.isnan(r0["rsp_mean_rate_raw_bpm"]))
# exactly-one-peak rule: two peaks between a trough pair -> excluded
X._detect_rsp = lambda raw, segments: (sig, np.array([700, 800, 1900, 3100]), troughs)
r_excl = X.extract_rsp_features(raw, [win(0, 4000)], [(0, 20000)])[0]
ok("trough-pair with 2 peaks between is excluded (count=2 not 3)", r_excl["rsp_cycle_count"] == 2)

print("== T2 EDA valid-zero SCR vs decomposition failure ==")
n = 20000
X._decompose_eda = lambda raw, segments: (np.zeros(n), np.zeros(n), np.array([], int), np.array([], float))
rz = X.extract_eda_features(raw_with_ann([]), [win(0, 9600)], [(0, n)])[0]
ok("no SCR -> count=0, mean_amp=0.0, summed=0.0 (valid zeros)",
   rz["eda_scr_count_raw"] == 0 and rz["eda_scr_mean_amplitude_raw_S"] == 0.0 and rz["eda_scr_summed_amplitude_raw_S"] == 0.0)
ok("no SCR -> AUC finite (from finite phasic=0 -> 0.0), not NaN", np.isfinite(rz["eda_positive_phasic_auc_raw_S_sec"]))
def _boom(raw, segments):
    raise X.DetectionError("synthetic EDA decomposition failure")
X._decompose_eda = _boom
try:
    X.extract_eda_features(raw_with_ann([]), [win(0, 9600)], [(0, n)])
    ok("EDA decomposition failure raises (not silent zeros)", False)
except X.DetectionError:
    ok("EDA decomposition failure raises DetectionError (not silent zeros)", True)

print("== T3 blink valid-zero vs detection failure ==")
X_nk_findpeaks = nk.eog_findpeaks
nk.eog_findpeaks = lambda x, sampling_rate=1000: np.array([], int)
rb = X.extract_ocular_features(_r := mne.io.RawArray(np.zeros((1, n)), mne.create_info(["EOG_vertical"], FS, ["eog"]), verbose="ERROR"),
                               [win(0, 9600)], [(0, n)], "eog_vertical")[0]
ok("no blink -> blink_count=0 (valid zero)", rb["ica_ocular_blink_count_raw"] == 0)
nk.eog_findpeaks = lambda x, sampling_rate=1000: (_ for _ in ()).throw(RuntimeError("synthetic blink failure"))
try:
    X.extract_ocular_features(_r, [win(0, 9600)], [(0, n)], "eog_vertical")
    ok("blink-detection failure raises (not silent 0)", False)
except X.DetectionError:
    ok("blink-detection failure raises DetectionError (not silent 0)", True)
nk.eog_findpeaks = X_nk_findpeaks

print("== T4 feature-specific baseline references with partial NaN ==")
col = "eda_tonic_mean_raw_S"; bc = "eda_tonic_mean_bc_S"
other = "ecg_mean_hr_raw_bpm"; obc = "ecg_mean_hr_bc_bpm"
base = [dict(row_type="baseline_window", **{col: np.nan, other: 60.0}),
        dict(row_type="baseline_window", **{col: np.nan, other: 62.0})]  # col all-NaN in baseline; other finite
task = [dict(row_type="task_window", **{col: 5.0, other: 70.0})]
refs = X.calculate_baseline_references(task + base, baseline_available=True)
ok("feature with no finite baseline -> reference NaN", np.isnan(refs[col]))
ok("feature with finite baseline -> reference = mean(60,62)=61", abs(refs[other] - 61.0) < 1e-9)
X.baseline_correct_features(task + base, refs)
ok("task bc NaN for no-reference feature; finite for the other",
   np.isnan(task[0][bc]) and abs(task[0][obc] - (70.0 - 61.0)) < 1e-9)

print("== T5/T6 acquisition-skip: benign trailing excluded; internal fails ==")
segs = X.split_valid_continuous_segments(120000, [{"classify": "benign_trailing", "start_sample": 118000, "end_sample": 120000}])
ok("benign trailing skip -> valid segment ends at gap_start (not n_times)", segs == [(0, 118000)])
# internal skip classification via synthetic raw (events after the gap)
raw_int = raw_with_ann([(10.0, 0, "stimulus"), (50.0, 0.5, "BAD_ACQ_SKIP"), (60.0, 0, "stimulus")], n_sec=100)
g = X.identify_acquisition_skips(raw_int)
ok("gap with events after -> classified internal", len(g) == 1 and g[0]["classify"] == "internal")
raw_tr = raw_with_ann([(10.0, 0, "stimulus"), (99.5, 0.4, "BAD_ACQ_SKIP")], n_sec=100)
gt = X.identify_acquisition_skips(raw_tr)
ok("EOF gap, no events after -> benign_trailing", len(gt) == 1 and gt[0]["classify"] == "benign_trailing")

print("== T7 block validation: ordinary + sub-001a stimulus-count mismatch fails ==")
def ordinary_rotation_anns(drop_one_stim=False):
    anns = []; t = 10.0
    for b in range(8):
        anns.append((t, 0, "block")); t += 0.4
        for i in range(12):
            anns.append((t, 0, "fixation"));
            if not (drop_one_stim and b == 0 and i == 0):
                anns.append((t + 0.1, 0, "stimulus"))
            t += 0.5
        anns.append((t, 0, "block")); t += 2.0
    return anns
rraw = raw_with_ann(ordinary_rotation_anns(False), n_sec=200)
try:
    blocks, method = X.identify_task_blocks(rraw, "sub-002", "ses-a", "rotation")
    ok("ordinary rotation valid -> 8 blocks block_to_block", len(blocks) == 8 and method == "block_to_block")
except Exception as e:
    ok(f"ordinary rotation valid ({e})", False)
rbad = raw_with_ann(ordinary_rotation_anns(True), n_sec=200)
try:
    X.identify_task_blocks(rbad, "sub-002", "ses-a", "rotation")
    ok("ordinary stimulus mismatch fails", False)
except X.BlockValidationError as e:
    ok("ordinary stimulus mismatch -> BlockValidationError", "stimulus" in str(e))

def sub001a_rotation_anns(drop_one_stim=False):
    anns = [(4.0, 0, "fixation")]; t = 6.0                      # 1 training fixation
    for b in range(8):
        for i in range(12):
            anns.append((t, 0, "fixation"))
            if not (drop_one_stim and b == 2 and i == 0):
                anns.append((t + 0.1, 0, "stimulus"))
            t += 0.5
        if b < 7:
            anns.append((t, 0, "block")); t += 2.0
    return anns
s1 = raw_with_ann(sub001a_rotation_anns(False), n_sec=200)
try:
    blocks, method = X.identify_task_blocks(s1, "sub-001", "ses-a", "rotation")
    ok("sub-001a rotation valid -> 8 blocks special_fixation", len(blocks) == 8 and method == "special_fixation")
except Exception as e:
    ok(f"sub-001a rotation valid ({e})", False)
s1b = raw_with_ann(sub001a_rotation_anns(True), n_sec=200)
try:
    X.identify_task_blocks(s1b, "sub-001", "ses-a", "rotation")
    ok("sub-001a stimulus mismatch fails", False)
except X.BlockValidationError as e:
    ok("sub-001a stimulus mismatch -> BlockValidationError", "stimulus" in str(e))

print("== T8 truncated existing CSV rejected ==")
import tempfile
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "trunc.csv"
    pd.DataFrame([{c: "x" for c in X.FULL_SCHEMA[:5]}]).to_csv(p, index=False)   # wrong/short columns
    okv, why = X.validate_existing_output(p, "somehash")
    ok("truncated/wrong-schema CSV -> rejected", (not okv))

print("== T9 EEG beta band edge inclusive at 30 Hz ==")
# build a signal with strong 30 Hz content; beta[13,30] must include 30, low_beta[13,20) must exclude it
t = np.arange(int(8 * X.EEG_DOWNSAMPLE_HZ)) / X.EEG_DOWNSAMPLE_HZ
s30 = np.sin(2 * np.pi * 30 * t)
bp = X._welch_bandpowers(s30, X.EEG_DOWNSAMPLE_HZ)
ok("beta (incl 30) captures 30 Hz power > low_beta (excl >=20)", bp["beta"] > bp["low_beta"] and bp["beta"] > 0)

print("== T10 no broad silent handlers in scientific detection ==")
src = Path(r"C:\Users\USER\PycharmProjects\off_line_model\extract_features_20072026.py").read_text()
ok("no 'except Exception: pass' anywhere", "except Exception:\n            pass" not in src and "except Exception: pass" not in src)

print("== T11 FIX1: same-schema CSV with a removed task/baseline row fails validation ==")
CFGH = "HASH1234567890abcdef"


def _valid_feature_df(cfg_hash=CFGH, stem="sub-002_ses-a_task-rotation"):
    """Build a minimal but fully-valid feature CSV DataFrame: block1 x2 + block2 x1 task windows,
    2 baseline windows, 1 baseline_summary; expected-count columns matching the actual counts."""
    fs = 1200.0
    size = int(round(X.WINDOW_SIZE_SEC * fs))
    rows = []

    def blank():
        r = {c: np.nan for c in X.FULL_SCHEMA}
        r["configuration_hash"] = cfg_hash
        r["configuration_short_hash"] = cfg_hash[:10]
        r["feature_schema_version"] = X.FEATURE_SCHEMA_VERSION
        r["run_stem"] = stem
        r["original_sfreq"] = fs
        r["baseline_available"] = True
        r["expected_task_window_count"] = 3
        r["expected_baseline_window_count"] = 2
        r["expected_block_count"] = 2
        return r

    layout = [(1, 0, size), (1, size, 2 * size), (2, 3 * size, 4 * size)]   # (block, start, end)
    for i, (blk, s, e) in enumerate(layout, 1):
        r = blank(); r["row_type"] = "task_window"; r["is_task_window"] = True; r["block"] = blk
        r["block_start_sample_original"] = 0 if blk == 1 else 3 * size
        r["block_end_sample_original"] = 2 * size if blk == 1 else 4 * size
        r["window_start_sample_original"] = s; r["window_end_sample_original"] = e
        r["window_id"] = f"{stem}__task__block-{blk:02d}__window-{i:03d}__s-{s}__e-{e}"
        rows.append(r)
    for j in range(1, 3):
        s = 10 * size + j * size; e = s + size
        r = blank(); r["row_type"] = "baseline_window"; r["is_task_window"] = False
        r["window_start_sample_original"] = s; r["window_end_sample_original"] = e
        r["window_id"] = f"{stem}__baseline__window-{j:03d}__s-{s}__e-{e}"
        rows.append(r)
    r = blank(); r["row_type"] = "baseline_summary"; r["is_task_window"] = False
    r["window_start_sample_original"] = -1; r["window_end_sample_original"] = -1
    r["window_id"] = f"{stem}__baseline__summary"
    rows.append(r)
    return pd.DataFrame(rows, columns=X.FULL_SCHEMA)


with tempfile.TemporaryDirectory() as td:
    dfv = _valid_feature_df()
    pv = Path(td) / "valid.csv"; dfv.to_csv(pv, index=False)
    okv, whyv = X.validate_existing_output(pv, CFGH)
    ok(f"baseline valid full-schema CSV passes ({whyv})", okv)
    dft = dfv[~((dfv["row_type"] == "task_window") & dfv["window_id"].str.contains("window-003"))].copy()
    pt = Path(td) / "task_removed.csv"; dft.to_csv(pt, index=False)
    okt, whyt = X.validate_existing_output(pt, CFGH)
    ok(f"one task row removed -> rejected ({whyt})", not okt)
    dfb = dfv.drop(dfv[dfv["row_type"] == "baseline_window"].index[0]).copy()
    pb = Path(td) / "base_removed.csv"; dfb.to_csv(pb, index=False)
    okb, whyb = X.validate_existing_output(pb, CFGH)
    ok(f"one baseline row removed -> rejected ({whyb})", not okb)

print("== T12 FIX2: requested EEG extraction failure is FATAL (no CSV); ECG success does not rescue ==")
_eeg_orig = X.extract_eeg_features
_ecg_orig = X.extract_ecg_features


def wide_rotation_anns():
    """Valid 8-block rotation with wide (0.8 s) trial spacing so each block spans ~9.4 s >= the 8 s window
    (so block_tiling actually yields >=1 task window per block, reaching the modality loop)."""
    anns = []; t = 10.0
    for b in range(8):
        anns.append((t, 0, "block")); t += 0.4
        for i in range(12):
            anns.append((t, 0, "fixation")); anns.append((t + 0.1, 0, "stimulus")); t += 0.8
        anns.append((t, 0, "block")); t += 2.0
    return anns


try:
    with tempfile.TemporaryDirectory() as td:
        fifdir = Path(td) / "sub-002" / "ses-a" / "eeg"; fifdir.mkdir(parents=True)
        names = list(X.EEG_CHANNELS_62) + ["ECG_clean"]
        types = ["eeg"] * 62 + ["ecg"]
        data = np.zeros((len(names), int(130 * FS)))
        rr = mne.io.RawArray(data, mne.create_info(names, FS, types), verbose="ERROR")
        anns = wide_rotation_anns()                                 # valid 8-block rotation, blocks >= 8 s
        rr.set_annotations(mne.Annotations([a[0] for a in anns], [a[1] for a in anns], [a[2] for a in anns]))
        fif = fifdir / "sub-002_ses-a_task-rotation_desc-clean_multimodal.fif"
        rr.save(str(fif), overwrite=True, verbose="ERROR")
        expanded = X.expand_selected_modalities({"eeg", "ecg"})
        cfg = X.canonical_configuration(expanded)
        cfg_hash, short = X.calculate_configuration_hash(cfg)
        folder = Path(td) / "out"
        X.extract_eeg_features = lambda raw, rows: (_ for _ in ()).throw(RuntimeError("synthetic EEG failure"))
        X.extract_ecg_features = lambda raw, rows, segs: {}          # ECG succeeds (no features)
        status, audit = X.process_recording(fif, expanded, cfg, cfg_hash, short, folder)
        ok(f"EEG requested+failed -> status failed_eeg_feature_extraction (got {status})",
           status == "failed_eeg_feature_extraction")
        ok("no feature CSV written on EEG failure",
           (not folder.exists()) or (not list(folder.glob("*_features.csv"))))
finally:
    X.extract_eeg_features = _eeg_orig
    X.extract_ecg_features = _ecg_orig

print("== T13 FIX3: color-protocol hash collision fixed (early & later independently change hash) ==")
_gts = X.get_task_spec


def _hash_now():
    return X.calculate_configuration_hash(X.canonical_configuration(X.expand_selected_modalities({"eeg"})))[0]


def _mk(which):
    def patched(sn, task):
        d = dict(_gts(sn, task))
        if task == "color" and ((which == "early" and sn <= 3) or (which == "later" and sn >= 4)):
            d["fix_per_block"] = d["fix_per_block"] + 1
        return d
    return patched


base_hash = _hash_now()
try:
    X.get_task_spec = _mk("early"); h_early = _hash_now()
    X.get_task_spec = _mk("later"); h_later = _hash_now()
finally:
    X.get_task_spec = _gts
ok("changing EARLY color protocol changes config hash", h_early != base_hash)
ok("changing LATER color protocol changes config hash", h_later != base_hash)
ok("early vs later color changes are distinct hashes", h_early != h_later)

print("== T14 FIX4: input must have EXACTLY the canonical 62 eeg-typed channels ==")


def _mk_eeg_raw(extra):
    names = list(X.EEG_CHANNELS_62) + (["EXTRA1"] if extra else [])
    data = np.zeros((len(names), int(10 * FS)))
    return mne.io.RawArray(data, mne.create_info(names, FS, ["eeg"] * len(names)), verbose="ERROR")


try:
    X.validate_input_fif(_mk_eeg_raw(False)); ok("canonical 62 eeg -> passes input validation", True)
except X.RecordingFailure as e:
    ok(f"canonical 62 eeg should pass ({e})", False)
try:
    X.validate_input_fif(_mk_eeg_raw(True))
    ok("62 + 1 extra eeg-typed -> input validation fails", False)
except X.RecordingFailure:
    ok("62 + 1 extra eeg-typed -> RecordingFailure", True)

print("== T15 FIX5: window overlap vs acquisition skip (INCLUDING benign trailing) detected ==")


def _wrow(s, e):
    return dict(row_type="task_window", window_start_sample_original=int(s), window_end_sample_original=int(e))


gap_bt = [{"classify": "benign_trailing", "start_sample": 100000, "end_sample": 120000}]
hits = X.find_window_skip_overlaps([_wrow(90000, 99600), _wrow(95000, 104600)], gap_bt)
ok("benign trailing pad IS checked; overlapping window detected",
   len(hits) == 1 and hits[0][0]["window_start_sample_original"] == 95000)
ok("window entirely before gap -> no overlap", len(X.find_window_skip_overlaps([_wrow(90000, 99600)], gap_bt)) == 0)
ok("window entirely after gap -> no overlap", len(X.find_window_skip_overlaps([_wrow(120000, 129600)], gap_bt)) == 0)
ok("boundary touch (e==gap_start) -> no overlap", len(X.find_window_skip_overlaps([_wrow(90400, 100000)], gap_bt)) == 0)

print("== T16 alias/hash/folder determinism reconfirm ==")
h1 = X.calculate_configuration_hash(X.canonical_configuration(X.expand_selected_modalities({"eeg"})))
h2 = X.calculate_configuration_hash(X.canonical_configuration(X.expand_selected_modalities({"eeg"})))
ok("config hash deterministic across calls", h1 == h2)
ok("{'all'} expands to explicit six", X.expand_selected_modalities({"all"}) == set(X.MODALITY_GROUPS["all"]))
ok("{'physio'} == {ecg,eda,rsp}", X.expand_selected_modalities({"physio"}) == {"ecg", "eda", "rsp"})
ok("tag({'all'}) == 'all'", X._modality_tag(X.expand_selected_modalities({"all"})) == "all")
ok("tag({ecg,eda,rsp}) == tag({'physio'}) == 'physio'",
   X._modality_tag({"ecg", "eda", "rsp"}) == "physio" == X._modality_tag(X.expand_selected_modalities({"physio"})))
_exp = X.expand_selected_modalities({"physio"})
_, _sh = X.calculate_configuration_hash(X.canonical_configuration(_exp))
ok("folder({'physio'}) == folder({ecg,eda,rsp})",
   X.resolve_output_directory(_exp, _sh) == X.resolve_output_directory({"ecg", "eda", "rsp"}, _sh))

print("== T17 reconfirm: no re-cleaning of saved channels, no decoder/scaler calls ==")
srcx = Path(r"C:\Users\USER\PycharmProjects\off_line_model\extract_features_20072026.py").read_text()
for bad in ("nk.ecg_clean(", "nk.eda_clean(", "nk.rsp_clean(", "nk.eog_clean(", "nk.signal_filter("):
    ok(f"no re-cleaning call {bad}", bad not in srcx)
for bad in ("StandardScaler(", "SVC(", "cross_val_score(", "cross_validate(", "train_test_split(",
            "GroupKFold(", "LogisticRegression(", ".predict(", "from sklearn", "import sklearn"):
    ok(f"no decoder/scaler reference {bad}", bad not in srcx)

print(f"\n==== {P} passed, {F} failed ====")
sys.exit(1 if F else 0)
