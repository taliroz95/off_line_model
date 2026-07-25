"""run_overnight_10072026.py  -  autonomous overnight orchestrator for the corrected-channel pipeline.
Waits (polls output folders) for the already-running extractions, then runs the decode + reports in
order, logging to _overnight_10072026/. One long-running background process; writes DONE.marker at the
end. Every stage is a subprocess so a failure in one is logged and does not abort the rest."""
import os
import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DATA = Path(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad")
FE = DATA / "cross_generalisation_varica" / "features_eeg_10072026"
FP = DATA / "cross_generalisation_varica" / "features_physio_10072026"
WS = HERE / "_winsweep_10072026"
LOGDIR = HERE / "_overnight_10072026"; LOGDIR.mkdir(exist_ok=True)
LOG = LOGDIR / "log.txt"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
PY = sys.executable


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def count(p, pat):
    return len(list(Path(p).glob(pat))) if Path(p).exists() else 0


def wait_for(desc, check, timeout_s, poll=120):
    t0 = time.time(); n = 0
    while time.time() - t0 < timeout_s:
        if check():
            log(f"ready: {desc}")
            return True
        if n % 3 == 0:
            log(f"waiting for {desc} ...")
        n += 1
        time.sleep(poll)
    log(f"TIMEOUT waiting for {desc} (after {timeout_s/3600:.1f} h)")
    return check()


def run(name, script):
    log(f"RUN {name}: {script}")
    with open(LOGDIR / f"{name}.out", "w", encoding="utf-8") as f:
        r = subprocess.run([PY, script], stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE), env=ENV)
    log(f"{name} finished exit={r.returncode}")
    return r.returncode


def main():
    log("=== overnight orchestrator start ===")

    # Stage 1: 8-second features complete -> generalization_10072026 (4-regime headline)
    if wait_for("EEG+physio 8s features (96 each)",
                lambda: count(FE, "*_eeg.csv") >= 96 and count(FP, "*_physio.csv") >= 96,
                timeout_s=4 * 3600):
        run("generalization", "generalization_10072026.py")
    else:
        log("proceeding without complete 8s features; running generalization on what exists")
        run("generalization", "generalization_10072026.py")

    # Stage 2: window-sweep features complete -> full 7-regime causal decode
    wait_for("window-sweep features (672)", lambda: count(WS, "*.csv") >= 672, timeout_s=10 * 3600)
    run("winsweep_decode", "window_sweep_decode_10072026.py")   # resumable; all sizes x subsets x regimes

    # Stage 3: build the report (Excel + curves + heatmaps + doc section 81)
    run("winsweep_report", "window_sweep_report_10072026.py")

    log("=== ALL DONE ===")
    (LOGDIR / "DONE.marker").write_text("done", encoding="utf-8")


if __name__ == "__main__":
    main()
