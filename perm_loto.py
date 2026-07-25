"""perm_loto.py - proper permutation null (49 shuffles) for the Extra-Trees cross-task (LOTO) result,
block level, EEG and both. Labels shuffled WITHIN each recording, same CV. -> _perm_loto.json"""
import sys
import json
from pathlib import Path
import numpy as np

sys.path.insert(0, r"C:\Users\USER\PycharmProjects\off_line_model")
import stage_harness as H
import stage1_extratrees as S1

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
NPERM = 49


def main():
    out = {}
    for mod in ("eeg", "both"):
        recs, _ = H.load("block", mod, return_blocks=True)
        recs2 = {k: (X, y) for k, (X, y, b) in recs.items()}
        real = S1.loto(recs2, "extratrees")
        perms = []
        for seed in range(NPERM):
            rng = np.random.default_rng(seed)
            permd = {}
            for k, (X, y, b) in recs.items():
                yp = y.copy(); rng.shuffle(yp); permd[k] = (X, yp)
            perms.append(S1.loto(permd, "extratrees"))
        perms = np.array([p for p in perms if p is not None], float)
        p_emp = (np.sum(perms >= real) + 1) / (len(perms) + 1)
        z = (real - perms.mean()) / (perms.std() + 1e-9)
        out[mod] = {"real": real, "perm_mean": round(float(perms.mean()), 3),
                    "perm_sd": round(float(perms.std()), 3), "perm_max": round(float(perms.max()), 3),
                    "z": round(float(z), 2), "p": round(float(p_emp), 4), "nperm": len(perms)}
        print(mod, out[mod])
    (HERE / "_perm_loto.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved _perm_loto.json")


if __name__ == "__main__":
    main()
