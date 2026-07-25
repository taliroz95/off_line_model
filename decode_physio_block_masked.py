"""decode_physio_block_masked.py
Decode the MASKED (section-50 corrupted-channel) variants for 8 s vs block physio, to confirm
the block-level gains survive masking. Saves _gen_physio_block_masked_results.json.
"""
import json
import decode_physio_block as D
import within_subject_blockcv as W

BLKM = W.OUTPUT_ROOT / "features_physio_block_25062026_masked"
M8 = W.OUTPUT_ROOT / "features_physio_25062026_masked"

rows = {}
configs = [("physio_8s_masked", "physio", M8),
           ("physio_block_masked", "physio", BLKM),
           ("both_8s_masked", "both", M8),
           ("both_block_masked", "both", BLKM)]
for name, fs, pd_ in configs:
    r = D.regimes_for(fs, D.EEG_DIR, pd_)
    rows[name] = r
    print(f"  {name:<20} within {r['within']:.3f} | LOSO {r['loso']:.3f} | "
          f"LOTO {r['loto']:.3f} | x-session {r['xsession']:.3f}")

print("--- masked deltas (block - 8s) ---")
for a, b in [("physio_block_masked", "physio_8s_masked"), ("both_block_masked", "both_8s_masked")]:
    ra, rb = rows[a], rows[b]
    print(f"  {a:<20} within {ra['within']-rb['within']:+.3f} | LOSO {ra['loso']-rb['loso']:+.3f} | "
          f"LOTO {ra['loto']-rb['loto']:+.3f} | x-session {ra['xsession']-rb['xsession']:+.3f}")

json.dump(rows, open("_gen_physio_block_masked_results.json", "w"), indent=2)
print("saved _gen_physio_block_masked_results.json")
