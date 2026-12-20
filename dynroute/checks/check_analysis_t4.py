"""Check: the banked final states of Table 4 (t4_finals.npz) are the last rows of the full trajectories
captured by extract_ds_states.py, and ood_pairs on those trajectories gives the paper's numbers.

    DYNROUTE_DS_CACHE=<hs_cache_ds dir> python -m dynroute.checks.check_analysis_t4      (numpy)

hs_cache_ds: mdx:~/polar_out/hs_cache_ds (321 MB; copy at llmc-gpu-2:/data/llmc-michal/PP2/paper_verify/t34/t4).
"""
import gzip
import json
import os

import numpy as np

from dynroute import analysis as A
from dynroute.analysis_extract import cache_key
from dynroute.bank import BANK

CACHE = os.environ["DYNROUTE_DS_CACHE"]

if __name__ == "__main__":
    pairs = json.load(gzip.open(f"{BANK}/t4_pairs.json.gz", "rt"))  # [{pid, exec_len, rep, correct_path, wrong_path}]
    final = lambda pid, path: np.load(f"{CACHE}/{cache_key(pid, path)}.npy")[-1]      # last executed layer
    # (n_pairs, H) final states of the correct and the wrong program of every pair
    got = {k: np.stack([final(p["pid"], p[path]) for p in pairs]) for k, path in
           (("correct", "correct_path"), ("wrong", "wrong_path"))}
    got["ref"] = np.stack([final(p["pid"], list(range(28))) for p in pairs])   # standard pass of the same problem
    z = np.load(f"{BANK}/t4_finals.npz")
    for k in got:
        assert np.array_equal(got[k], z[k]), k                      # same shape, equal values, same pair order
    print(f"PASS: banked final states == last trajectory rows for all {len(pairs)} pairs")
    o = A.ood_pairs(*(got[k].astype(np.float32) for k in ("correct", "wrong", "ref")))   # Table 4's main rows
    for m, v in o.items():
        print(f"{m:<12} wrong {v['wrong']:.4f} correct {v['correct']:.4f} delta {v['delta']:+.4f} "
              f"CI [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] further {v['further']:.3f} AUC {v['auc']:.3f}")
