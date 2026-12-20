"""Check: dynroute.search.MCTS visits exactly the same programs, in the same order, as the original
generate_mcts.MCTS used by every fitted search in the paper (bbm_mcts.py settings), for several seeds,
depths and synthetic reward landscapes. CPU only, no model needed.

    python -m dynroute.checks.check_search      (from the repository root)
"""
import random
import zlib

from generate_mcts import MCTS as Original
from dynroute.search import MCTS


def landscape(seed):
    """A deterministic synthetic reward: smooth in the program plus a per-program hash term."""
    def reward(path):
        """Reward of `path`: half a hash of (seed, program) in [0, 1), half a peak at executed length 30."""
        h = zlib.crc32((str(seed) + str(path)).encode()) / 2**32  # crc32 / 2^32: pseudo-random in [0, 1)
        return 0.5 * h + 0.5 * (1 - abs(len(path) - 30) / 30), {"answer": ""}
    return reward


def run_original(D, seed, rollouts, reward):
    """generate_mcts.MCTS with the bbm_mcts.py settings; returns (evaluated programs in order, top 10 records)."""
    m = Original(D, reward, rollouts, p_skip=.12, p_loop=.15, min_layers=max(1, D // 2), max_k=4, max_r=2,
                 explore_eps=.2, rng=random.Random(seed))
    m.run(seed_paths=[list(range(D))])                         # standard pass evaluated first, as in dynroute
    return [r["path"] for r in m.evaluated], sorted(m.evaluated, key=lambda r: -r["reward"])[:10]


def run_new(D, seed, rollouts, reward):
    """dynroute.search.MCTS with its defaults (= the settings above); same return as run_original."""
    m = MCTS(D, reward, rollouts, seed=random.Random(seed))
    top = m.run()[:10]                                         # run() returns the records sorted by reward
    return [r["path"] for r in m.evaluated], top


if __name__ == "__main__":
    n = 0                                                      # settings checked
    for D in (24, 28, 32, 36):                                 # model depths
        for seed in range(5):
            a, ta = run_original(D, seed, 300, landscape(seed))
            b, tb = run_new(D, seed, 300, landscape(seed))
            # the message names the first position where the two program sequences differ
            assert a == b, f"D={D} seed={seed}: programs differ at index {next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)}"
            assert [r["path"] for r in ta] == [r["path"] for r in tb]   # same top 10, same order
            n += 1
    print(f"PASS: identical 300-program searches on {n} (depth, seed) settings")
