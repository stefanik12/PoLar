"""Build the shared candidate pool for the one-shot within-task transfer test.

Transfer has to be measured over the SAME candidate set on every item, otherwise
"program fitted on demo A also works on demo B" is confounded by search stochasticity
(we already know discovered programs are near-unique because of search luck, not
because they fail to transfer).

Pool = motif-designed routes (from the verified-repair layer analysis: loop L1-L2 and
the L11-L18 band, two passes, never touch L26-L27) + the MCTS-discovered ARC routes,
deduplicated.

  python make_arc_pool.py --discovered routes_arc.json --out pool_arc_oneshot.json
"""
import argparse, json
from typing import List


def loop_block(D: int, start: int, size: int, passes: int) -> List[int]:
    blk = list(range(start, min(start + size, D)))
    return list(range(start)) + blk * passes + list(range(start + len(blk), D))


def with_skips(path: List[int], drop: List[int]) -> List[int]:
    d = set(drop)
    return [l for l in path if l not in d]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depth", type=int, default=28)
    ap.add_argument("--discovered", default="routes_arc.json")
    ap.add_argument("--out", default="pool_arc_oneshot.json")
    ap.add_argument("--max_discovered", type=int, default=40)
    args = ap.parse_args()

    D = args.depth
    pool, seen = [], set()

    def add(rid, typ, path):
        key = tuple(path)
        if key in seen or not path:
            return
        seen.add(key)
        pool.append({"id": rid, "type": typ, "path": list(path)})

    add("full", "full", list(range(D)))

    # motif loops: the two enriched zones, two passes (the enriched pass count)
    i = 0
    for start in (0, 1, 2, 3, 13, 14, 15, 16, 17):
        for size in (1, 2, 3, 4):
            add(f"M{i:03d}", "loop", loop_block(D, start, size, 2))
            i += 1
    # a few three-pass controls at the strongest spots
    for start in (1, 15, 16):
        for size in (2, 3):
            add(f"M{i:03d}", "loop", loop_block(D, start, size, 3))
            i += 1
    # early AND mid loop together (the most broadly-shared discovered set was the union)
    for (s1, z1) in ((0, 3), (1, 2)):
        for (s2, z2) in ((14, 4), (15, 3), (16, 2)):
            p = loop_block(D, s1, z1, 2)
            off = z1  # the earlier insertion shifted later indices right by z1
            blk = list(range(s2, s2 + z2))
            at = p.index(s2)
            add(f"M{i:03d}", "loop", p[:at] + blk * 2 + p[at + z2:])
            i += 1
    # mid loop + late skip (the skip profile of verified repairs: 74% in L19-27)
    for drop in ([21, 22, 23], [19, 20], [24, 25], [20, 23, 25]):
        add(f"M{i:03d}", "mix", with_skips(loop_block(D, 15, 3, 2), drop))
        i += 1
    # pure late skips, as the no-loop control arm
    for drop in ([21, 22, 23], [19, 20, 21, 22], [24, 25], [11, 12]):
        add(f"M{i:03d}", "skip", with_skips(list(range(D)), drop))
        i += 1

    n_motif = len(pool)
    try:
        disc = json.load(open(args.discovered))
    except OSError:
        disc = []
    for r in disc[: args.max_discovered + 1]:
        if r.get("id") == "full":
            continue
        add(f"A{len([p for p in pool if p['id'].startswith('A')]):03d}",
            r.get("type", "route"), r["path"])

    json.dump(pool, open(args.out, "w"))
    kinds = {}
    for p in pool:
        kinds[p["type"]] = kinds.get(p["type"], 0) + 1
    print(f"wrote {len(pool)} routes -> {args.out}  "
          f"({n_motif} motif-designed + {len(pool) - n_motif} discovered)")
    print(f"  types {kinds}")
    print(f"  exec lengths: min {min(len(p['path']) for p in pool)} "
          f"max {max(len(p['path']) for p in pool)}")


if __name__ == "__main__":
    main()
